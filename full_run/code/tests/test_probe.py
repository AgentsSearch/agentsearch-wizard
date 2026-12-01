"""Tests for the probing driver. Run with the pipeline's environment:
  ../repos/probing-pipeline/.venv/bin/python -I -m pytest -q tests/test_probe.py
No network, no Docker, no paid calls.
"""
import asyncio
import contextlib
import pathlib
import sys
from types import SimpleNamespace as NS

import pytest

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
pytest.importorskip("faiss")

import common  # noqa: E402
import probe  # noqa: E402
from src.models.probe import Probe, RubricDimension  # noqa: E402


def fake_openai(replies):
    calls = []

    def create(**kw):
        calls.append(kw)
        usage = NS(prompt_tokens=1000, completion_tokens=200, prompt_tokens_details=NS(cached_tokens=0),
                   completion_tokens_details=NS(reasoning_tokens=50))
        return NS(choices=[NS(message=NS(content=replies.pop(0)))], usage=usage)

    return NS(chat=NS(completions=NS(create=create))), calls


def test_guarded_llm_records_spend_and_stops_at_cap(tmp_path, monkeypatch):
    client, calls = fake_openai(['{"x": 1}', '{"x": 2}'])
    monkeypatch.setattr("src.llm.client.OpenAI", lambda **kw: client)
    monkeypatch.setattr(probe, "load_secrets", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    probe.BUDGET_HIT.clear()
    led = common.Ledger(tmp_path / "l.jsonl", cap=0.021)  # reserve 0.02 per call: first fits, second does not
    llm = probe.make_llm(led)
    assert llm.complete("hi", json_mode=True) == '{"x": 1}'
    assert calls[0]["reasoning_effort"] == "low" and calls[0]["model"] == common.MINI
    assert "temperature" not in calls[0] and calls[0]["max_completion_tokens"] == 4096
    assert abs(led.total - (1000 * 0.75 + 200 * 4.5) / 1e6) < 1e-12
    with pytest.raises(RuntimeError):  # the second call would pass the cap
        llm.complete("again")
    assert probe.BUDGET_HIT.is_set() and len(calls) == 1
    probe.BUDGET_HIT.clear()


def mk_probe(pid, tool):
    return Probe(probe_id=pid, targets_subtask="s1", tool=tool, arguments={"q": "x"}, estimated_difficulty=0.5,
                 discrimination=1.0, rubric=[RubricDimension("a", 0.5, "c", "p"), RubricDimension("b", 0.5, "c", "p")],
                 timeout_seconds=10, priority="PRIMARY")


def fake_plan(probes, seen):
    async def plan(agent):
        seen.append([t.name for t in agent.tools])
        return NS(validated_plan=NS(probes=probes))
    return plan


def test_probe_server_plans_from_live_visible_tools_only(monkeypatch):
    class Session:
        async def call_tool(self, name, args, read_timeout_seconds=None):
            if name == "get_rate":
                return NS(content=[NS(type="text", text="1 USD = 0.92 EUR")], is_error=False)
            return NS(content=[NS(type="text", text="payment required")], is_error=True)

    # send_email is hidden by name; update_rate is hidden by name and annotation
    live = [{"name": "get_rate"}, {"name": "get_quote"}, {"name": "send_email"},
            {"name": "update_rate", "annotations": {"read_only_hint": False}}]

    @contextlib.asynccontextmanager
    async def fake_connect(spec, vol=None):
        yield Session(), live

    monkeypatch.setattr(probe, "connect", fake_connect)
    server = {"sid": "s", "kind": "remote", "title": "t", "description": "d",
              "spec": {"kind": "remote", "url": "https://x", "transport": "sse"},
              "tools": live}  # the corpus list still holds the hidden tools
    probes = [mk_probe("p1", "get_rate"), mk_probe("p2", "get_quote"), mk_probe("p3", "made_up")]
    seen = []
    ar, got, res, info = asyncio.run(probe.probe_server(server, 0.5, None, fake_plan(probes, seen)))
    assert seen == [["get_rate", "get_quote"]]  # the planner never sees hidden tools
    assert info["connected"] and info["n_hidden"] == 2 and info["tools_source"] == "live"
    assert res[0].success and "0.92" in res[0].output
    assert not res[1].success and "payment" in res[1].error_info
    assert not res[2].success and "not in the server's callable tools" in res[2].error_info


def test_probe_server_unreachable_plans_from_corpus_and_marks_probes(monkeypatch):
    @contextlib.asynccontextmanager
    async def broken(spec, vol=None):
        raise ConnectionError("refused")
        yield  # pragma: no cover

    monkeypatch.setattr(probe, "connect", broken)
    server = {"sid": "s", "kind": "stdio", "title": "t", "description": "d", "spec": {"kind": "stdio"},
              "tools": [{"name": "a"}, {"name": "b"}]}
    seen = []
    ar, got, res, info = asyncio.run(probe.probe_server(server, 0.5, None,
                                                        fake_plan([mk_probe("p1", "a"), mk_probe("p2", "b")], seen)))
    assert seen == [["a", "b"]] and info["tools_source"] == "corpus"
    assert not info["connected"] and "refused" in info["error"]
    assert all(not r.success and r.error_info.startswith("connection failed") for r in res)


def test_candidate_carries_tools_score_and_remote():
    server = {"sid": "s", "kind": "remote", "title": "FX", "description": "rates",
              "spec": {"kind": "remote", "url": "https://x/mcp", "transport": "streamable-http"},
              "tools": [{"name": "get_rate", "description": "d", "inputSchema": {"type": "object"}}]}
    c = probe.candidate(server, 0.7)
    assert c.agent_id == "s" and c.score == 0.7 and c.tools[0].name == "get_rate"
    assert c.remotes[0].url == "https://x/mcp" and c.description.startswith("FX.")


def test_probe_llm_calls_are_attributed_to_query_server_and_stage(tmp_path, monkeypatch):
    import json as _json
    client, _ = fake_openai(['{"x": 1}'])
    monkeypatch.setattr("src.llm.client.OpenAI", lambda **kw: client)
    monkeypatch.setattr(probe, "load_secrets", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    probe.BUDGET_HIT.clear()
    led = common.Ledger(tmp_path / "l.jsonl", cap=1.0)
    llm = probe.make_llm(led)
    job = {"qid": "q0001", "sid": "f/x", "stage": "plan"}

    async def go():
        probe.JOB.set(job)
        return await asyncio.to_thread(llm.complete, "hi")  # the pipeline runs in worker threads

    asyncio.run(go())
    row = _json.loads((tmp_path / "l.jsonl").read_text().splitlines()[0])
    assert (row["qid"], row["sid"], row["stage"]) == ("q0001", "f/x", "plan")
    assert job["llm"]["plan"]["calls"] == 1 and job["llm"]["plan"]["prompt_tokens"] == 1000
    assert job["llm"]["plan"]["usd"] > 0


def test_select_pools_keeps_scorable_plus_seeded_others_and_drops_partly_labelled():
    pools = [{"qid": f"q{i}", "candidates": ["a", "b"]} for i in range(6)]
    lab = {(f"q{i}", s): 0 for i in range(6) for s in "ab"}
    lab[("q1", "b")] = 1
    lab[("q4", "a")] = 1
    del lab[("q5", "a")]  # not fully labelled: never chosen
    got, summary = probe.select_pools(pools, lab, extra=1)
    qids = [p["qid"] for p in got]
    assert {"q1", "q4"} <= set(qids) and "q5" not in qids and len(qids) == 3
    assert summary["scorable"] == 2 and summary["fully_labelled"] == 5 and len(summary["extra_unscorable"]) == 1
    assert probe.select_pools(pools, lab, extra=1)[1] == summary  # same seed, same choice


def test_select_pools_can_keep_an_earlier_seeded_sample():
    pools = [{"qid": f"q{i}", "candidates": ["a", "b"]} for i in range(6)]
    lab = {(f"q{i}", s): 0 for i in range(6) for s in "ab"}
    lab[("q1", "b")] = 1
    first = probe.select_pools(pools, lab, extra=2)[1]["extra_unscorable"]
    lab[(first[0], "a")] = 1  # a new label makes one saved extra scorable
    other = next(q for q in ["q0", "q2", "q3", "q4", "q5"] if q not in first)
    lab[(other, "a")] = 1  # and one query that was never drawn
    got, summary = probe.select_pools(pools, lab, extra=2, saved_extra=first)
    qids = {p["qid"] for p in got}
    assert qids == {"q1", other, *first}  # nothing redrawn, nothing dropped
    assert summary["scorable"] == 3 and summary["extra_unscorable"] == [first[1]]
    assert summary["extra_kept_from_earlier_selection"] is True


def test_retriever_only_returns_the_jobs_callable_tools():
    class Inner:
        tools = ["base"]

        def retrieve(self, query, **kw):
            self.k = kw["k"]
            names = ["hidden_write", "get_rate", "hidden_write", "get_rate", "get_quote", "other"]
            return [NS(tool_name=n) for n in names][: kw["k"]]

    inner = Inner()
    r = probe.CallableOnlyRetriever(inner)
    assert r.tools == ["base"]  # everything else passes through
    probe.JOB.set({"allowed_tools": {"get_rate", "get_quote"}})
    got = [h.tool_name for h in r.retrieve("rates", candidate_server_ids={"s"}, k=2)]
    assert inner.k == 6 and got == ["get_rate", "get_rate"] and "hidden_write" not in got
    probe.JOB.set(None)
    assert len(r.retrieve("rates", k=2)) == 2 and inner.k == 2  # no job: unchanged


def test_probe_server_retries_a_failed_connection_once(monkeypatch):
    class Session:
        async def call_tool(self, name, args, read_timeout_seconds=None):
            return NS(content=[NS(type="text", text="ok")], is_error=False)

    tries = []

    @contextlib.asynccontextmanager
    async def flaky(spec, vol=None):
        tries.append(1)
        if len(tries) == 1:
            raise ConnectionError("closed")
        yield Session(), [{"name": "a"}]

    async def no_sleep(s):
        return None

    monkeypatch.setattr(probe, "connect", flaky)
    monkeypatch.setattr(probe.asyncio, "sleep", no_sleep)
    server = {"sid": "s", "kind": "stdio", "title": "t", "description": "d", "spec": {"kind": "stdio"},
              "tools": [{"name": "a"}]}
    seen = []
    ar, got, res, info = asyncio.run(probe.probe_server(server, 0.5, None, fake_plan([mk_probe("p1", "a")], seen)))
    assert len(tries) == 2 and len(seen) == 1  # planned once, after the second connect
    assert info["connected"] and info["connect_retries"] == 1 and "error" not in info
    assert res[0].success
