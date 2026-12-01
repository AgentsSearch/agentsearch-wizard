import collections
import asyncio
import json
import pathlib
import sys
from types import SimpleNamespace as NS

import pytest

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import execute  # noqa: E402
import judge  # noqa: E402
import retrieve  # noqa: E402
import safety  # noqa: E402


class FakeCompletions:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    async def create(self, **kw):
        self.calls.append(kw)
        msg = self.script.pop(0)
        usage = NS(prompt_tokens=1000, completion_tokens=100, total_tokens=1100,
                   prompt_tokens_details=NS(cached_tokens=200), completion_tokens_details=NS(reasoning_tokens=50))
        return NS(choices=[NS(message=msg)], usage=usage)


def fake_llm(tmp_path, script, cap=10.0):
    comp = FakeCompletions(script)
    client = NS(chat=NS(completions=comp))
    return common.LLM(common.Ledger(tmp_path / "ledger.jsonl", cap=cap), client=client), comp


def call(i, name, args):
    return NS(id=f"c{i}", function=NS(name=name, arguments=json.dumps(args)))


TOOLS = [{"name": "get.weather", "description": "weather", "inputSchema": {"type": "object", "properties": {"city": {"type": "string"}}}}]


def test_agent_calls_tool_then_answers(tmp_path):
    llm, comp = fake_llm(tmp_path, [NS(content=None, tool_calls=[call(1, "get_weather", {"city": "Leeds"})]),
                                    NS(content="It is 7C in Leeds.", tool_calls=None)])
    seen = []

    async def tool(name, args):
        seen.append((name, args))
        return "7C, cloudy", False

    out = asyncio.run(execute.run_agent(llm, common.REFERENCE, "Weather in Leeds?", TOOLS, tool))
    assert seen == [("get.weather", {"city": "Leeds"})]  # sanitised name maps back to the MCP name
    assert out["stop"] == "final" and out["final"] == "It is 7C in Leeds."
    assert out["steps"][0]["output"] == "7C, cloudy" and out["n_tool_calls"] == 1
    assert comp.calls[1]["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": "7C, cloudy"}
    assert out["usage"]["prompt_tokens"] == 2000


def test_agent_tool_cap_and_bad_json(tmp_path, monkeypatch):
    monkeypatch.setattr(execute, "MAX_TOOL_CALLS", 1)
    bad = NS(id="c2", function=NS(name="get_weather", arguments="{not json"))
    llm, comp = fake_llm(tmp_path, [NS(content=None, tool_calls=[call(1, "get_weather", {"city": "A"}), bad]),
                                    NS(content="done", tool_calls=None)])

    async def tool(name, args):
        return "ok", False

    out = asyncio.run(execute.run_agent(llm, common.REFERENCE, "q", TOOLS, tool))
    assert out["steps"][1]["is_error"] and "Invalid JSON" in out["steps"][1]["output"]
    assert comp.calls[1]["tool_choice"] == "none"


def test_agent_keeps_partial_transcript_on_failure(tmp_path):
    llm, _ = fake_llm(tmp_path, [NS(content=None, tool_calls=[call(1, "get_weather", {"city": "A"})])])

    async def tool(name, args):
        return "partial", False

    rec = {}
    with pytest.raises(IndexError):  # the fake runs out of replies, like a timeout mid-run
        asyncio.run(execute.run_agent(llm, common.REFERENCE, "q", TOOLS, tool, out=rec))
    assert rec["steps"][0]["output"] == "partial"


def test_ledger_cap(tmp_path):
    led = common.Ledger(tmp_path / "l.jsonl", cap=0.01)
    led.add("x", common.REFERENCE, {"prompt_tokens": 10_000, "cached_tokens": 0, "completion_tokens": 0})
    with pytest.raises(common.BudgetExceeded):
        led.check()
    again = common.Ledger(tmp_path / "l.jsonl", cap=0.01)  # total survives a restart
    assert abs(again.total - 0.0175) < 1e-9


def test_costs():
    assert abs(common.cost_usd(common.REFERENCE, 1_000_000, 0, 0) - 1.75) < 1e-9
    assert abs(common.cost_usd(common.REFERENCE, 1_000_000, 1_000_000, 1_000_000) - (0.175 + 14)) < 1e-9
    assert abs(common.cost_usd(common.NANO, 0, 0, 1_000_000, batch=True) - 0.625) < 1e-9


def test_safety_remote_hides_writes():
    tools = [{"name": "search_jobs"}, {"name": "createInvoice"}, {"name": "get_price"},
             {"name": "lookup", "annotations": {"destructive_hint": True}}, {"name": "send_email"}]
    keep, hidden = safety.visible_tools(tools, "remote")
    assert [t["name"] for t in keep] == ["search_jobs", "get_price"] and hidden == 3


def test_safety_stdio_hides_only_external_sends():
    keep, hidden = safety.visible_tools([{"name": "create_entities"}, {"name": "send_slack_message"}], "stdio")
    assert [t["name"] for t in keep] == ["create_entities"] and hidden == 1


def test_openai_tools_fixes_schemas_and_names():
    fn, mapping = execute.openai_tools([{"name": "a b", "inputSchema": None},
                                        {"name": "a_b", "inputSchema": {"$schema": "x", "type": "object"}}])
    names = [f["function"]["name"] for f in fn]
    assert len(set(names)) == 2 and mapping[names[0]] == "a b"
    assert fn[1]["function"]["parameters"] == {"type": "object", "properties": {}}


def test_bm25_ranks_matching_doc_first():
    docs = [retrieve.tokens(t) for t in ["weather forecast for cities", "stock prices and charts", "recipe search"]]
    s = retrieve.BM25(docs).scores(retrieve.tokens("city weather forecast"))
    assert s.argmax() == 0


def test_pools_use_both_signals():
    import numpy as np
    corpus = [{"sid": str(i), "title": t, "description": "", "tools": []} for i, t in
              enumerate(["weather forecast", "stock prices", "recipes"])]
    dv = np.eye(3)
    qv = np.array([[0.0, 1.0, 0.0]])  # dense says doc 1
    out = retrieve.pools(corpus, [{"qid": "q", "query": "weather forecast"}], k=3, doc_vecs=dv, q_vecs=qv)[0]
    assert set(out["candidates"][:2]) == {"0", "1"}


def test_judge_transcript_hides_server_identity():
    run = {"qid": "q", "sid": "io.github.secret/server", "executor": "e", "connected": True, "stop": "final",
           "steps": [{"tool": "get_x", "args": {"a": 1}, "output": "out", "is_error": False}], "final": "answer"}
    m = judge.messages("do it", run)
    text = json.dumps(m)
    assert "secret" not in text and "get_x" in text and "answer" in text
    assert judge.judgeable(run) and not judge.judgeable({**run, "connected": False})


def test_schema_rejection_loosens_all_after_two(tmp_path):
    from openai import BadRequestError
    import httpx

    class Rejecting:
        def __init__(self):
            self.n = 0

        async def create(self, **kw):
            self.n += 1
            bad = [t["function"]["name"] for t in kw["tools"] if t["function"]["parameters"] != execute.PERMISSIVE]
            if bad:
                req = httpx.Request("POST", "https://x")
                raise BadRequestError(f"Invalid schema for function '{bad[0]}': nope",
                                      response=httpx.Response(400, request=req), body=None)
            return NS(choices=[NS(message=NS(content="ok", tool_calls=None))],
                      usage=NS(prompt_tokens=1, completion_tokens=1, total_tokens=2,
                               prompt_tokens_details=None, completion_tokens_details=None))

    comp = Rejecting()
    llm = common.LLM(common.Ledger(tmp_path / "l.jsonl", cap=1.0), client=NS(chat=NS(completions=comp)))
    fn, _ = execute.openai_tools([{"name": f"t{i}", "inputSchema": {"type": "object", "properties": {"a": {"type": "string"}}}}
                                  for i in range(10)])
    resp, _ = asyncio.run(execute.chat_tools(llm, "exec", common.REFERENCE, [{"role": "user", "content": "q"}], fn, 0))
    assert resp.choices[0].message.content == "ok" and comp.n == 4


def test_pending_batches_count_against_cap(tmp_path):
    led = common.Ledger(tmp_path / "ledger.jsonl", cap=1.0)
    (tmp_path / "batches.jsonl").write_text(json.dumps({"status": "submitted", "estimate_usd": 0.9}) + "\n"
                                            + json.dumps({"status": "collected", "estimate_usd": 5.0}) + "\n")
    assert abs(led.pending() - 0.9) < 1e-9
    with pytest.raises(common.BudgetExceeded):
        led.check(reserve=0.2)  # 0 spent + 0.9 pending + 0.2 > 1.0
    led.check(reserve=0.05)


def test_near_duplicates_keep_the_first():
    import screen
    rows = [{"qid": "q2", "query": "b"}, {"qid": "q1", "query": "a"}, {"qid": "q3", "query": "c"}]
    vecs = [[1.0, 0.0], [0.99, 0.141], [0.0, 1.0]]  # sorted by qid: q1, q2 (close to q1), q3
    assert screen.near_duplicates(rows, threshold=0.95, vecs=vecs) == {"q2"}


def test_docker_free_space_is_read_from_dockers_own_disk(monkeypatch):
    out = "Filesystem 1024-blocks Used Available Capacity Mounted on\noverlay 32846608 31536692 0 100% /\n"
    assert execute.parse_df_gb(out) == 0.0
    assert abs(execute.parse_df_gb(out.replace(" 0 100%", " 9765625 70%")) - 10.0) < 1e-9
    calls = []

    def fake_docker(*a, timeout=120):
        calls.append(a)
        return NS(returncode=0, stdout=out)

    monkeypatch.setattr(execute, "docker", fake_docker)
    monkeypatch.setattr(execute, "_DOCKER_FREE", {"t": 0.0, "gb": None})
    assert execute.docker_free_gb() == 0.0 < execute.MIN_DOCKER_FREE_GB  # a full disk means stdio servers are skipped
    execute.docker_free_gb()
    assert len(calls) == 1 and "df" in calls[0]  # measured once, then cached
    monkeypatch.setattr(execute, "docker", lambda *a, timeout=120: NS(returncode=1, stdout=""))
    assert execute.docker_free_gb(max_age=-1) == 0.0  # unreadable counts as full


def test_label_rerun_draw_is_fixed_and_label_free():
    from label_rerun import compare, draw
    pools = [{"qid": f"q{i}", "candidates": [f"s{j}" for j in range(20)]} for i in range(5)]
    a, b = draw(pools), draw(list(reversed(pools)))
    assert a == b and len(a) == 10
    assert all(sum(1 for q, _ in a if q == f"q{i}") == 2 for i in range(5))
    first = {("q0", "s1"): True, ("q1", "s2"): False, ("q2", "s3"): False}
    second = {("q0", "s1"): True, ("q1", "s2"): True, ("q2", "s3"): False}
    rep = compare([["q0", "s1"], ["q1", "s2"], ["q2", "s3"], ["q3", "s4"]], first, second, {}, {})
    assert rep["pairs_with_both_labels"] == 3 and rep["agreement"] == round(2 / 3, 4)
    assert rep["table_first_by_second"] == {"00": 1, "01": 1, "10": 0, "11": 1}


def test_fable_check_strata_wrap_and_weighting():
    from fable_check import draw, strat_kappa, stratum, wrap
    runs = [{"qid": f"q{i}", "sid": f"s{j}", "n_tool_calls": j % 2} for i in range(4) for j in range(6)]
    seeds = {f"q{i}": "s0" for i in range(4)}
    assert stratum(runs[0], "s0") == "seed" and stratum(runs[1], "s0") == "other_calls"
    picked, sizes = draw(runs, seeds, alloc={"seed": 2, "other_calls": 3, "other_no_calls": 1})
    assert sizes == {"seed": 4, "other_calls": 12, "other_no_calls": 8}
    assert collections.Counter(n for n, _ in picked) == {"seed": 2, "other_calls": 3, "other_no_calls": 1}
    assert draw(list(reversed(runs)), seeds, alloc={"seed": 2, "other_calls": 3, "other_no_calls": 1})[0] == picked
    assert max(len(x) for x in wrap("a" * 3200 + "\nb", width=1500).split("\n")) == 1500
    rows = [{"stratum": "a", "judge_rel": 1, "fable_rel": 1}, {"stratum": "a", "judge_rel": 0, "fable_rel": 0},
            {"stratum": "b", "judge_rel": 0, "fable_rel": 0}, {"stratum": "b", "judge_rel": 0, "fable_rel": 0}]
    k, p = strat_kappa(rows, {"a": 10, "b": 90})
    assert k == 1.0 and abs(p[(1, 1)] - 0.05) < 1e-9


def test_cheap_exec_scores_and_scorable_pools():
    from cheap_exec import scorable_pools, scores
    M = common.MINI
    runs = [{"qid": "q", "sid": "a", "executor": M, "connected": True, "stop": "final"},
            {"qid": "q", "sid": "b", "executor": M, "connected": False},
            {"qid": "q", "sid": "c", "executor": M, "connected": True, "stop": "no_callable_tools"},
            {"qid": "q", "sid": "d", "executor": M, "connected": True, "stop": "final"},
            {"qid": "q", "sid": "a", "executor": common.REFERENCE, "connected": True, "stop": "final"}]
    judg = [{"judge": M, "executor": M, "qid": "q", "sid": "a", "score": 4},
            {"judge": common.REFERENCE, "executor": M, "qid": "q", "sid": "d", "score": 5},  # wrong judge: ignored
            {"judge": M, "executor": common.REFERENCE, "qid": "q", "sid": "a", "score": 1}]  # labelling run: ignored
    assert scores(runs, judg) == {("q", "a"): 4, ("q", "b"): 0, ("q", "c"): 0}
    pools = [{"qid": "x", "candidates": ["a", "b"]}, {"qid": "y", "candidates": ["a", "b"]},
             {"qid": "z", "candidates": ["a", "b"]}]
    lab = {("x", "a"): 0, ("x", "b"): 1, ("y", "a"): 0, ("y", "b"): 0, ("z", "a"): 1}  # z not fully labelled
    assert [p["qid"] for p in scorable_pools(pools, lab)] == ["x"]


def test_rerank_uses_live_callable_tools_when_given(tmp_path):
    import rerank
    reply = NS(content=json.dumps({"scores": [{"id": 0, "score": 9}, {"id": 1, "score": 2}]}), tool_calls=None)
    llm, comp = fake_llm(tmp_path, [reply])
    corpus = {s: {"title": s, "description": "d", "tools": [{"name": f"{s}_corpus_tool"}]} for s in ("a", "b")}
    out = tmp_path / "r.jsonl"
    live = {"a": [{"name": "a_live_tool", "inputSchema": None}]}
    asyncio.run(rerank.one(llm, {"qid": "q", "query": "do it"}, {"candidates": ["a", "b"]}, corpus, out, live))
    msg = comp.calls[0]["messages"][1]["content"]
    assert "a_live_tool" in msg and "a_corpus_tool" not in msg and "b_corpus_tool" in msg  # b falls back
    rows = common.read_jsonl(out)
    assert [(r["sid"], r["score"], r["tools_source"]) for r in rows] == [("a", 9, "live"), ("b", 2, "corpus")]


def test_analyses_holm_wlt_and_call_ok():
    from analyses import call_ok_record, holm, wlt
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == {"a": 0.03, "c": 0.06, "b": 0.06}  # 3*0.01, max(2*0.03, 0.03), max(1*0.04, 0.06)
    assert holm({"a": 0.6, "b": 0.5}) == {"b": 1.0, "a": 1.0}
    assert wlt([1, 0.5, 0.2], [0.5, 0.5, 0.9]) == {"wins": 1, "losses": 1, "ties": 1}
    rec = {"probes": [{"probe_id": "p1", "success": True}, {"probe_id": "p2", "success": False}],
           "scored_probes": [{"probe_id": "p1", "score": 0.2}, {"probe_id": "p2", "score": 0.0}], "prior_theta": 0.5}
    assert [p["score"] for p in call_ok_record(rec)["scored_probes"]] == [1.0, 0.0]
    assert rec["scored_probes"][0]["score"] == 0.2  # the original record is unchanged


def test_executed_calls_skips_calls_refused_by_the_limit():
    from analyses import executed_calls
    r = {"steps": [{"output": "ok"}, {"output": "Tool failed: boom", "is_error": True},
                   {"output": "Tool call limit reached. Answer with what you have."}]}
    assert executed_calls(r) == 2  # an erroring call reached the server; a refused one did not
    assert executed_calls({"steps": []}) == 0 and executed_calls({}) == 0
