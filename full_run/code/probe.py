"""Run the probing pipeline on every pool and execute its probes in the same sandbox as the executor.

The method is the probing-pipeline repo's code, unchanged: Stage 1 task analysis, Stage 2 tool-task
alignment, Stage 3 probe plans, Stage 4 validation, then BIRT scoring (preset full_coverage). This file
only connects it to the experiment:
- candidates come from the pools; the base tool index holds every callable corpus tool;
- every pipeline LLM call uses GPT-5.4 mini at low reasoning effort and goes through the spend ledger;
- each probe is one MCP tool call, in a fresh sandbox per (query, server), behind the same safety filter.

The probing side never sees an execution run, a judgment or a label. With --select scorable (option B,
decided 29 November) the driver uses the labels only to choose which queries to probe: those with at least
one relevant candidate, plus --extra-unscorable others drawn with a fixed seed. Every candidate of a chosen
query is probed, so nothing about which candidate works reaches the pipeline. In a query with no relevant
candidate every ranking has top-1 success 0, so leaving most of them out cannot change any comparison.
The choice is written to DATA/probe_selection_<split>.json.

Run with the pipeline's environment (it has faiss, sentence-transformers and mcp):
  AS_DATA=<run dir> ../repos/probing-pipeline/.venv/bin/python -I probe.py --split dev --queries 5
Writes DATA/probes.jsonl (one line per query and candidate), DATA/dags.pkl and DATA/tool_index/.
"""
import argparse
import asyncio
import collections
import contextvars
import json
import os
import pathlib
import pickle
import random
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
PIPE = HERE.parent / "repos" / "probing-pipeline"
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(PIPE))

import anyio  # noqa: E402

from common import DATA, MINI, BudgetExceeded, Ledger, load_secrets, read_jsonl, append_jsonl, usage_dict  # noqa: E402
from execute import connect, result_text, volume_name, uses_cache, make_volume, rm_volume, free_gb  # noqa: E402
from execute import MIN_FREE_GB, MIN_FREE_GB_REMOTE, OUTPUT_CHARS, MIN_DOCKER_FREE_GB, docker_free_gb, docker  # noqa: E402
from safety import visible_tools  # noqa: E402

PROBE_MODEL = MINI
PROBE_REASONING = "low"
PROBE_TOOL_TIMEOUT = 60       # seconds, cap on any probe's own timeout
PLAN_THREADS = 12             # concurrent Stage 2-4 planning jobs
BUDGET_HIT = threading.Event()
# Who an LLM call is for. asyncio.to_thread copies the context, so pipeline calls made in worker threads
# are tagged with their query, server and stage, and summed into the job's own usage record.
JOB = contextvars.ContextVar("job", default=None)
CONNECT_RETRIES = 1           # a connection that fails before planning is retried once, as the executor runs were
SELECT_SEED = 0               # seed for the sample of queries with no relevant candidate


def make_llm(ledger, model=PROBE_MODEL, reasoning=PROBE_REASONING):
    """The pipeline's own LLMClient, with each request checked against and recorded in the ledger."""
    from src.llm.client import LLMClient
    load_secrets()
    c = LLMClient(api_key=os.environ["OPENAI_API_KEY"], base_url="https://api.openai.com/v1", model=model,
                  temperature=None, max_retries=3, timeout_seconds=120, token_param="max_completion_tokens")
    real = c._client.chat.completions.create

    def guarded(**kw):
        try:
            ledger.check(reserve=0.02)
        except BudgetExceeded:
            BUDGET_HIT.set()
            raise
        kw.setdefault("reasoning_effort", reasoning)
        t0 = time.monotonic()
        resp = real(**kw)
        u, job = usage_dict(resp.usage), JOB.get()
        tag = {k: job[k] for k in ("qid", "sid", "stage") if job and k in job}
        usd = ledger.add("probe", kw["model"], u, extra=tag)
        if job is not None:
            acc = job.setdefault("llm", {}).setdefault(job.get("stage", "?"), collections.Counter())
            acc.update({"calls": 1, "seconds": round(time.monotonic() - t0, 2), **u})
            acc["usd"] = round(acc.get("usd", 0) + (usd or 0), 6)
        return resp

    c._client.chat.completions.create = guarded
    return c


def build_retriever(corpus, index_dir):
    from src.tool_index.indexer import ToolIndexer, ToolRecord
    from src.tool_index.retriever import ToolRetriever
    if not (index_dir / "index.faiss").exists():
        ix = ToolIndexer(embedding_model="all-MiniLM-L6-v2")
        ix.add_tools([ToolRecord(tool_name=t["name"], server_id=s["sid"], description=t.get("description") or "",
                                 parameter_schema=t.get("inputSchema") or {})
                      for s in corpus.values() for t in s["tools"]])
        ix.build_index()
        ix.save(index_dir)
    return ToolRetriever(index_dir)


class CallableOnlyRetriever:
    """Wraps the pipeline's ToolRetriever. Alignment searches the base index (built from the corpus tool lists,
    which can hold tools the safety filter hides) merged with an index of the tools we pass in. This keeps
    only hits among the current job's tools, so a hidden tool never reaches alignment. It asks for three
    times as many hits before filtering, then cuts back to k, so callable tools are not lost at the cut."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def retrieve(self, query, **kw):
        job = JOB.get()
        allowed = job.get("allowed_tools") if job else None
        if allowed is None:
            return self._inner.retrieve(query, **kw)
        k = kw.get("k", 20)
        hits = self._inner.retrieve(query, **{**kw, "k": k * 3})
        return [h for h in hits if h.tool_name in allowed][:k]


def candidate(server, score, tools=None):
    """tools: the live callable tools (as the executor sees them). None falls back to the corpus list."""
    from src.models.integration import CandidateAgent, InlineTool, RemoteEndpoint
    spec = server["spec"]
    tools = server["tools"] if tools is None else tools
    remotes = [RemoteEndpoint(type=spec["transport"], url=spec["url"])] if spec["kind"] == "remote" else []
    desc = (server["title"] + ". " + (server["description"] or "")).strip()
    return CandidateAgent(agent_id=server["sid"], score=float(score), description=desc, remotes=remotes,
                          tools=[InlineTool(name=t["name"], description=t.get("description") or "",
                                            input_schema=t.get("inputSchema") or {}) for t in tools])


def probe_summary(p, res):
    return {"probe_id": p.probe_id, "tool": p.tool, "arguments": p.arguments, "origin": getattr(p, "origin", None),
            "difficulty": p.estimated_difficulty, "discrimination": p.discrimination,
            "success": None if res is None else res.success,
            "error_info": None if res is None else res.error_info,
            "output": None if res is None or res.output is None else str(res.output)[:1500]}


async def probe_server(server, score, vol, plan):
    """Connect, plan from the live callable tools, then run each probe as one tool call in the same session.

    plan(agent) runs the pipeline's stages 2 to 4 and returns its AgentPipelineResult. Planning from the live
    list means the pipeline is offered exactly the tools the executor may call: a tool the safety filter hides
    (by name or by its annotations) is never offered. If the server cannot be reached, the plan is made from
    the corpus tool list so the prior is built the same way, and every probe is marked as not run. A
    connection that fails before planning is retried once (CONNECT_RETRIES), the same rule as the executor runs.
    Returns (agent result, probes, execution results, record fields).
    """
    from src.models.integration import ActionStep, ProbeExecutionResult
    sid, out, info, ar, probes = server["sid"], {}, {"connected": False}, None, []
    for attempt in range(1 + CONNECT_RETRIES):
        try:
            async with connect(server["spec"], vol) as (s, live):
                info.pop("error", None)
                tools, hidden = visible_tools(live, server["kind"])
                names = [t["name"] for t in tools]
                info.update(connected=True, n_tools_live=len(live), n_hidden=hidden, tools_source="live")
                ar = await plan(candidate(server, score, tools))
                probes = list(ar.validated_plan.probes) if ar.validated_plan else []
                for p in probes:
                    steps = [ActionStep(action="list_tools", result=names)]
                    if p.tool not in names:  # the planner named a tool the server does not offer
                        out[p.probe_id] = ProbeExecutionResult(
                            agent_id=sid, probe_id=p.probe_id, output=None, trajectory=steps, latency_ms=0,
                            success=False, error_info="tool not callable: not in the server's callable tools")
                        continue
                    t_lim = min(p.timeout_seconds or PROBE_TOOL_TIMEOUT, PROBE_TOOL_TIMEOUT)
                    t0 = time.monotonic()
                    try:
                        with anyio.fail_after(t_lim + 15):
                            res = await s.call_tool(p.tool, p.arguments or {}, read_timeout_seconds=t_lim)
                        text, err = result_text(res)[:OUTPUT_CHARS], bool(getattr(res, "is_error", False))
                        ms = int((time.monotonic() - t0) * 1000)
                        steps.append(ActionStep(action="call_tool", tool_name=p.tool, arguments=p.arguments,
                                                result=text, error=text[:300] if err else None, latency_ms=ms))
                        out[p.probe_id] = ProbeExecutionResult(agent_id=sid, probe_id=p.probe_id, output=text,
                                                               trajectory=steps, latency_ms=ms, success=not err,
                                                               error_info=text[:300] if err else None)
                    except TimeoutError:
                        out[p.probe_id] = ProbeExecutionResult(agent_id=sid, probe_id=p.probe_id, output=None,
                                                               trajectory=steps, latency_ms=t_lim * 1000,
                                                               success=False, error_info="timeout")
                    except Exception as ex:  # noqa: BLE001  the server broke mid-call
                        out[p.probe_id] = ProbeExecutionResult(agent_id=sid, probe_id=p.probe_id, output=None,
                                                               trajectory=steps, latency_ms=0, success=False,
                                                               error_info=f"{type(ex).__name__}: {str(ex)[:200]}")
        except BaseException as ex:  # noqa: BLE001
            if isinstance(ex, (KeyboardInterrupt, SystemExit)):
                raise
            leaf = ex
            while getattr(leaf, "exceptions", None):
                leaf = leaf.exceptions[0]
            info["error"] = "timeout" if isinstance(leaf, TimeoutError) else f"{type(leaf).__name__}: {str(leaf)[:300]}"
        if ar is not None or attempt == CONNECT_RETRIES:
            break
        info["connect_retries"] = attempt + 1  # failed before planning: try once more, as for the labels
        await asyncio.sleep(5)
    if ar is None:  # never connected: plan from the corpus list so the prior is comparable
        info["tools_source"] = "corpus"
        ar = await plan(candidate(server, score))
        probes = list(ar.validated_plan.probes) if ar.validated_plan else []
    for p in probes:  # probes never run because the connection failed
        if p.probe_id not in out:
            out[p.probe_id] = ProbeExecutionResult(
                agent_id=sid, probe_id=p.probe_id, output=None, trajectory=[], latency_ms=0, success=False,
                error_info=f"connection failed: {info.get('error', 'unknown')}")
    return ar, probes, [out[p.probe_id] for p in probes], info


async def run_job(pipe, qid, dag, server, score, vol, plan_sem):
    rec = {"qid": qid, "sid": server["sid"], "kind": server["kind"], "model": PROBE_MODEL}
    t0 = time.time()
    job = {"qid": qid, "sid": server["sid"], "stage": "plan"}
    JOB.set(job)

    async def plan(agent):
        job["allowed_tools"] = {t.name for t in agent.tools}  # read by CallableOnlyRetriever
        async with plan_sem:
            return await asyncio.to_thread(pipe.run_stages_2_to_4_for_agent, dag, agent)

    ar, probes, results, info = await probe_server(server, score, vol, plan)
    rec.update(plan_error=ar.error_code, plan_error_detail=(ar.error_detail or "")[:300] if ar.error_code else None,
               n_planned=len(probes), timings={k: round(v, 2) for k, v in (ar.timings or {}).items()})
    rec.update(info)
    job["stage"] = "score"
    ranked = await asyncio.to_thread(pipe.score_agent_results, ar, results)
    rec.update(theta=ranked.theta, sigma=ranked.sigma, confidence=ranked.confidence, tier=ranked.testability_tier,
               prior_theta=ranked.prior_theta, prior_sigma=ranked.prior_sigma, prior_influence=ranked.prior_influence,
               probe_summary=ranked.probe_summary, scored_probes=ranked.scored_probes,
               probes=[probe_summary(p, r) for p, r in zip(probes, results)], seconds=round(time.time() - t0, 1),
               llm={k: dict(v) for k, v in job.get("llm", {}).items()})
    return rec


def select_pools(pools, lab, extra=0, seed=SELECT_SEED, saved_extra=None):
    """Option B. Keep fully labelled pools with at least one relevant candidate, plus `extra` of the
    others in a seeded order. Returns (pools, summary).
    saved_extra: the extra_unscorable list of an earlier selection. Those queries are kept instead of drawing
    again, so labels added later can add scorable queries without changing the seeded sample."""
    full = [p for p in pools if all((p["qid"], s) in lab for s in p["candidates"])]
    good = {p["qid"] for p in full if any(lab[(p["qid"], s)] for s in p["candidates"])}
    if saved_extra is None:
        rest = sorted(p["qid"] for p in full if p["qid"] not in good)
        random.Random(seed).shuffle(rest)
        extras = rest[:extra]
    else:
        extras = [q for q in saved_extra if q not in good]  # a saved extra that became scorable counts as scorable
    keep = good | set(extras)
    summary = {"pools": len(pools), "fully_labelled": len(full), "scorable": len(good),
               "extra_unscorable": sorted(extras), "seed": seed}
    if saved_extra is not None:
        summary["extra_kept_from_earlier_selection"] = True
    return [p for p in full if p["qid"] in keep], summary


async def main():
    from src.pipeline import PipelineConfig, ProbePipeline
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=None)
    ap.add_argument("--queries", type=int, default=None)
    ap.add_argument("--par", type=int, default=4, help="servers probed at once")
    ap.add_argument("--out", default=str(DATA / "probes.jsonl"))
    ap.add_argument("--select", choices=["all", "scorable"], default="all",
                    help="scorable: only queries with a relevant candidate, plus --extra-unscorable others")
    ap.add_argument("--extra-unscorable", type=int, default=0)
    ap.add_argument("--keep-selection", action="store_true",
                    help="reuse the saved extra_unscorable queries and add queries that have become scorable")
    a = ap.parse_args()
    corpus = {s["sid"]: s for s in read_jsonl(DATA / "corpus.jsonl")}
    queries = {q["qid"]: q for q in read_jsonl(DATA / "queries.jsonl")}
    pools = [p for p in read_jsonl(DATA / "pools.jsonl")
             if a.split is None or queries[p["qid"]].get("split") == a.split]
    if a.select == "scorable":
        from rank_eval import labels
        lab = labels(read_jsonl(DATA / "runs.jsonl"), read_jsonl(DATA / "judgments.jsonl"))
        sel_path = DATA / f"probe_selection_{a.split or 'all'}.json"
        saved = json.loads(sel_path.read_text())["extra_unscorable"] if a.keep_selection else None
        pools, summary = select_pools(pools, lab, a.extra_unscorable, saved_extra=saved)
        sel_path.write_text(json.dumps(summary, indent=1))
        print(f"selected {len(pools)} queries: {summary['scorable']} scorable, "
              f"{len(summary['extra_unscorable'])} without a relevant candidate", flush=True)
    pools = pools[: a.queries]
    done = {(r["qid"], r["sid"]) for r in read_jsonl(pathlib.Path(a.out))}
    ledger = Ledger()
    llm = make_llm(ledger)
    retriever = CallableOnlyRetriever(await asyncio.to_thread(build_retriever, corpus, DATA / "tool_index"))
    pipe = ProbePipeline(llm=llm, retriever=retriever, config=PipelineConfig.full_coverage())

    # Stage 1 once per query, kept so a restart does not redo it
    dag_path = DATA / "dags.pkl"
    dags = pickle.loads(dag_path.read_bytes()) if dag_path.exists() else {}
    need = [p["qid"] for p in pools if p["qid"] not in dags]
    plan_sem = asyncio.Semaphore(PLAN_THREADS)

    async def stage1(qid):
        JOB.set({"qid": qid, "stage": "task_analysis"})
        async with plan_sem:
            dag, _ = await asyncio.to_thread(pipe.run_stage_1, queries[qid]["query"])
        return qid, dag

    for qid, dag in await asyncio.gather(*(stage1(q) for q in need)):
        dags[qid] = dag
    if BUDGET_HIT.is_set():
        print(f"stopping: budget cap reached during task analysis; spent ${ledger.total:.2f}", flush=True)
        return
    dag_path.write_bytes(pickle.dumps(dags))

    by_server = collections.defaultdict(list)
    for p in pools:
        for sid, score in zip(p["candidates"], p["hybrid"]):
            if (p["qid"], sid) not in done:
                by_server[sid].append((p["qid"], score))
    print(f"{sum(map(len, by_server.values()))} probe jobs over {len(by_server)} servers; spent so far ${ledger.total:.2f}",
          flush=True)
    sem = asyncio.Semaphore(a.par)

    async def do_server(sid, jobs):
        async with sem:
            if BUDGET_HIT.is_set():
                return
            server = corpus[sid]
            need_gb = MIN_FREE_GB if server["spec"]["kind"] == "stdio" else MIN_FREE_GB_REMOTE
            if free_gb() < need_gb:
                print(f"skipping {sid}: only {free_gb():.1f} GB free", flush=True)
                return
            if server["spec"]["kind"] == "stdio":
                dgb = await asyncio.to_thread(docker_free_gb)
                if dgb < MIN_DOCKER_FREE_GB:  # skipped servers write no record, so a rerun picks them up
                    print(f"skipping {sid}: Docker's disk has {dgb:.1f} GB free, needs {MIN_DOCKER_FREE_GB}", flush=True)
                    return
            vol = volume_name(sid) if uses_cache(server["spec"]) else None
            if vol:
                await asyncio.to_thread(make_volume, server["spec"], vol)
            try:
                for qid, score in jobs:
                    if BUDGET_HIT.is_set():
                        return
                    dag = dags.get(qid)
                    if dag is None:
                        append_jsonl(pathlib.Path(a.out), {"qid": qid, "sid": sid, "kind": server["kind"],
                                                           "model": PROBE_MODEL, "plan_error": "TASK_ANALYSIS_FAILED"})
                        continue
                    rec = await run_job(pipe, qid, dag, server, score, vol, plan_sem)
                    if BUDGET_HIT.is_set():  # the cap hit mid-job, so this record is incomplete; redo it later
                        return
                    append_jsonl(pathlib.Path(a.out), rec)
            finally:
                if vol:
                    await asyncio.to_thread(rm_volume, vol)
                spec = server["spec"]  # as the executor does: a server's own image is pulled again if needed
                if spec["kind"] == "stdio" and not uses_cache(spec) and not spec["image"].startswith("mcpsandbox/"):
                    await asyncio.to_thread(docker, "rmi", "-f", spec["image"])
            print(f"done {sid} ({len(jobs)} jobs); spent ${ledger.total:.2f}", flush=True)

    await asyncio.gather(*(do_server(sid, jobs) for sid, jobs in sorted(by_server.items())))
    tail = "stopped at the budget cap" if BUDGET_HIT.is_set() else "finished"
    print(f"{tail}; spent ${ledger.total:.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
