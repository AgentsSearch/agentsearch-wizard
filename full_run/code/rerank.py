"""Baseline: an LLM reranks each pool from the servers' documentation only (no probes, no runs).

Same model as the probing steps (GPT-5.4 mini, low reasoning), so the comparison with probing isolates
what the probes add. One call per query; the model scores every candidate 0 to 10.

Usage: .venv/bin/python -I rerank.py --split dev     (writes DATA/rerank_desc.jsonl)

Baseline B (30 November, night): the first test rerank read the corpus tool list, which was filtered by tool
names only (the discovery sweep kept no annotations), so it could list tools the executor was not allowed to
call. --tools-from DATA/live_tools.jsonl gives each server its live callable tools instead (the list saved
by the cheap execution runs, after the same safety filter); a server with no saved list keeps the corpus list,
the same fallback probing used when a server did not connect. --pairs limits the run to the queries in a pairs
file (the scorable test queries), and --out names the output (rerank_desc_callable.jsonl).
"""
import argparse
import asyncio
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import DATA, LLM, Ledger, MINI, load_secrets, read_jsonl, append_jsonl  # noqa: E402
from querygen import tools_text  # noqa: E402

MODEL = MINI
SYSTEM = "You judge which tool services can fulfil a user's request, from their documentation alone."
PROMPT = """Request:
{query}

Candidate services:
{cands}

For every candidate, score from 0 to 10 how likely its tools are to fulfil the request completely.
Return JSON with one entry per candidate, in the same order: {{"scores": [{{"id": 0, "score": 7}}, ...]}}"""


def cand_text(i, s):
    return f"[{i}] {s['title']}\n{(s['description'] or '')[:600]}\nTools:\n{tools_text(s['tools'], limit=12)}"


def schema(n):
    return {"type": "json_schema", "json_schema": {"name": "rerank", "strict": True, "schema": {
        "type": "object", "additionalProperties": False, "required": ["scores"],
        "properties": {"scores": {"type": "array", "minItems": n, "maxItems": n, "items": {
            "type": "object", "additionalProperties": False, "required": ["id", "score"],
            "properties": {"id": {"type": "integer"}, "score": {"type": "integer", "minimum": 0, "maximum": 10}}}}}}}}


async def one(llm, q, pool, corpus, out, tools=None):
    c = pool["candidates"]
    msg = PROMPT.format(query=q["query"], cands="\n\n".join(
        cand_text(i, {**corpus[s], "tools": (tools or {}).get(s, corpus[s]["tools"])}) for i, s in enumerate(c)))
    for limit in (4000, 8000):  # one retry with more room if the reply was cut off (seen once in dev)
        resp, _ = await llm.chat("rerank_desc_callable" if tools is not None else "rerank_desc", MODEL, [{"role": "system", "content": SYSTEM},
                                                        {"role": "user", "content": msg}],
                                 reasoning_effort="low", max_completion_tokens=limit, response_format=schema(len(c)))
        try:
            got = {int(x["id"]): int(x["score"]) for x in json.loads(resp.choices[0].message.content)["scores"]}
            break
        except (json.JSONDecodeError, TypeError, KeyError):
            got = None
    if got is None:
        print(f"no parsable reply for {q['qid']}; left for a rerun")
        return
    for i, s in enumerate(c):
        rec = {"qid": q["qid"], "sid": s, "score": got.get(i), "model": MODEL}
        if tools is not None:
            rec["tools_source"] = "live" if s in tools else "corpus"
        append_jsonl(out, rec)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=None)
    ap.add_argument("--queries", type=int, default=None)
    ap.add_argument("--tools-from", default=None, help="JSONL of live callable tool lists (execute.py --save-tools)")
    ap.add_argument("--pairs", default=None, help="only the queries in this pairs file")
    ap.add_argument("--out", default=str(DATA / "rerank_desc.jsonl"))
    a = ap.parse_args()
    load_secrets()
    corpus = {s["sid"]: s for s in read_jsonl(DATA / "corpus.jsonl")}
    queries = {q["qid"]: q for q in read_jsonl(DATA / "queries.jsonl")}
    tools = {r["sid"]: r["callable"] for r in read_jsonl(a.tools_from) if r["callable"]} if a.tools_from else None
    only = {x[0] for x in json.loads(pathlib.Path(a.pairs).read_text())["pairs"]} if a.pairs else None
    out = pathlib.Path(a.out)
    done = {r["qid"] for r in read_jsonl(out)}
    pools = [p for p in read_jsonl(DATA / "pools.jsonl")
             if (a.split is None or queries[p["qid"]].get("split") == a.split) and p["qid"] not in done
             and (only is None or p["qid"] in only)][: a.queries]
    llm = LLM(Ledger(), max_concurrency=8)
    await asyncio.gather(*(one(llm, queries[p["qid"]], p, corpus, out, tools) for p in pools))
    print(f"reranked {len(pools)} pools; spent so far ${llm.ledger.total:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
