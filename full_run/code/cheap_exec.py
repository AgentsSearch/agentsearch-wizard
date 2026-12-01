"""Baseline C: just try the task with a cheap agent and rank by how well it did.

Approved by Allen on 30 November 2026 (night), as the answer to "why not simply run the task?". For every
candidate of a test query the cheap agent (GPT-5.4 mini, reasoning off, at most 2 tool calls: the same model
and the same number of server calls as probing) attempts the request through the same sandbox and safety
filter as the labelling runs. GPT-5.4 mini then grades the run with the labelling rubric (judge.py, unchanged).
The ranking sorts candidates by that grade; a candidate that did not connect or had no callable tools scores 0;
ties keep the pool's hybrid order, as for every other method. Fixed before any result was seen.

Only the 241 scorable test queries are run: in a query with no relevant candidate every ranking has success@1
of 0 and no NDCG, so running the others cannot change any comparison. As in the labelling run, a pair whose
server did not connect is retried once before judging. The labels (GPT-5.2 executor and judge) are untouched.

Each server's live tool list is saved once (DATA/live_tools.jsonl) so the description reranker can be rerun on
callable tools only (baseline B, rerank.py --tools-from).

Usage:
  .venv/bin/python -I cheap_exec.py pairs        (writes DATA/cheap_pairs_test.json)
  execute.py --executors gpt-5.4-mini-2026-03-17 --max-calls 2 --pairs DATA/cheap_pairs_test.json \
             --out DATA/runs_cheap.jsonl --save-tools DATA/live_tools.jsonl
  .venv/bin/python -I cheap_exec.py retry-split  (moves unconnected runs aside so execute.py retries them once)
  judge.py submit|collect|sync --judge gpt-5.4-mini-2026-03-17 --runs DATA/runs_cheap.jsonl \
           --judgments DATA/judgments_cheap.jsonl
  rank_eval.py --split test picks the scores up as method exec_mini.
"""
import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import DATA, MINI, read_jsonl  # noqa: E402
from rank_eval import labels  # noqa: E402

PAIRS = DATA / "cheap_pairs_test.json"
RUNS = DATA / "runs_cheap.jsonl"
JUDGMENTS = DATA / "judgments_cheap.jsonl"
FIRST_TRY_FAILED = DATA / "runs_cheap_conn_failed_first_try.jsonl"
MAX_CALLS = 2


def scorable_pools(pools, lab):
    """Fully labelled pools with at least one relevant candidate."""
    return [p for p in pools if all((p["qid"], s) in lab for s in p["candidates"])
            and any(lab[(p["qid"], s)] for s in p["candidates"])]


def scores(runs, judgments, judge=MINI):
    """(qid, sid) -> grade of the cheap run; 0 if it did not connect or had no callable tools."""
    g = {(j["qid"], j["sid"]): j["score"] for j in judgments if j["judge"] == judge and j["executor"] == MINI
         and j["score"] is not None}
    out = {}
    for r in runs:
        if r["executor"] != MINI:
            continue
        k = (r["qid"], r["sid"])
        if not r.get("connected") or r.get("stop") == "no_callable_tools":
            out[k] = 0
        elif k in g:
            out[k] = g[k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pairs", "retry-split"])
    a = ap.parse_args()
    if a.cmd == "pairs":
        queries = {q["qid"]: q for q in read_jsonl(DATA / "queries.jsonl")}
        lab = labels(read_jsonl(DATA / "runs.jsonl"), read_jsonl(DATA / "judgments.jsonl"))
        pools = [p for p in read_jsonl(DATA / "pools.jsonl") if queries[p["qid"]].get("split") == "test"]
        good = scorable_pools(pools, lab)
        pairs = [[p["qid"], s] for p in sorted(good, key=lambda p: p["qid"]) for s in p["candidates"]]
        PAIRS.write_text(json.dumps({"queries": len(good), "max_calls": MAX_CALLS, "pairs": pairs}, indent=0))
        print(f"{len(pairs)} pairs from {len(good)} scorable test queries -> {PAIRS}")
        return
    runs = read_jsonl(RUNS)
    bad = [r for r in runs if not r.get("connected")]
    if FIRST_TRY_FAILED.exists():
        raise SystemExit(f"{FIRST_TRY_FAILED} exists: the one retry was already set up")
    with FIRST_TRY_FAILED.open("w") as f:
        for r in bad:
            f.write(json.dumps(r) + "\n")
    with RUNS.open("w") as f:
        for r in runs:
            if r.get("connected"):
                f.write(json.dumps(r) + "\n")
    print(f"moved {len(bad)} unconnected runs to {FIRST_TRY_FAILED}; rerun execute.py with the same arguments")


if __name__ == "__main__":
    main()
