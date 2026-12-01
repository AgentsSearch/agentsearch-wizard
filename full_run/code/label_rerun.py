"""Test-retest check of the execution labels: run some test pairs a second time and compare the labels.

Sample: 2 of the 20 candidates of every fully labelled test query (1,180 pairs for 590 queries), drawn with a
fixed seed. The draw never looks at any judge's score or any ranking. The re-run uses the same executor, judge
and rubric as the main run and writes to separate files, so the main labels stay untouched. As in the main run,
a pair whose server did not connect is retried once before judging.

Approved by Allen on 30 November 2026 (about $19, cap $456 on the total ledger).

Usage:
  .venv/bin/python -I label_rerun.py sample      (writes DATA/rerun_pairs_test.json)
  execute.py --executors gpt-5.2-2025-12-11 --pairs DATA/rerun_pairs_test.json --out DATA/runs_rerun.jsonl
  judge.py sync --runs DATA/runs_rerun.jsonl --judgments DATA/judgments_rerun.jsonl
  .venv/bin/python -I label_rerun.py report      (writes DATA/label_rerun_test.json)
"""
import argparse
import collections
import json
import pathlib
import random
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import DATA, REFERENCE, read_jsonl  # noqa: E402
from analyse import boot_ci, kappa, weighted_kappa  # noqa: E402
from rank_eval import labels  # noqa: E402

SEED = 20261130
PER_QUERY = 2
PAIRS = DATA / "rerun_pairs_test.json"
RUNS = DATA / "runs_rerun.jsonl"
JUDGMENTS = DATA / "judgments_rerun.jsonl"


def draw(pools, per_query=PER_QUERY, seed=SEED):
    """per_query candidates of each pool, in a fixed order that does not depend on any label."""
    rng = random.Random(seed)
    out = []
    for p in sorted(pools, key=lambda p: p["qid"]):
        out += [[p["qid"], s] for s in sorted(rng.sample(p["candidates"], per_query))]
    return out


def scores(judgments):
    return {(j["qid"], j["sid"]): j["score"] for j in judgments
            if j["judge"] == REFERENCE and j["executor"] == REFERENCE and j["score"] is not None}


def compare(pairs, first, second, first_scores, second_scores):
    """Agreement of the relevant/not label and of the 1-5 score between two passes over the same pairs."""
    both = [tuple(x) for x in pairs if tuple(x) in first and tuple(x) in second]
    a = [int(first[k]) for k in both]
    b = [int(second[k]) for k in both]
    table = collections.Counter(zip(a, b))
    judged = [k for k in both if k in first_scores and k in second_scores]
    rep = {"pairs_sampled": len(pairs), "pairs_with_both_labels": len(both),
           "relevant_first": sum(a), "relevant_second": sum(b),
           "table_first_by_second": {f"{x}{y}": table[(x, y)] for x in (0, 1) for y in (0, 1)},
           "agreement": round(float(np.mean(np.array(a) == np.array(b))), 4) if both else None,
           "kappa": None, "kappa_ci95": None, "pairs_judged_both": len(judged), "weighted_kappa_5pt": None}
    k = kappa(a, b)
    if k is not None:
        rep["kappa"] = round(k, 3)
        rep["kappa_ci95"] = boot_ci(lambda s: kappa([x for x, _ in s], [y for _, y in s]), list(zip(a, b)))
    if judged:
        wk = weighted_kappa([first_scores[k] for k in judged], [second_scores[k] for k in judged])
        rep["weighted_kappa_5pt"] = None if wk is None else round(wk, 3)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "report"])
    a = ap.parse_args()
    queries = {q["qid"]: q for q in read_jsonl(DATA / "queries.jsonl")}
    runs = list(read_jsonl(DATA / "runs.jsonl"))
    judgments = list(read_jsonl(DATA / "judgments.jsonl"))
    lab = labels(runs, judgments)
    pools = [p for p in read_jsonl(DATA / "pools.jsonl") if queries[p["qid"]].get("split") == "test"
             and all((p["qid"], s) in lab for s in p["candidates"])]
    if a.cmd == "sample":
        pairs = draw(pools)
        PAIRS.write_text(json.dumps({"seed": SEED, "per_query": PER_QUERY, "queries": len(pools),
                                     "pairs": pairs}, indent=0))
        print(f"{len(pairs)} pairs from {len(pools)} test queries -> {PAIRS}")
        return
    pairs = json.loads(PAIRS.read_text())["pairs"]
    rerun_runs, rerun_judgments = list(read_jsonl(RUNS)), list(read_jsonl(JUDGMENTS))
    rep = compare(pairs, lab, labels(rerun_runs, rerun_judgments), scores(judgments), scores(rerun_judgments))
    first_conn = {(r["qid"], r["sid"]): bool(r.get("connected")) for r in runs if r["executor"] == REFERENCE}
    second_conn = {(r["qid"], r["sid"]): bool(r.get("connected")) for r in rerun_runs if r["executor"] == REFERENCE}
    rep["connected_both"] = sum(first_conn.get(tuple(k)) and second_conn.get(tuple(k), False) for k in pairs)
    rep["connected_first_only"] = sum(first_conn.get(tuple(k)) and not second_conn.get(tuple(k), False) for k in pairs)
    rep["connected_second_only"] = sum(not first_conn.get(tuple(k)) and second_conn.get(tuple(k), False) for k in pairs)
    (DATA / "label_rerun_test.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
