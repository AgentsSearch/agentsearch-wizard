"""Reference check of the GPT-5.2 judge on test runs, graded by Claude Fable 5.2 in place of people.

Allen decided on 29 November 2026 that Fable 5.2 replaces human labels; the test check was approved on 30 November.
Same protocol as the pilot (README, "Reference grader"): Claude Code subagents, model Fable 5.2, high effort,
30 runs each, a blind file with the request, the tool calls with outputs and the final answer (the GPT judge's
evidence and truncation), the rubric word for word, no web, no writing.

Sample (judge-independent, unlike the pilot): judgeable GPT-5.2 test runs, stratified by things that do not
depend on any judge:
- seed: the candidate is the server whose documentation the query was generated from;
- other_calls: another candidate whose run made at least one tool call;
- other_no_calls: another candidate whose run made no tool call.
Estimates over all judgeable test runs weight each stratum by its population share (stratified estimator).
Lines are wrapped at 1,500 characters because the file reader cuts lines over 2,000 (seen in the pilot).

Usage:
  .venv/bin/python -I fable_check.py sample   (writes DATA/fable_test_sample.jsonl and DATA/fable_test_inputs/)
  ... subagents grade; their JSON lines go to DATA/fable_test_labels.jsonl ...
  .venv/bin/python -I fable_check.py report   (writes DATA/fable_test_report.json)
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
from analyse import kappa, weighted_kappa  # noqa: E402
from judge import RUBRIC, judgeable, transcript_text  # noqa: E402

SEED = 20261130
ALLOC = {"seed": 100, "other_calls": 150, "other_no_calls": 50}
PER_BATCH = 30
WRAP = 1500
SAMPLE = DATA / "fable_test_sample.jsonl"
INPUTS = DATA / "fable_test_inputs"
LABELS = DATA / "fable_test_labels.jsonl"


def stratum(run, seed_sid):
    if run["sid"] == seed_sid:
        return "seed"
    return "other_calls" if (run.get("n_tool_calls") or 0) > 0 else "other_no_calls"


def draw(runs, seeds, alloc=ALLOC, seed=SEED):
    by = collections.defaultdict(list)
    for r in sorted(runs, key=lambda r: (r["qid"], r["sid"])):
        by[stratum(r, seeds[r["qid"]])].append(r)
    rng = random.Random(seed)
    picked = []
    for name in sorted(alloc):
        for r in rng.sample(by[name], min(alloc[name], len(by[name]))):
            picked.append((name, r))
    rng.shuffle(picked)  # graders see the strata mixed
    return picked, {k: len(v) for k, v in by.items()}


def wrap(text, width=WRAP):
    out = []
    for line in text.split("\n"):
        while len(line) > width:
            out.append(line[:width])
            line = line[width:]
        out.append(line)
    return "\n".join(out)


def item_text(lid, query, run):
    tr, final = transcript_text(run)
    return wrap(f"===== ITEM {lid} =====\nRequest:\n{query}\n\nTool calls:\n{tr}\n\nFinal answer:\n{final}\n")


def stratified(rows, sizes, f):
    """Population estimate of a per-run quantity f(row) from the stratified sample."""
    tot = sum(sizes.values())
    by = collections.defaultdict(list)
    for r in rows:
        by[r["stratum"]].append(f(r))
    return sum(sizes[s] / tot * float(np.mean(v)) for s, v in by.items())


def strat_kappa(rows, sizes):
    """Cohen's kappa from the stratum-weighted 2x2 table (judge relevant vs Fable relevant)."""
    p = {(x, y): stratified(rows, sizes, lambda r, x=x, y=y: float(r["judge_rel"] == x and r["fable_rel"] == y))
         for x in (0, 1) for y in (0, 1)}
    po = p[(0, 0)] + p[(1, 1)]
    pj, pf = p[(1, 0)] + p[(1, 1)], p[(0, 1)] + p[(1, 1)]
    pe = pj * pf + (1 - pj) * (1 - pf)
    return None if pe >= 1 else (po - pe) / (1 - pe), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "report"])
    a = ap.parse_args()
    queries = {q["qid"]: q for q in read_jsonl(DATA / "queries.jsonl")}
    runs = [r for r in read_jsonl(DATA / "runs.jsonl") if r["executor"] == REFERENCE
            and queries[r["qid"]].get("split") == "test" and judgeable(r)]
    seeds = {q: v.get("seed_sid") for q, v in queries.items()}
    if a.cmd == "sample":
        picked, sizes = draw(runs, seeds)
        INPUTS.mkdir(exist_ok=True)
        with SAMPLE.open("w") as f:
            for k, (name, r) in enumerate(picked):
                f.write(json.dumps({"id": f"T{k:03d}", "qid": r["qid"], "sid": r["sid"], "stratum": name,
                                    "stratum_size": sizes[name]}) + "\n")
        for b in range(0, len(picked), PER_BATCH):
            text = "".join(item_text(f"T{k:03d}", queries[r["qid"]]["query"], r)
                           for k, (_, r) in enumerate(picked[b:b + PER_BATCH], start=b))
            (INPUTS / f"batch_{b // PER_BATCH}.txt").write_text(text)
        (INPUTS / "rubric.txt").write_text(RUBRIC)
        print(f"{len(picked)} runs in {-(-len(picked) // PER_BATCH)} batches; strata {sizes} -> {INPUTS}")
        return
    sample = {r["id"]: r for r in read_jsonl(SAMPLE)}
    fable = {}
    for x in read_jsonl(LABELS):  # a later line for the same id (a re-grade) replaces the earlier one
        fable[x["id"]] = x["score"]
    judge = {(j["qid"], j["sid"]): j["score"] for j in read_jsonl(DATA / "judgments.jsonl")
             if j["judge"] == REFERENCE and j["executor"] == REFERENCE and j["score"] is not None}
    rows = [{**s, "judge": judge[(s["qid"], s["sid"])], "fable": fable[i],
             "judge_rel": int(judge[(s["qid"], s["sid"])] >= 4), "fable_rel": int(fable[i] >= 4)}
            for i, s in sample.items() if i in fable and (s["qid"], s["sid"]) in judge]
    sizes = {s["stratum"]: s["stratum_size"] for s in sample.values()}
    rep = {"sampled": len(sample), "graded": len(rows), "strata_population": sizes,
           "per_stratum": {}, "sample_unweighted": {}, "population_estimate": {}}
    for name in sorted(sizes):
        rs = [r for r in rows if r["stratum"] == name]
        rep["per_stratum"][name] = {"n": len(rs), "judge_relevant": sum(r["judge_rel"] for r in rs),
                                    "fable_relevant": sum(r["fable_rel"] for r in rs),
                                    "both_relevant": sum(r["judge_rel"] and r["fable_rel"] for r in rs),
                                    "agreement": round(float(np.mean([r["judge_rel"] == r["fable_rel"] for r in rs])), 4)}
    a_, b_ = [r["judge_rel"] for r in rows], [r["fable_rel"] for r in rows]
    rep["sample_unweighted"] = {
        "kappa": round(kappa(a_, b_), 3), "agreement": round(float(np.mean(np.array(a_) == np.array(b_))), 4),
        "weighted_kappa_5pt": round(weighted_kappa([r["judge"] for r in rows], [r["fable"] for r in rows]), 3),
        "judge_relevant": sum(a_), "fable_relevant": sum(b_), "both": sum(x and y for x, y in zip(a_, b_))}
    k, p = strat_kappa(rows, sizes)
    rng = random.Random(SEED)
    boots = []
    by = collections.defaultdict(list)
    for r in rows:
        by[r["stratum"]].append(r)
    for _ in range(2000):  # resample within each stratum
        s = [x for v in by.values() for x in (rng.choice(v) for _ in v)]
        kb, _ = strat_kappa(s, sizes)
        if kb is not None:
            boots.append(kb)
    boots.sort()
    rep["population_estimate"] = {
        "kappa": round(k, 3), "kappa_ci95": [round(boots[int(0.025 * len(boots))], 3),
                                             round(boots[int(0.975 * len(boots)) - 1], 3)],
        "agreement": round(p[(0, 0)] + p[(1, 1)], 4),
        "judge_relevant_rate": round(p[(1, 0)] + p[(1, 1)], 4), "fable_relevant_rate": round(p[(0, 1)] + p[(1, 1)], 4),
        "judge_precision_vs_fable": round(p[(1, 1)] / (p[(1, 0)] + p[(1, 1)]), 3) if p[(1, 0)] + p[(1, 1)] else None,
        "judge_recall_vs_fable": round(p[(1, 1)] / (p[(0, 1)] + p[(1, 1)]), 3) if p[(0, 1)] + p[(1, 1)] else None}
    (DATA / "fable_test_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
