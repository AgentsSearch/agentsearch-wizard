#!/usr/bin/env python3
"""Recover the March judge grades from the saved per-query metrics. No API calls.

The grade cache (_grade_cache.json) was not committed. But ranking_results.json
stores NDCG@5, NDCG@10, P@5 and MRR for five known orderings of every query's
candidate pool. With 6 to 10 candidates per query, every grade vector in
{0, 1, 2}^n can be tried, and the ones that reproduce all 20 saved numbers kept.

Output: analysis/out/recovered_grades.json with, per query, every grade vector
that fits, and a 'relevant' flag (grade >= 1) when all fitting vectors agree on it.
The script then checks the result against calibration_results.json and the
stratified table, which were not used in the search.

Usage: python analysis/recover_grades.py [--output-dir eval_output]
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from eval_framework.calibration import CalibrationEvaluator
from eval_framework.data_loader import load_dataset
from eval_framework.models import RelevanceGrade
from eval_framework.ranking_metrics import CONDITIONS, RankingEvaluator

TOL = 1e-9
METRICS = ("ndcg_at_5", "ndcg_at_10", "precision_at_5", "mrr")


def metrics(rels: list[int]) -> tuple[float, float, float, float]:
    return (RankingEvaluator._ndcg(rels, 5), RankingEvaluator._ndcg(rels, 10),
            RankingEvaluator._precision_at_k(rels, 5), RankingEvaluator._mrr(rels))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output-dir", type=Path, default=Path("eval_output"))
    args = ap.parse_args()
    ds = load_dataset(args.output_dir / "dataset.json")
    rr = json.loads((args.output_dir / "ranking_results.json").read_text())
    saved = {(r["query_id"], r["condition"]): tuple(r[m] for m in METRICS) for r in rr["per_query"]}

    out = {}
    n_unique = 0
    for q in ds.queries:
        ids = [a.agent_id for a in q.agents]
        # Same orderings as RankingEvaluator: stable sort on each condition's rank.
        orders = {c: [ids.index(a.agent_id) for a in sorted(q.agents, key=lambda a: getattr(a.rankings, c))]
                  for c in CONDITIONS}
        fits = []
        for g in itertools.product((0, 1, 2), repeat=len(ids)):
            if all(max(abs(x - y) for x, y in zip(metrics([g[i] for i in orders[c]]), saved[(q.query_id, c)])) < TOL
                   for c in CONDITIONS):
                fits.append(list(g))
        if not fits:
            raise SystemExit(f"no grade vector fits {q.query_id}")
        n_unique += len(fits) == 1
        rel = [int(f[i] >= 1) for f in fits for i in range(len(ids))]
        relevant = {}
        for i, aid in enumerate(ids):
            vals = {int(f[i] >= 1) for f in fits}
            relevant[aid] = vals.pop() if len(vals) == 1 else None
        out[q.query_id] = {"agent_ids": ids, "fits": fits, "relevant": relevant}

    # Independent check: calibration and stratified results were not used above.
    binary_unique = all(v is not None for q in out.values() for v in q["relevant"].values())
    grades = [RelevanceGrade(query_id=qid, agent_id=aid, grade=q["fits"][0][i], justification="", judge_confidence=1.0)
              for qid, q in out.items() for i, aid in enumerate(q["agent_ids"])]
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    cal = CalibrationEvaluator(ds, grades, tmp)
    recs = [(a.theta, out[q.query_id]["relevant"][a.agent_id], a.testability_tier.value)
            for q in ds.queries for a in q.agents]
    ece = cal._compute_ece(cal._compute_buckets(recs), len(recs))
    saved_cal = json.loads((args.output_dir / "calibration_results.json").read_text())
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        strat = RankingEvaluator(ds, grades, tmp).evaluate().stratified
    saved_strat = {(s["tier"], s["condition"]): s["ndcg_at_5"] for s in rr["stratified"]}
    strat_diff = max(abs(s.ndcg_at_5 - saved_strat[(s.tier, s.condition)]) for s in strat)

    report = {
        "n_queries": len(out),
        "queries_with_unique_grades": n_unique,
        "binary_relevance_unique_for_all_pairs": binary_unique,
        "check_overall_ece": {"recovered": ece, "saved": saved_cal["ece"]},
        "check_stratified_max_abs_diff": strat_diff,
        "queries": out,
    }
    path = Path(__file__).resolve().parent / "out" / "recovered_grades.json"
    path.write_text(json.dumps(report, indent=1))
    print(f"unique grade vectors: {n_unique}/{len(out)} queries; binary unique for all pairs: {binary_unique}")
    print(f"overall ECE recovered {ece:.6f} vs saved {saved_cal['ece']:.6f}; stratified max diff {strat_diff:.2e}")
    print("wrote", path)


if __name__ == "__main__":
    main()
