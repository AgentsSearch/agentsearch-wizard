#!/usr/bin/env python3
"""Draw a sample of query-agent pairs for human relevance labels. No API calls.

The sample is stratified by tier and by how the candidate entered the pool,
because the March judge grades are not available to stratify on:
20 Fully Probed, 20 Partially Probed, 10 Untestable from the semantic top 5
and 10 keyword-only. Profiles have the probe lines removed, so the human
labeller sees what the probe-blind judge sees.

Usage:
    python analysis/make_label_sample.py --out ../../labelling/label_sample.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from eval_framework.ground_truth import strip_probe_results

STRATA = [("FULLY_PROBED", "semantic_top5", 20), ("PARTIALLY_PROBED", "semantic_top5", 20),
          ("UNTESTABLE", "semantic_top5", 10), ("UNTESTABLE", "keyword_only", 10)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", type=Path, default=Path("eval_output/dataset.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    queries = json.loads(args.dataset.read_text())["queries"]
    pool = []
    for q in queries:
        for a in q["agents"]:
            source = "keyword_only" if a["semantic_score"] == 0.0 else "semantic_top5"
            pool.append((q, a, source))

    rows = []
    for tier, source, n in STRATA:
        cands = [x for x in pool if x[1]["testability_tier"] == tier and x[2] == source]
        for q, a, src in rng.sample(cands, min(n, len(cands))):
            rows.append({
                "query_id": q["query_id"], "agent_id": a["agent_id"],
                "query": q["query_text"],
                "agent_profile": strip_probe_results(a["agent_output"]),
                "grade_0_1_2": "", "notes": "",
            })
    rng.shuffle(rows)  # hide the strata from the labeller
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
