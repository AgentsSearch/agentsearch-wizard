"""Choose the probing method's two scoring settings on the dev split. No model calls.

The settings are used only when probe results become a score (BIRT): planning, running and grading the
probes never see them. Each probe record keeps its prior mean and every graded probe (difficulty,
discrimination, grader score), so the scoring is redone here offline with the pipeline's own score_agent.

- prior sigma: how far probe evidence may move a server away from its description-based prior. Our priors
  have two signals (retrieval similarity, tool coverage), so the pipeline uses its "diffuse" sigma.
  March value 0.5.
- discrimination: how much one probe's pass or fail moves the estimate. March behaviour keeps the value the
  planner gave each probe (0.7 to 1.6 on dev); a number replaces it for every probe.

Metric: mean NDCG@5 over dev queries that are scorable (at least one relevant candidate) and fully probed.
Ties in theta keep the pool's hybrid order, as in rank_eval.py.
Rule (Allen, 30 November), fixed before the grid is read: take the setting with the highest dev NDCG@5.
Exact ties go to the higher dev MRR, then the higher success@1, then the setting nearest the March values
(sigma 0.5, each probe's own discrimination).

Usage: .venv/bin/python -I tune_dev.py   (writes DATA/tune_dev.json; copy "chosen" to
DATA/frozen_probe_settings.json once, which rank_eval.py then uses)
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import DATA, read_jsonl  # noqa: E402
from rank_eval import K, labels, mrr, ndcg, order_by, rescore  # noqa: E402

MARCH = (0.5, None)
SIGMAS = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0]
DISCRIMINATIONS = [None, 0.5, 1.0, 2.0, 4.0, 8.0]


def distance_from_march(g):
    """Steps away from the March setting along each grid axis, for breaking exact ties."""
    return abs(SIGMAS.index(g["sigma"]) - SIGMAS.index(MARCH[0])) + \
        abs(DISCRIMINATIONS.index(g["discrimination"]) - DISCRIMINATIONS.index(MARCH[1]))


def evaluate(pools, lab, recs, sigma, a):
    out = {"ndcg": [], "s1": [], "mrr": [], "p5": []}
    for p in pools:
        q, c = p["qid"], p["candidates"]
        rel = [lab[(q, s)] for s in c]
        r = [rel[i] for i in order_by([rescore(recs[(q, s)], sigma, a) for s in c])]
        out["ndcg"].append(ndcg(r)); out["s1"].append(float(r[0])); out["mrr"].append(mrr(r))
        out["p5"].append(sum(r[:K]) / K)
    return {k: round(float(np.mean(v)), 4) for k, v in out.items()}


def main():
    queries = {q["qid"]: q for q in read_jsonl(DATA / "queries.jsonl")}
    lab = labels(read_jsonl(DATA / "runs.jsonl"), read_jsonl(DATA / "judgments.jsonl"))
    recs = {(r["qid"], r["sid"]): r for r in read_jsonl(DATA / "probes.jsonl") if r.get("prior_theta") is not None}
    pools = [p for p in read_jsonl(DATA / "pools.jsonl") if queries[p["qid"]].get("split") == "dev"
             and all((p["qid"], s) in lab for s in p["candidates"])]
    scorable = [p for p in pools if any(lab[(p["qid"], s)] for s in p["candidates"])]
    probed = [p for p in scorable if all((p["qid"], s) in recs for s in p["candidates"])]

    hyb = {"ndcg": [], "s1": [], "mrr": [], "p5": []}
    for p in probed:
        r = [lab[(p["qid"], s)] for s in p["candidates"]]
        hyb["ndcg"].append(ndcg(r)); hyb["s1"].append(float(r[0])); hyb["mrr"].append(mrr(r))
        hyb["p5"].append(sum(r[:K]) / K)
    grid = [{"sigma": s, "discrimination": a, **evaluate(probed, lab, recs, s, a)}
            for s in SIGMAS for a in DISCRIMINATIONS]
    march = next(g for g in grid if (g["sigma"], g["discrimination"]) == MARCH)
    chosen = max(grid, key=lambda g: (g["ndcg"], g["mrr"], g["s1"], -distance_from_march(g)))
    rep = {"dev_scorable": len(scorable), "dev_scorable_fully_probed": len(probed),
           "hybrid_same_queries": {k: round(float(np.mean(v)), 4) for k, v in hyb.items()},
           "march": march, "chosen": chosen, "grid": grid}
    (DATA / "tune_dev.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "grid"}, indent=1))
    print("ndcg@5 by sigma (rows) and discrimination (columns: planner, " + ", ".join(map(str, DISCRIMINATIONS[1:])) + ")")
    for s in SIGMAS:
        print(f"{s:>5}", " ".join(f"{g['ndcg']:.3f}" for g in grid if g["sigma"] == s))


if __name__ == "__main__":
    main()
