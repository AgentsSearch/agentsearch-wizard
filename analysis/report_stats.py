#!/usr/bin/env python3
"""Statistics for the paper from saved outputs. Makes no API calls.

Reads eval_output/ranking_results.json and eval_output/dataset.json and writes
analysis/out/report_stats.json and analysis/out/report_stats.md with:

- the report's Table 2 means, recomputed from per-query rows;
- 95% bootstrap confidence intervals over queries for every condition;
- paired differences between conditions with a bootstrap CI, an exact
  sign-flip permutation test and a Wilcoxon signed-rank test;
- probe coverage, split by how each candidate entered the pool.

Usage:
    python analysis/report_stats.py [--output-dir eval_output] [--seed 0]
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

CONDITIONS = ["keyword", "semantic", "probe_augmented", "semantic_enriched", "semantic_enriched_fp"]
METRICS = ["ndcg_at_5", "ndcg_at_10", "precision_at_5", "mrr"]
PAIRS = [
    ("semantic", "keyword"),
    ("semantic_enriched", "semantic"),
    ("semantic_enriched_fp", "semantic"),
    ("probe_augmented", "semantic"),
    ("semantic_enriched", "semantic_enriched_fp"),
]
N_BOOT = 10_000


def bootstrap_mean_ci(x: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean, resampling queries."""
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def sign_flip_p(d: np.ndarray, rng: np.random.Generator, n_mc: int = 200_000) -> float:
    """Two-sided paired permutation test on the mean difference.

    Exact when there are at most 20 non-zero differences, Monte Carlo otherwise.
    Zero differences do not change the statistic and are dropped.
    """
    nz = d[d != 0]
    if len(nz) == 0:
        return 1.0
    obs = abs(nz.sum())
    if len(nz) <= 20:
        signs = np.array(list(itertools.product([1, -1], repeat=len(nz))))
        null = np.abs(signs @ nz)
    else:
        signs = rng.choice([1, -1], size=(n_mc, len(nz)))
        null = np.abs(signs @ nz)
    return float((null >= obs - 1e-12).mean())


def load_per_query(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    rr = json.loads(path.read_text())
    table: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for row in rr["per_query"]:
        table[row["condition"]][row["query_id"]] = {m: row[m] for m in METRICS}
    return table, rr


def coverage(dataset: dict) -> dict:
    pairs = [(q["query_id"], a) for q in dataset["queries"] for a in q["agents"]]
    # A candidate with semantic_score 0.0 came only from keyword search and was
    # never sent to the probe service (pipeline.py probes vector results only).
    def source(a):
        return "keyword_only" if a["semantic_score"] == 0.0 else "semantic_top5"

    by_source_tier = Counter((source(a), a["testability_tier"]) for _, a in pairs)
    sent = [a for _, a in pairs if source(a) == "semantic_top5"]

    def reason(a):
        if a["testability_tier"] != "UNTESTABLE":
            return a["testability_tier"]
        if a["error_code"]:
            return f"error:{a['error_code']}"
        if a["probes_generated"] == 0:
            return "no_probe_generated"
        if a["probes_executed"] == 0:
            return "generated_not_executed"
        return "executed_all_discarded_low_confidence"

    per_query = defaultdict(Counter)
    for qid, a in pairs:
        per_query[qid][a["testability_tier"]] += 1

    return {
        "n_queries": len(dataset["queries"]),
        "n_pairs": len(pairs),
        "n_unique_agents": len({a["agent_id"] for _, a in pairs}),
        "pairs_by_tier": dict(Counter(a["testability_tier"] for _, a in pairs)),
        "pairs_by_source_and_tier": {f"{s}/{t}": n for (s, t), n in sorted(by_source_tier.items())},
        "sent_to_probing": len(sent),
        "sent_to_probing_by_outcome": dict(Counter(reason(a) for a in sent)),
        "queries_with_any_fully_probed": sum(1 for c in per_query.values() if c["FULLY_PROBED"] > 0),
        "queries_with_any_probed": sum(
            1 for c in per_query.values() if c["FULLY_PROBED"] + c["PARTIALLY_PROBED"] > 0
        ),
        "queries_with_2plus_fully_probed": sum(1 for c in per_query.values() if c["FULLY_PROBED"] >= 2),
        "candidates_per_query": dict(Counter(len(q["agents"]) for q in dataset["queries"])),
    }


def birt_shrinkage(dataset: dict) -> dict:
    """Rough size of the March BIRT error for probed pairs.

    The old update unrolls to theta_n = (mu * P0 + sum_i e_i) / P_n, where
    e_i = a_i (x_i - p_i). The corrected update is close to mu + sum_i e_i / P_i.
    So the old theta sits below the corrected one by about (1 - rho) * mu, with
    rho = P0 / P_n the saved prior influence. mu was not saved; theta / rho is
    used in its place, which ignores the probe evidence term.
    """
    out = {}
    for tier in ("PARTIALLY_PROBED", "FULLY_PROBED"):
        xs = [a for q in dataset["queries"] for a in q["agents"] if a["testability_tier"] == tier]
        rho = np.array([a["prior_influence"] for a in xs])
        theta = np.array([a["theta"] for a in xs])
        shrink = (1 - rho) * theta / rho
        out[tier] = {
            "n": len(xs),
            "mean_prior_influence": float(rho.mean()),
            "mean_shrink_estimate": float(shrink.mean()),
            "max_shrink_estimate": float(shrink.max()),
        }
    return out


def birt_sensitivity(dataset: dict) -> dict:
    """Rebuild the probe rankings from dataset fields, then again with theta / rho
    for probed pairs (the approximate correction above). Counts queries whose
    ranking changes. Also checks the saved ranks are reproduced exactly."""
    from eval_framework.config import load_config
    from eval_framework.ranking import (
        EnrichedCandidate, RankCandidate, compute_enriched_fp_only_scores,
        compute_enriched_scores, compute_rank_scores,
    )
    cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "default.yaml").ranking

    def th(a, corr):
        if corr and a["testability_tier"] != "UNTESTABLE":
            return min(1.0, a["theta"] / a["prior_influence"])
        return a["theta"]

    def enr(A, corr, fn):
        return fn([EnrichedCandidate(a["agent_id"], th(a, corr), a["testability_tier"], a["semantic_score"]) for a in A], cfg)

    def lcb(A, corr):
        return compute_rank_scores([RankCandidate(a["agent_id"], th(a, corr), a["sigma"], a["prior_influence"],
                                                  a["testability_tier"]) for a in A], cfg)

    res = {"saved_ranks_reproduced": 0, "changed_semantic_enriched": 0,
           "changed_semantic_enriched_fp": 0, "changed_probe_augmented": 0}
    for q in dataset["queries"]:
        A = q["agents"]
        saved_ok = (
            enr(A, False, compute_enriched_scores) == {a["agent_id"]: a["rankings"]["semantic_enriched"] for a in A}
            and enr(A, False, compute_enriched_fp_only_scores) == {a["agent_id"]: a["rankings"]["semantic_enriched_fp"] for a in A}
            and lcb(A, False) == {a["agent_id"]: a["rankings"]["probe_augmented"] for a in A}
        )
        res["saved_ranks_reproduced"] += int(saved_ok)
        res["changed_semantic_enriched"] += int(enr(A, False, compute_enriched_scores) != enr(A, True, compute_enriched_scores))
        res["changed_semantic_enriched_fp"] += int(enr(A, False, compute_enriched_fp_only_scores) != enr(A, True, compute_enriched_fp_only_scores))
        res["changed_probe_augmented"] += int(lcb(A, False) != lcb(A, True))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output-dir", type=Path, default=Path("eval_output"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    table, rr = load_per_query(args.output_dir / "ranking_results.json")
    dataset = json.loads((args.output_dir / "dataset.json").read_text())
    qids = sorted(table["semantic"])
    assert all(sorted(table[c]) == qids for c in CONDITIONS), "conditions cover different queries"

    out: dict = {"n_queries": len(qids), "seed": args.seed, "n_boot": N_BOOT}

    # Means and CIs per condition, checked against the saved aggregates.
    saved = {r["condition"]: r for r in rr["per_condition"]}
    out["conditions"] = {}
    for c in CONDITIONS:
        out["conditions"][c] = {}
        for m in METRICS:
            x = np.array([table[c][q][m] for q in qids])
            assert abs(x.mean() - saved[c][m]) < 1e-12, (c, m)
            lo, hi = bootstrap_mean_ci(x, rng)
            out["conditions"][c][m] = {"mean": float(x.mean()), "ci95": [lo, hi]}

    # Paired differences.
    out["paired"] = {}
    for a, b in PAIRS:
        key = f"{a}-{b}"
        out["paired"][key] = {}
        for m in METRICS:
            d = np.array([table[a][q][m] - table[b][q][m] for q in qids])
            lo, hi = bootstrap_mean_ci(d, rng)
            nz = d[d != 0]
            w_p = float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
            out["paired"][key][m] = {
                "mean_diff": float(d.mean()),
                "ci95": [lo, hi],
                "wins": int((d > 0).sum()),
                "losses": int((d < 0).sum()),
                "ties": int((d == 0).sum()),
                "p_sign_flip": sign_flip_p(d, rng),
                "p_wilcoxon": w_p,
            }

    out["coverage"] = coverage(dataset)
    out["birt_shrinkage"] = birt_shrinkage(dataset)
    out["birt_sensitivity"] = birt_sensitivity(dataset)

    # Stratified rows as saved (for the inventory).
    out["stratified_saved"] = rr["stratified"]

    out_dir = Path(__file__).resolve().parent / "out"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "report_stats.json").write_text(json.dumps(out, indent=2))
    (out_dir / "report_stats.md").write_text(render_md(out))
    print(render_md(out))


def render_md(out: dict) -> str:
    L = [f"# Report statistics ({out['n_queries']} queries, {out['n_boot']} bootstrap resamples, seed {out['seed']})", ""]
    L += ["## Conditions (mean, 95% bootstrap CI over queries)", "",
          "| Condition | NDCG@5 | NDCG@10 | P@5 | MRR |", "|---|---|---|---|---|"]
    for c, ms in out["conditions"].items():
        cells = [f"{ms[m]['mean']:.4f} [{ms[m]['ci95'][0]:.3f}, {ms[m]['ci95'][1]:.3f}]" for m in METRICS]
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L += ["", "## Paired differences (A minus B)", "",
          "| A - B | metric | mean diff | 95% CI | wins/losses/ties | p (sign-flip) | p (Wilcoxon) |",
          "|---|---|---|---|---|---|---|"]
    for key, ms in out["paired"].items():
        for m, r in ms.items():
            L.append(f"| {key} | {m} | {r['mean_diff']:+.4f} | [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] | "
                     f"{r['wins']}/{r['losses']}/{r['ties']} | {r['p_sign_flip']:.3f} | {r['p_wilcoxon']:.3f} |")
    L += ["", "## Coverage", "", "```", json.dumps(out["coverage"], indent=2), "```", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
