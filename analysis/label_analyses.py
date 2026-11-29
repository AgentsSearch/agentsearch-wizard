#!/usr/bin/env python3
"""Analyses that need per-pair labels, using the recovered March grades. No API calls.

Run recover_grades.py first. Writes analysis/out/label_analyses.json.
Binary relevance (grade >= 1) is used wherever possible, because it is unique for
every pair. Where a full grade is needed, the first fitting vector is used; in the
13 ambiguous queries the vectors differ only by all relevant agents being 1 or all
being 2, which leaves NDCG unchanged.
"""
from __future__ import annotations

import itertools
import json
import random
from pathlib import Path

import numpy as np
from scipy import stats

from eval_framework.config import load_config
from eval_framework.data_loader import load_dataset
from eval_framework.ranking import EnrichedCandidate, RankCandidate, compute_enriched_fp_only_scores, compute_enriched_scores, compute_rank_scores
from eval_framework.ranking_metrics import RankingEvaluator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def ece(pred, y, edges=(0, .2, .4, .6, .8, 1.0)):
    pred, y = np.asarray(pred), np.asarray(y)
    total = 0.0
    for i in range(5):
        lo, hi = edges[i], edges[i + 1]
        m = (pred >= lo) & ((pred <= hi) if i == 4 else (pred < hi))
        if m.any():
            total += m.sum() / len(pred) * abs(pred[m].mean() - y[m].mean())
    return float(total)


def main() -> None:
    ds = load_dataset(ROOT / "eval_output" / "dataset.json")
    rec = json.loads((HERE / "out" / "recovered_grades.json").read_text())["queries"]
    cfg = load_config(ROOT / "config" / "default.yaml").ranking
    grade = {(qid, aid): q["fits"][0][i] for qid, q in rec.items() for i, aid in enumerate(q["agent_ids"])}
    rel = {(qid, aid): v for qid, q in rec.items() for aid, v in q["relevant"].items()}
    out: dict = {}

    pairs = [(q, a) for q in ds.queries for a in q.agents]
    src = lambda a: "keyword_only" if a.semantic_score == 0.0 else "semantic_top5"

    # 1. How often each probe condition reorders the top five, against how often NDCG@5 moves.
    def order(q, cond):
        return [a.agent_id for a in sorted(q.agents, key=lambda a: getattr(a.rankings, cond))]
    def ndcg5(q, ids):
        return RankingEvaluator._ndcg([grade[(q.query_id, i)] for i in ids], 5)
    out["reorders"] = {}
    for cond in ("semantic_enriched", "semantic_enriched_fp", "probe_augmented"):
        top5 = sum(order(q, cond)[:5] != order(q, "semantic")[:5] for q in ds.queries)
        moved = sum(abs(ndcg5(q, order(q, cond)) - ndcg5(q, order(q, "semantic"))) > 1e-12 for q in ds.queries)
        same_set = sum(set(order(q, cond)[:5]) == set(order(q, "semantic")[:5]) for q in ds.queries)
        out["reorders"][cond] = {"top5_order_changed": top5, "ndcg5_changed": moved, "same_top5_set": same_set}

    # 2. Headroom: best possible reordering of the semantic top five, and a random order of the pool.
    oracle, rnd = [], []
    rng = random.Random(0)
    for q in ds.queries:
        sem = order(q, "semantic")
        top, rest = sem[:5], sem[5:]
        best = sorted(top, key=lambda i: -grade[(q.query_id, i)]) + rest
        oracle.append(ndcg5(q, best))
        vals = []
        for _ in range(2000):
            perm = sem[:]
            rng.shuffle(perm)
            vals.append(ndcg5(q, perm))
        rnd.append(np.mean(vals))
    out["headroom"] = {"oracle_rerank_semantic_top5_ndcg5": float(np.mean(oracle)),
                       "random_order_ndcg5": float(np.mean(rnd))}

    # 3. Do probe outcomes track relevance?
    probed = [(q, a) for q, a in pairs if a.testability_tier.value != "UNTESTABLE"]
    def outcomes(a):
        return [p.split(": ")[1] for p in a.probe_summary.split("; ") if p.endswith(("PASS", "FAIL"))]
    any_pass = [(q, a) for q, a in probed if "PASS" in outcomes(a)]
    only_fail = [(q, a) for q, a in probed if outcomes(a) and "PASS" not in outcomes(a)]
    r_pass = sum(rel[(q.query_id, a.agent_id)] for q, a in any_pass)
    r_fail = sum(rel[(q.query_id, a.agent_id)] for q, a in only_fail)
    frac = [outcomes(a).count("PASS") / len(outcomes(a)) for q, a in probed]
    ys = [rel[(q.query_id, a.agent_id)] for q, a in probed]
    out["probe_vs_relevance"] = {
        "n_probed": len(probed),
        "any_pass_relevant": [r_pass, len(any_pass)],
        "only_fail_relevant": [r_fail, len(only_fail)],
        "fisher_p": float(stats.fisher_exact([[r_pass, len(any_pass) - r_pass], [r_fail, len(only_fail) - r_fail]])[1]),
        "auc_pass_fraction": auc(frac, ys),
        "auc_theta_probed": auc([a.theta for q, a in probed], ys),
        "auc_semantic_probed": auc([a.semantic_score for q, a in probed], ys),
    }
    fp = [(q, a) for q, a in probed if a.testability_tier.value == "FULLY_PROBED"]
    yfp = [rel[(q.query_id, a.agent_id)] for q, a in fp]
    out["probe_vs_relevance"]["auc_theta_fp"] = auc([a.theta for q, a in fp], yfp)
    out["probe_vs_relevance"]["auc_semantic_fp"] = auc([a.semantic_score for q, a in fp], yfp)

    # 4. Relevance of the candidates that lost coverage.
    noprobe = [(q, a) for q, a in pairs if src(a) == "semantic_top5" and a.testability_tier.value == "UNTESTABLE" and a.probes_generated == 0]
    out["no_probe_relevant"] = [sum(rel[(q.query_id, a.agent_id)] for q, a in noprobe), len(noprobe)]
    out["relevant_by_source"] = {s: [sum(rel[(q.query_id, a.agent_id)] for q, a in pairs if src(a) == s),
                                     sum(1 for q, a in pairs if src(a) == s)] for s in ("semantic_top5", "keyword_only")}

    # 5. Calibration split by source, and Brier against a constant base rate.
    y_all = np.array([rel[(q.query_id, a.agent_id)] for q, a in pairs])
    th_all = np.array([a.theta for q, a in pairs])
    base = y_all.mean()
    cal = {"base_rate": float(base),
           "brier_theta_all": float(((th_all - y_all) ** 2).mean()),
           "brier_constant_all": float(((base - y_all) ** 2).mean())}
    for name, sel in [("untestable_semantic", lambda a: src(a) == "semantic_top5" and a.testability_tier.value == "UNTESTABLE"),
                      ("untestable_keyword_only", lambda a: src(a) == "keyword_only")]:
        yy = np.array([rel[(q.query_id, a.agent_id)] for q, a in pairs if sel(a)])
        tt = np.array([a.theta for q, a in pairs if sel(a)])
        cal[name] = {"n": int(len(yy)), "ece": ece(tt, yy),
                     "brier_theta": float(((tt - yy) ** 2).mean()),
                     "brier_constant": float(((yy.mean() - yy) ** 2).mean())}
    out["calibration"] = cal

    # 6. Effect of the approximate BIRT correction (theta / rho) on mean NDCG@5.
    def th(a, corr):
        return min(1.0, a.theta / a.prior_influence) if corr and a.testability_tier.value != "UNTESTABLE" else a.theta
    def ranks_to_order(r):
        return [aid for aid, _ in sorted(r.items(), key=lambda kv: kv[1])]
    delta = {}
    for name, fn in [("semantic_enriched", compute_enriched_scores), ("semantic_enriched_fp", compute_enriched_fp_only_scores)]:
        d = []
        for q in ds.queries:
            mk = lambda corr: fn([EnrichedCandidate(a.agent_id, th(a, corr), a.testability_tier.value, a.semantic_score) for a in q.agents], cfg)
            d.append(ndcg5(q, ranks_to_order(mk(True))) - ndcg5(q, ranks_to_order(mk(False))))
        delta[name] = float(np.mean(d))
    d = []
    for q in ds.queries:
        mk = lambda corr: compute_rank_scores([RankCandidate(a.agent_id, th(a, corr), a.sigma, a.prior_influence, a.testability_tier.value) for a in q.agents], cfg)
        d.append(ndcg5(q, ranks_to_order(mk(True))) - ndcg5(q, ranks_to_order(mk(False))))
    delta["probe_augmented"] = float(np.mean(d))
    out["birt_correction_delta_ndcg5"] = delta

    # 7. The Fully Probed stratum: group sizes and which queries decide it.
    groups = {}
    for q, a in fp:
        groups.setdefault(q.query_id, []).append(a)
    sizes = [len(v) for v in groups.values()]
    deciding = []
    for qid, ag in groups.items():
        if len(ag) < 2:
            continue
        q = next(x for x in ds.queries if x.query_id == qid)
        def sub(cond):
            ids = [a.agent_id for a in sorted(ag, key=lambda a: getattr(a.rankings, cond))]
            return RankingEvaluator._ndcg([grade[(qid, i)] for i in ids], 5)
        if abs(sub("semantic_enriched") - sub("semantic")) > 1e-12:
            deciding.append(qid)
    out["fully_probed_groups"] = {"n_groups": len(groups), "singletons": sizes.count(1),
                                  "sizes": sorted(sizes), "queries_where_enriched_differs": deciding}

    # 8. Power and a sign test.
    rr = json.loads((ROOT / "eval_output" / "ranking_results.json").read_text())
    pq = {(r["query_id"], r["condition"]): r["ndcg_at_5"] for r in rr["per_query"]}
    qids = sorted({r["query_id"] for r in rr["per_query"]})
    dif = np.array([pq[(i, "semantic_enriched")] - pq[(i, "semantic")] for i in qids])
    sd = float(dif.std(ddof=1))
    mde = float((stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * sd / np.sqrt(len(qids)))
    dp = np.array([pq[(i, "probe_augmented")] - pq[(i, "semantic")] for i in qids])
    w, l = int((dp > 0).sum()), int((dp < 0).sum())
    out["power"] = {"paired_sd_enr_sem": sd, "min_detectable_effect_80pct": mde}
    out["probe_sign_test"] = {"wins": w, "losses": l, "binomial_p": float(stats.binomtest(w, w + l, 0.5).pvalue)}

    (HERE / "out" / "label_analyses.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
