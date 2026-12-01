"""Score every ranking of every pool against the execution labels.

Labels: relevant = the GPT-5.2 judge scores the GPT-5.2 executor's run 4 or 5. A candidate that failed to
connect or had no callable tools is not relevant. The judge never saw any probe or any ranking.

Rankings of each pool of 20 (higher is better; ties keep the pool's hybrid order):
- hybrid, bm25, dense: description retrieval (the pool order is hybrid);
- llm_desc: an LLM reading descriptions only (rerank.py), if present;
- probe: BIRT posterior mean theta from probe.py, if present, rescored with the settings frozen on dev
  (DATA/frozen_probe_settings.json, from tune_dev.py; no model calls). A query with no relevant candidate that
  was not probed (option B) gets the pool order: every order gives the same scores there;
- probe_march: the same probes scored with the March settings (the theta stored when probing);
- prior_only: the probing method's prior alone (retrieval similarity and tool coverage), no probe evidence;
- pass_rate: each server's relevant rate on the other queries of the same split (leave one query out),
  a query-independent quality signal;
- llm_desc_callable: the llm_desc reranker rerun with each server's live callable tools instead of the corpus
  tool list (rerank.py --tools-from), if present;
- exec_mini: just try the task: a GPT-5.4 mini agent with at most 2 tool calls attempts the request on every
  candidate and GPT-5.4 mini grades the run (cheap_exec.py), if present. Like the probe methods, these two were
  run only on scorable test queries; elsewhere every order scores the same, so the pool order is used.
  Both were added on 30 November (night) after Allen chose baselines B and C, before either had been run;
- random (mean over 200 shuffles) and oracle.

Metrics:
- success@1 on every query (the top pick works; 0 when nothing in the pool works);
- NDCG@5, P@5 and MRR on scorable queries (at least one relevant candidate).
Paired comparisons against hybrid (and of probe against llm_desc and against prior_only, which isolates
what the probe evidence adds; the prior_only comparison was added after the first test run): mean difference with a 95% paired bootstrap CI and a two-sided paired
randomisation p-value (10,000 sign flips), both seeded.

Usage: .venv/bin/python -I rank_eval.py --split dev   (writes DATA/rank_eval_<split>.json)
       add --exclude-hidden for the sensitivity check without candidates whose run hid tools
       (writes DATA/rank_eval_<split>_no_hidden.json; each ranking keeps its order over the remaining candidates)
Each run also writes <output>_per_query.json with every complete method's per-query metrics (for analyses.py).
"""
import argparse
import collections
import json
import math
import pathlib
import random
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import DATA, REFERENCE, read_jsonl  # noqa: E402

PIPELINE = pathlib.Path(__file__).resolve().parent.parent / "repos" / "probing-pipeline"

K = 5
SEED = 0


def ndcg(rel, k=K):
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(rel[:k]))
    ideal = sorted(rel, reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else None


def mrr(rel):
    return next((1.0 / (i + 1) for i, g in enumerate(rel) if g), 0.0)


def order_by(scores):
    """Indices sorted by score, highest first; ties keep pool (hybrid) order. None sorts last."""
    return sorted(range(len(scores)), key=lambda i: (-(scores[i] if scores[i] is not None else -1e18), i))


def rescore(rec, sigma, a):
    """theta of one probe record under prior sigma and discrimination a (None keeps each probe's own), using the
    pipeline's own score_agent on the stored prior mean and graded probes. No model calls."""
    from types import SimpleNamespace as NS
    if str(PIPELINE) not in sys.path:
        sys.path.insert(0, str(PIPELINE))
    from src.models.scoring import GaussianPrior
    from src.scoring.birt import score_agent
    sp = rec.get("scored_probes") or []
    probes = [NS(estimated_difficulty=p["difficulty"], discrimination=p["discrimination"] if a is None else a)
              for p in sp]
    return score_agent(GaussianPrior(mu=rec["prior_theta"], sigma=sigma), probes, [p["score"] for p in sp]).theta


def labels(runs, judgments):
    score = {(j["qid"], j["sid"]): j["score"] for j in judgments
             if j["judge"] == REFERENCE and j["executor"] == REFERENCE and j["score"] is not None}
    lab = {}
    for r in runs:
        if r["executor"] != REFERENCE:
            continue
        k = (r["qid"], r["sid"])
        if not r.get("connected") or r.get("stop") == "no_callable_tools":
            lab[k] = 0
        elif k in score:
            lab[k] = int(score[k] >= 4)
    return lab


def paired(a, b, n=10000, seed=SEED):
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) == 0:
        return None
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(d[rng.integers(0, len(d), len(d))])) for _ in range(2000)]
    flips = rng.choice([-1.0, 1.0], size=(n, len(d)))
    obs = abs(float(np.mean(d)))
    p = float(np.mean(np.abs((flips * d).mean(axis=1)) >= obs - 1e-12))
    return {"mean_diff": round(float(np.mean(d)), 4), "ci95": [round(float(np.percentile(boots, 2.5)), 4),
            round(float(np.percentile(boots, 97.5)), 4)], "p_randomisation": round(p, 4), "n": len(d)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=None)
    ap.add_argument("--exclude-hidden", action="store_true",
                    help="sensitivity check: drop candidates whose run hid any tool (n_hidden > 0) from every pool")
    a = ap.parse_args()
    queries = {q["qid"]: q for q in read_jsonl(DATA / "queries.jsonl")}
    pools = [p for p in read_jsonl(DATA / "pools.jsonl") if a.split is None or queries[p["qid"]].get("split") == a.split]
    runs = list(read_jsonl(DATA / "runs.jsonl"))
    lab = labels(runs, read_jsonl(DATA / "judgments.jsonl"))
    hidden = {(r["qid"], r["sid"]): (r.get("n_hidden") or 0) for r in runs if r["executor"] == REFERENCE}
    pools = [p for p in pools if all((p["qid"], s) in lab for s in p["candidates"])]  # fully labelled only
    precs = list(read_jsonl(DATA / "probes.jsonl"))
    frozen_path = DATA / "frozen_probe_settings.json"
    frozen = json.loads(frozen_path.read_text()) if frozen_path.exists() else None
    scorers = {"probe_march": {(r["qid"], r["sid"]): r.get("theta") for r in precs},
               "prior_only": {(r["qid"], r["sid"]): r.get("prior_theta") for r in precs}}
    scorers["probe"] = scorers["probe_march"] if frozen is None else {
        (r["qid"], r["sid"]): rescore(r, frozen["sigma"], frozen["discrimination"]) for r in precs}
    llm_desc = {(r["qid"], r["sid"]): r.get("score") for r in read_jsonl(DATA / "rerank_desc.jsonl")}
    from cheap_exec import scores as cheap_scores  # here, not at the top: cheap_exec imports labels from this file
    extra = {"llm_desc_callable": {(r["qid"], r["sid"]): r.get("score")
                                   for r in read_jsonl(DATA / "rerank_desc_callable.jsonl")},
             "exec_mini": cheap_scores(read_jsonl(DATA / "runs_cheap.jsonl"), read_jsonl(DATA / "judgments_cheap.jsonl"))}
    scorers.update({k: v for k, v in extra.items() if v})

    # leave-one-query-out pass rate within the split
    per_server = collections.defaultdict(dict)
    for p in pools:
        for s in p["candidates"]:
            per_server[s][p["qid"]] = lab[(p["qid"], s)]

    def pass_rate(qid, sid):
        other = [v for q, v in per_server[sid].items() if q != qid]
        return sum(other) / len(other) if other else None

    rng = random.Random(SEED)
    per_q = collections.defaultdict(dict)
    have = {"hybrid", "bm25", "dense", "pass_rate", "random", "oracle"}
    for p in pools:
        q, c = p["qid"], p["candidates"]
        rel = [lab[(q, s)] for s in c]
        ords = {"hybrid": list(range(len(c))), "bm25": order_by(p["bm25"]), "dense": order_by(p["dense"]),
                "pass_rate": order_by([pass_rate(q, s) for s in c]),
                "oracle": sorted(range(len(c)), key=lambda i: (-rel[i], i))}
        for name, sc in scorers.items():
            if all((q, s) in sc for s in c):
                ords[name] = order_by([sc[(q, s)] for s in c]); have.add(name)
            elif not any(rel):  # option B leaves most of these unprobed; every order scores the same here
                ords[name] = list(range(len(c)))
        if all((q, s) in llm_desc for s in c):
            ords["llm_desc"] = order_by([llm_desc[(q, s)] for s in c]); have.add("llm_desc")
        keep = [i for i, s in enumerate(c) if not (a.exclude_hidden and hidden.get((q, s), 0) > 0)]
        if not keep:
            continue
        ords = {name: [i for i in o if i in keep] for name, o in ords.items()}
        for name, o in ords.items():
            r = [rel[i] for i in o]
            per_q[name][q] = {"s1": float(r[0]), "ndcg": ndcg(r), "p5": sum(r[:K]) / K, "mrr": mrr(r)}
        shuf = []
        for _ in range(200):
            o = list(keep); rng.shuffle(o); r = [rel[i] for i in o]
            shuf.append((r[0], ndcg(r), sum(r[:K]) / K, mrr(r)))
        per_q["random"][q] = {"s1": float(np.mean([x[0] for x in shuf])),
                              "ndcg": None if shuf[0][1] is None else float(np.mean([x[1] for x in shuf])),
                              "p5": float(np.mean([x[2] for x in shuf])), "mrr": float(np.mean([x[3] for x in shuf]))}

    qids = sorted(per_q["hybrid"])
    scorable = [q for q in qids if per_q["hybrid"][q]["ndcg"] is not None]
    rep = {"split": a.split, "exclude_hidden": a.exclude_hidden, "queries_fully_labelled": len(qids), "scorable": len(scorable),
           "probe_settings": frozen or "march (no frozen_probe_settings.json)", "methods": {}, "vs_hybrid": {},
           "probe_vs_llm_desc": None, "probe_vs_prior_only": None, "probe_vs_llm_desc_callable": None,
           "probe_vs_exec_mini": None}
    for name in sorted(have):
        m = per_q[name]
        if not all(q in m for q in qids):
            continue
        rep["methods"][name] = {
            "success@1_all": round(float(np.mean([m[q]["s1"] for q in qids])), 4),
            "ndcg@5": round(float(np.mean([m[q]["ndcg"] for q in scorable])), 4) if scorable else None,
            "p@5": round(float(np.mean([m[q]["p5"] for q in scorable])), 4) if scorable else None,
            "mrr": round(float(np.mean([m[q]["mrr"] for q in scorable])), 4) if scorable else None}
        if name not in ("hybrid", "random", "oracle"):
            rep["vs_hybrid"][name] = {
                "success@1_all": paired([m[q]["s1"] for q in qids], [per_q["hybrid"][q]["s1"] for q in qids]),
                "ndcg@5": paired([m[q]["ndcg"] for q in scorable], [per_q["hybrid"][q]["ndcg"] for q in scorable])}
    # prior_only added 30 November after the first test run; llm_desc_callable and exec_mini on 30 November (night)
    for other in ("llm_desc", "prior_only", "llm_desc_callable", "exec_mini"):
        if "probe" in rep["methods"] and other in rep["methods"]:
            m, b = per_q["probe"], per_q[other]
            rep[f"probe_vs_{other}"] = {
                "success@1_all": paired([m[q]["s1"] for q in qids], [b[q]["s1"] for q in qids]),
                "ndcg@5": paired([m[q]["ndcg"] for q in scorable], [b[q]["ndcg"] for q in scorable])}
    out = DATA / f"rank_eval_{a.split or 'all'}{'_no_hidden' if a.exclude_hidden else ''}.json"
    out.write_text(json.dumps(rep, indent=1))
    # per-query metrics of every complete method, for analyses.py (same orderings as above)
    per_query = {name: {q: per_q[name][q] for q in qids} for name in rep["methods"]}
    out.with_name(out.stem + "_per_query.json").write_text(json.dumps({"qids": qids, "scorable": scorable,
                                                                       "per_query": per_query}))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
