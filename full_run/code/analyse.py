"""Pilot analysis: coverage, cost per run, executor and judge agreement.

Labels: relevant = reference judge score >= 4 on the reference executor's run.
A candidate that could not be connected or had no callable tools is not relevant.

Usage: .venv/bin/python -I analyse.py   (writes data/pilot_report.json)
"""
import collections
import csv
import json
import math
import pathlib
import random
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import DATA, REFERENCE, MINI, NANO, read_jsonl  # noqa: E402

JUDGES = [REFERENCE, MINI, NANO]
EXECUTORS = [REFERENCE, MINI]
# human_labels.csv: people, from label_page.html. fable_labels.csv: Claude Fable 5.2 (Claude Code subagents,
# high effort, same rubric and evidence as the judges). Never merged: the paper reports them separately.
LABEL_FILES = {"human": "human_labels.csv", "fable": "fable_labels.csv"}


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0:
        return None
    po = float(np.mean(a == b))
    cats = sorted(set(a) | set(b))
    pe = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in cats)
    return None if pe >= 1 else (po - pe) / (1 - pe)


def weighted_kappa(a, b, k=5):
    a, b = np.asarray(a) - 1, np.asarray(b) - 1
    if len(a) == 0:
        return None
    o = np.zeros((k, k))
    for x, y in zip(a, b):
        o[x, y] += 1
    o /= o.sum()
    e = np.outer(o.sum(1), o.sum(0))
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    d = (w * e).sum()
    return None if d == 0 else 1 - (w * o).sum() / d


def boot_ci(f, pairs, n=2000, seed=0):
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        s = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        v = f(s)
        if v is not None and not math.isnan(v):
            vals.append(v)
    if not vals:
        return None
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 3), round(vals[int(0.975 * len(vals)) - 1], 3)]


def ndcg_at(labels_in_order, k=5):
    gains = labels_in_order[:k]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(labels_in_order, reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return None if idcg == 0 else dcg / idcg


def main():
    runs = read_jsonl(DATA / "runs.jsonl")
    pools = read_jsonl(DATA / "pools.jsonl")
    judg = read_jsonl(DATA / "judgments.jsonl")
    ledger = read_jsonl(DATA / "ledger.jsonl")
    rep = {}

    # coverage
    by_kind = collections.defaultdict(collections.Counter)
    for r in runs:
        if r["executor"] != REFERENCE:
            continue
        k = r["kind"]
        by_kind[k]["runs"] += 1
        by_kind[k]["connected"] += bool(r.get("connected"))
        by_kind[k]["callable"] += bool(r.get("connected") and r.get("stop") != "no_callable_tools")
        by_kind[k]["used_a_tool"] += bool(r.get("n_tool_calls"))
    tot = collections.Counter()
    for c in by_kind.values():
        tot.update(c)
    rep["coverage"] = {k: dict(v) for k, v in by_kind.items()} | {"all": dict(tot)}
    errs = collections.Counter((r.get("error") or "").split(":")[0] for r in runs if r.get("error"))
    rep["run_errors"] = dict(errs.most_common(10))

    # cost per run and per judgment, from the ledger
    cost = collections.defaultdict(list)
    for e in ledger:
        cost[(e["tag"], e["model"])].append(e)
    per_exec_run = {}
    for m in EXECUTORS:
        n_runs = sum(1 for r in runs if r["executor"] == m and r.get("usage"))
        usd = sum(e["usd"] for e in cost[("exec", m)])
        per_exec_run[m] = {"runs_with_calls": n_runs, "usd": round(usd, 3),
                           "usd_per_run": round(usd / n_runs, 5) if n_runs else None,
                           "mean_prompt_tokens": round(np.mean([r["usage"].get("prompt_tokens", 0) for r in runs
                                                                if r["executor"] == m and r.get("usage")]), 0) if n_runs else None}
    rep["executor_cost"] = per_exec_run
    rep["judge_cost"] = {m: {"calls": len(cost[(f"judge:{m}", m)]),
                             "usd": round(sum(e["usd"] for e in cost[(f"judge:{m}", m)]), 3)} for m in JUDGES}
    rep["total_usd"] = round(sum(e["usd"] for e in ledger), 2)

    # scores
    score = {(j["judge"], j["qid"], j["sid"], j["executor"]): j["score"] for j in judg if j["score"] is not None}

    def label(qid, sid, executor=REFERENCE, judge=REFERENCE):
        s = score.get((judge, qid, sid, executor))
        return None if s is None else int(s >= 4)

    run_ok = {(r["qid"], r["sid"], r["executor"]): r for r in runs}

    def gold(qid, sid, executor=REFERENCE, judge=REFERENCE):
        r = run_ok.get((qid, sid, executor))
        if r is None:
            return None
        if not r.get("connected") or r.get("stop") == "no_callable_tools":
            return 0
        return label(qid, sid, executor, judge)

    # executor agreement under the reference judge
    pairs = []
    for p in pools:
        for sid in p["candidates"]:
            a, b = gold(p["qid"], sid, REFERENCE), gold(p["qid"], sid, MINI)
            if a is not None and b is not None:
                pairs.append((a, b))
    rep["executor_agreement"] = {
        "pairs": len(pairs),
        "relevant_rate": {REFERENCE: round(float(np.mean([a for a, _ in pairs])), 3) if pairs else None,
                          MINI: round(float(np.mean([b for _, b in pairs])), 3) if pairs else None},
        "agreement": round(float(np.mean([a == b for a, b in pairs])), 3) if pairs else None,
        "kappa": kappa(*zip(*pairs)) if pairs else None,
        "kappa_ci": boot_ci(lambda s: kappa(*zip(*s)), pairs) if pairs else None}

    # judge agreement with the reference judge, on the reference executor's runs
    ja = {}
    for m in [MINI, NANO]:
        xs = [(score[(REFERENCE, q, s, e)], score[(m, q, s, e)]) for (j, q, s, e) in score
              if j == REFERENCE and e == REFERENCE and (m, q, s, e) in score]
        if not xs:
            continue
        bin_pairs = [(int(a >= 4), int(b >= 4)) for a, b in xs]
        ja[m] = {"n": len(xs), "binary_agreement": round(float(np.mean([a == b for a, b in bin_pairs])), 3),
                 "kappa": kappa(*zip(*bin_pairs)), "kappa_ci": boot_ci(lambda s: kappa(*zip(*s)), bin_pairs),
                 "weighted_kappa_5pt": weighted_kappa(*zip(*xs))}
    rep["judge_vs_reference"] = ja

    # reference labels on the 150-run sample, if present. Human and Fable 5.2 labels are kept apart.
    for name, fname in LABEL_FILES.items():
        hl = DATA / fname
        if not hl.exists():
            continue
        smap = {r["id"]: r for r in read_jsonl(DATA / "label_sample.jsonl")}
        refs = []
        with hl.open() as f:
            for row in csv.DictReader(f):
                if row.get("score") and row["id"] in smap:
                    refs.append((smap[row["id"]], int(row["score"])))
        hv = {"n_labelled": len(refs), "relevant_rate": round(float(np.mean([h >= 4 for _, h in refs])), 3) if refs else None}
        for m in JUDGES:
            five = [(h, score.get((m, it["qid"], it["sid"], it["executor"]))) for it, h in refs]
            five = [(h, s) for h, s in five if s is not None]
            xs = [(int(h >= 4), int(s >= 4)) for h, s in five]
            if xs:
                hv[m] = {"n": len(xs), "kappa": kappa(*zip(*xs)), "kappa_ci": boot_ci(lambda s: kappa(*zip(*s)), xs),
                         "agreement": round(float(np.mean([a == b for a, b in xs])), 3),
                         "weighted_kappa_5pt": weighted_kappa(*zip(*five)),
                         "confusion_ref_rows_judge_cols": [[sum(1 for a, b in xs if a == i and b == j) for j in (0, 1)]
                                                           for i in (0, 1)]}
        rep[f"judge_vs_{name}"] = hv

    # pools: degenerate queries and a first look at ranking
    per_q, rank = [], collections.defaultdict(list)
    rng = random.Random(0)
    for p in pools:
        labs = [gold(p["qid"], s) for s in p["candidates"]]
        if any(l is None for l in labs):
            continue
        per_q.append(sum(labs))
        if 0 < sum(labs) < len(labs):
            order = {"hybrid": list(range(len(labs))),
                     "bm25": list(np.argsort(-np.array(p["bm25"]), kind="stable")),
                     "dense": list(np.argsort(-np.array(p["dense"]), kind="stable"))}
            for name, o in order.items():
                rank[name].append(ndcg_at([labs[i] for i in o]))
            rs = [ndcg_at([labs[i] for i in rng.sample(range(len(labs)), len(labs))]) for _ in range(200)]
            rank["random"].append(float(np.mean(rs)))
    rep["pools"] = {"complete": len(per_q), "relevant_per_query": per_q,
                    "no_relevant": sum(1 for x in per_q if x == 0),
                    "all_relevant": sum(1 for x in per_q if x == 20),
                    "ndcg5_on_nondegenerate": {k: round(float(np.mean(v)), 3) for k, v in rank.items()},
                    "n_nondegenerate": len(rank.get("hybrid", []))}

    # description-performance gap: the seed server (whose documentation produced the query) against execution
    queries = {q["qid"]: q for q in read_jsonl(DATA / "queries.jsonl")}
    pmap = {p["qid"]: p for p in pools}
    seed_in = [q for q in queries if queries[q]["seed_sid"] in pmap[q]["candidates"]]
    seed_ok = [q for q in seed_in if gold(q, queries[q]["seed_sid"]) == 1]
    any_rel = [q for q in queries if any(gold(q, s) == 1 for s in pmap[q]["candidates"])]
    top1_ok = [q for q in queries if gold(q, pmap[q]["candidates"][0]) == 1]
    rep["description_gap"] = {
        "queries": len(queries),
        "seed_in_pool": len(seed_in),
        "seed_rank_in_pool": sorted(pmap[q]["candidates"].index(queries[q]["seed_sid"]) for q in seed_in),
        "seed_completes_own_query": len(seed_ok),
        "queries_with_any_relevant": len(any_rel),
        "queries_where_only_relevant_is_seed": sum(
            1 for q in any_rel if [s for s in pmap[q]["candidates"] if gold(q, s) == 1] == [queries[q]["seed_sid"]]),
        "top1_by_description_relevant": len(top1_ok),
        "precision_at": {k: round(float(np.mean([gold(q, s) for q in queries for s in pmap[q]["candidates"][:k]])), 3)
                         for k in (1, 5, 20)}}

    out = DATA / "pilot_report.json"
    out.write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
