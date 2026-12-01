"""Analyses that explain where the probing gain comes from. No model calls; every number is computed from saved
runs, probes, rerankings and the ledger.

Added on 30 November 2026 (night) after the sceptical review of the draft, with Allen's go-ahead (option A).
They are analyses, not new methods: the paper reports them as such.

1. call_ok: the probing method with every grade replaced by "the probe call returned without an error"
   (x = 1, else 0), scored with the same frozen settings. If this matches probing, the grader adds nothing
   measurable to the ranking. Reported on dev and test.
2. health: the probing prior plus w times a task-independent health score: the share of the server's labelling
   runs on the other queries of the same split that made at least one tool call without an error (0.5 if
   the server has no other query). w is chosen on dev from {0.1, 0.2, 0.3} by NDCG@5 and then applied to test.
   It reads labelling runs of other tasks, so it is an upper-bound style check of how much a generic liveness
   check could give, not a deployable method.
3. seed split: scorable test tasks split by whether the server the task was written from (the seed) is
   relevant. Per subset: mean NDCG@5 of each ranking and the per-task wins, losses and ties of probing.
4. Holm correction of the paired randomisation p-values of probing against each baseline (NDCG@5 and S@1),
   taken from rank_eval_test.json.
5. success@1 on scorable tasks only (rank_eval reports it over all tasks).
6. Cost per task of each ranking, from the ledger and the saved usage of each call.
7. Concentration: how often the most frequently relevant servers recur across test tasks.
9. Do grades separate relevant from other candidates when every probe call worked? AUC of the mean grade among
   test probe jobs with graded probes whose calls all returned without an error.
8. Why seed servers fail their own test task, from the labelling run: did not connect or had no callable tool;
   made no tool call (split by whether the filter hid a tool); every call returned an error; calls worked but the
   judge scored the run below 4.

Usage: .venv/bin/python -I analyses.py      (after rank_eval.py --split dev and --split test)
       writes DATA/analyses_test.json
"""
import collections
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import DATA, MINI, PRICES, REFERENCE, read_jsonl  # noqa: E402
from rank_eval import K, labels, mrr, ndcg, order_by, paired, rescore  # noqa: E402

WEIGHTS = (0.1, 0.2, 0.3)
BASELINES = ("hybrid", "llm_desc", "llm_desc_callable", "prior_only", "exec_mini")
SPLIT_METHODS = ("probe", "prior_only", "llm_desc", "llm_desc_callable", "exec_mini", "hybrid")


def usd(model, u, batch=False):
    p_in, p_c, p_out = PRICES[model]
    pt, ct, out = u.get("prompt_tokens", 0), u.get("cached_tokens", 0), u.get("completion_tokens", 0)
    return ((pt - ct) * p_in + ct * p_c + out * p_out) / 1e6 * (0.5 if batch else 1.0)


def holm(pvals):
    """Holm-adjusted p-values, same keys."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, run, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = round(run, 4)
    return out


def wlt(a, b, eps=1e-9):
    d = np.asarray(a, float) - np.asarray(b, float)
    return {"wins": int((d > eps).sum()), "losses": int((d < -eps).sum()), "ties": int((np.abs(d) <= eps).sum())}


def executed_calls(r):
    """Tool calls the server actually received (calls refused by the executor's limit are not counted)."""
    return sum(1 for st in r.get("steps") or [] if not str(st.get("output", "")).startswith("Tool call limit reached"))


def call_ok_record(r):
    """The probe record with each grade replaced by call success."""
    ok = {p["probe_id"]: bool(p.get("success")) for p in r.get("probes") or []}
    return {**r, "scored_probes": [{**p, "score": 1.0 if ok.get(p["probe_id"]) else 0.0}
                                   for p in r.get("scored_probes") or []]}


class Split:
    def __init__(self, split, frozen):
        self.split = split
        q = {x["qid"]: x for x in read_jsonl(DATA / "queries.jsonl")}
        self.queries = q
        runs = [r for r in read_jsonl(DATA / "runs.jsonl") if r["executor"] == REFERENCE and q[r["qid"]]["split"] == split]
        self.runs = {(r["qid"], r["sid"]): r for r in runs}
        self.lab = labels(runs, read_jsonl(DATA / "judgments.jsonl"))
        self.pools = {p["qid"]: p for p in read_jsonl(DATA / "pools.jsonl") if q[p["qid"]]["split"] == split
                      and all((p["qid"], s) in self.lab for s in p["candidates"])}
        self.scorable = sorted(x for x, p in self.pools.items() if any(self.lab[(x, s)] for s in p["candidates"]))
        self.recs = {(r["qid"], r["sid"]): r for r in read_jsonl(DATA / "probes.jsonl") if q[r["qid"]]["split"] == split}
        self.frozen = frozen
        ok = collections.defaultdict(dict)  # server -> query -> made a tool call without an error
        for (x, s), r in self.runs.items():
            ok[s][x] = any(not st.get("is_error") for st in r.get("steps") or [])
        self.ok = ok

    def metrics(self, score):
        """Per scorable query: (ndcg@5, success@1, mrr) of the ordering by score(qid, sid)."""
        out = {}
        for x in self.scorable:
            c = self.pools[x]["candidates"]
            rel = [self.lab[(x, s)] for s in c]
            r = [rel[i] for i in order_by([score(x, s) for s in c])]
            out[x] = (ndcg(r), float(r[0]), mrr(r))
        return out

    def health(self, x, s):
        other = [v for xx, v in self.ok[s].items() if xx != x]
        return float(np.mean(other)) if other else 0.5

    def theta(self, rec):
        return rescore(rec, self.frozen["sigma"], self.frozen["discrimination"])


def summary(m, n_all):
    v = list(m.values())
    return {"ndcg@5": round(float(np.mean([a for a, _, _ in v])), 4),
            "success@1_scorable": round(float(np.mean([b for _, b, _ in v])), 4),
            "success@1_all": round(float(sum(b for _, b, _ in v)) / n_all, 4)}


def main():
    frozen = json.loads((DATA / "frozen_probe_settings.json").read_text())
    rep = {"frozen_probe_settings": frozen}
    sp = {s: Split(s, frozen) for s in ("dev", "test")}
    n_all = {s: len(sp[s].pools) for s in sp}

    # 1 and 2: ablations on both splits
    probe_m, callok_m, health_m = {}, {}, {}
    for name, S in sp.items():
        missing = [x for x in S.scorable for s in S.pools[x]["candidates"] if (x, s) not in S.recs]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} scorable candidates without a probe record")
        th = {k: S.theta(r) for k, r in S.recs.items()}
        th_ok = {k: S.theta(call_ok_record(r)) for k, r in S.recs.items()}
        probe_m[name] = S.metrics(lambda x, s: th[(x, s)])
        callok_m[name] = S.metrics(lambda x, s: th_ok[(x, s)])
        health_m[name] = {w: S.metrics(lambda x, s, w=w: S.recs[(x, s)]["prior_theta"] + w * S.health(x, s))
                          for w in WEIGHTS}
    w_dev = max(WEIGHTS, key=lambda w: np.mean([a for a, _, _ in health_m["dev"][w].values()]))
    rep["call_ok"], rep["health"] = {}, {"weights_tried": list(WEIGHTS), "w_chosen_on_dev": w_dev}
    for name, S in sp.items():
        qs = S.scorable
        p_n = [probe_m[name][x][0] for x in qs]
        c_n = [callok_m[name][x][0] for x in qs]
        rep["call_ok"][name] = {"probe": summary(probe_m[name], n_all[name]), "call_ok": summary(callok_m[name], n_all[name]),
                                "call_ok_minus_probe_ndcg": paired(c_n, p_n),
                                "call_ok_minus_probe_s1": paired([callok_m[name][x][1] for x in qs],
                                                                 [probe_m[name][x][1] for x in qs])}
        h = health_m[name][w_dev]
        prior = S.metrics(lambda x, s: S.recs[(x, s)]["prior_theta"])
        rep["health"][name] = {"health": summary(h, n_all[name]), "prior_only": summary(prior, n_all[name]),
                               "health_minus_probe_ndcg": paired([h[x][0] for x in qs], p_n),
                               "health_minus_prior_ndcg": paired([h[x][0] for x in qs], [prior[x][0] for x in qs]),
                               "by_weight_ndcg": {str(w): round(float(np.mean([v[0] for v in health_m[name][w].values()])), 4)
                                                  for w in WEIGHTS}}

    # 3, 4 and 5 use rank_eval's per-query metrics so the orderings are exactly the reported ones
    T = sp["test"]
    pq = json.loads((DATA / "rank_eval_test_per_query.json").read_text())
    per = pq["per_query"]
    sc = pq["scorable"]
    if sorted(sc) != T.scorable:
        raise SystemExit("rank_eval scorable set differs from this script's")
    have = [m for m in SPLIT_METHODS if m in per]
    seed_ok = [x for x in sc if T.queries[x]["seed_sid"] in T.pools[x]["candidates"]
               and T.lab[(x, T.queries[x]["seed_sid"])]]
    seed_bad = [x for x in sc if x not in set(seed_ok)]
    rep["seed_split"] = {}
    for label, qs in (("seed_relevant", seed_ok), ("seed_not_relevant", seed_bad), ("all_scorable", sc)):
        d = {"n": len(qs), "ndcg@5": {m: round(float(np.mean([per[m][x]["ndcg"] for x in qs])), 4) for m in have},
             "success@1": {m: round(float(np.mean([per[m][x]["s1"] for x in qs])), 4) for m in have},
             "probe_vs": {}}
        for m in have:
            if m == "probe":
                continue
            a, b = [per["probe"][x]["ndcg"] for x in qs], [per[m][x]["ndcg"] for x in qs]
            d["probe_vs"][m] = {"ndcg_diff": paired(a, b), **wlt(a, b)}
        rep["seed_split"][label] = d
    seed_in_pool = sum(T.queries[x]["seed_sid"] in T.pools[x]["candidates"] for x in sc)
    rep["seed_split"]["seed_in_pool_scorable"] = seed_in_pool
    rep["seed_split"]["seed_not_relevant_seed_absent"] = sum(T.queries[x]["seed_sid"] not in T.pools[x]["candidates"]
                                                             for x in seed_bad)
    # share of probing's summed NDCG@5 gain over each baseline that comes from the seed_not_relevant tasks
    rep["seed_split"]["gain_share_seed_not_relevant"] = {
        m: round(sum(per["probe"][x]["ndcg"] - per[m][x]["ndcg"] for x in seed_bad)
                 / sum(per["probe"][x]["ndcg"] - per[m][x]["ndcg"] for x in sc), 3)
        for m in have if m != "probe" and abs(sum(per["probe"][x]["ndcg"] - per[m][x]["ndcg"] for x in sc)) > 1e-9}

    re_ = json.loads((DATA / "rank_eval_test.json").read_text())
    raw = {}
    for b in BASELINES:
        cmp = re_["vs_hybrid"].get("probe") if b == "hybrid" else re_.get(f"probe_vs_{b}")
        if cmp:
            raw[f"{b}|ndcg@5"] = cmp["ndcg@5"]["p_randomisation"]
            raw[f"{b}|success@1"] = cmp["success@1_all"]["p_randomisation"]
    rep["holm"] = {"family": sorted(raw), "raw": raw, "adjusted": holm(raw)}
    # comparisons among the baselines that rank_eval does not make (same paired test, same per-query values)
    qall = pq["qids"]
    rep["other_pairs"] = {}
    for a_, b_ in (("exec_mini", "llm_desc_callable"), ("exec_mini", "prior_only"), ("llm_desc_callable", "llm_desc"),
                   ("exec_mini", "hybrid")):
        if a_ in per and b_ in per:
            rep["other_pairs"][f"{a_}_vs_{b_}"] = {
                "ndcg@5": paired([per[a_][x]["ndcg"] for x in sc], [per[b_][x]["ndcg"] for x in sc]),
                "success@1_all": paired([per[a_][x]["s1"] for x in qall], [per[b_][x]["s1"] for x in qall]),
                **wlt([per[a_][x]["ndcg"] for x in sc], [per[b_][x]["ndcg"] for x in sc])}
    rep["success@1_scorable"] = {m: round(float(np.mean([per[m][x]["s1"] for x in sc])), 4) for m in per}

    # 6. cost per task
    ledger = read_jsonl(DATA / "ledger.jsonl")
    tagsum = collections.Counter()
    tagn = collections.Counter()
    for e in ledger:
        tagsum[e["tag"]] += e["usd"]
        tagn[e["tag"]] += 1
    probe_job = [sum(v.get("usd", 0) for v in (r.get("llm") or {}).values() if isinstance(v, dict))
                 for r in T.recs.values() if r.get("llm")]
    stage1 = [e["usd"] for e in ledger if e["tag"] == "probe" and e.get("stage") == "task_analysis"
              and T.queries.get(e.get("qid"), {}).get("split") == "test"]
    cheap_runs = [r for r in read_jsonl(DATA / "runs_cheap.jsonl") if r["executor"] == MINI]
    cheap_j = [j for j in read_jsonl(DATA / "judgments_cheap.jsonl") if j["judge"] == MINI]
    ref_runs = list(T.runs.values())
    ref_j = [j for j in read_jsonl(DATA / "judgments.jsonl") if j["judge"] == REFERENCE and j["executor"] == REFERENCE
             and T.queries[j["qid"]]["split"] == "test"]
    cost = {"probe_per_candidate": round(float(np.mean(probe_job)), 5) if probe_job else None,
            "probe_task_analysis_per_task": round(float(np.mean(stage1)), 5) if stage1 else None,
            "rerank_desc_per_task": round(tagsum["rerank_desc"] / max(1, len({(r["qid"]) for r in read_jsonl(DATA / "rerank_desc.jsonl")})), 5),
            "rerank_desc_callable_per_task": (round(tagsum["rerank_desc_callable"] / len({r["qid"] for r in read_jsonl(DATA / "rerank_desc_callable.jsonl")}), 5)
                                              if tagsum["rerank_desc_callable"] else None),
            "exec_mini_run_per_candidate": round(float(np.mean([usd(MINI, r.get("usage") or {}) for r in cheap_runs])), 5) if cheap_runs else None,
            "exec_mini_judge_per_candidate": round(float(np.mean([usd(MINI, j.get("usage") or {}, j.get("batch", False)) for j in cheap_j])), 5) if cheap_j else None,
            "exec_mini_judge_batch_share": round(float(np.mean([bool(j.get("batch")) for j in cheap_j])), 3) if cheap_j else None,
            # a live ranker cannot wait for the Batch API, so comparisons use standard prices for the grade
            "exec_mini_judge_per_candidate_standard": round(float(np.mean([usd(MINI, j.get("usage") or {}) for j in cheap_j])), 5) if cheap_j else None,
            "gpt52_run_per_candidate": round(float(np.mean([usd(REFERENCE, r.get("usage") or {}) for r in ref_runs if r.get("usage")])), 5),
            "gpt52_judge_per_candidate": round(float(np.mean([usd(REFERENCE, j.get("usage") or {}, j.get("batch", False)) for j in ref_j])), 5),
            "pool_size": 20}
    if cost["probe_per_candidate"] is not None:
        cost["probe_per_task"] = round(20 * cost["probe_per_candidate"] + (cost["probe_task_analysis_per_task"] or 0), 4)
    if cost["exec_mini_run_per_candidate"] is not None and cost["exec_mini_judge_per_candidate"] is not None:
        cost["exec_mini_per_task"] = round(20 * (cost["exec_mini_run_per_candidate"] + cost["exec_mini_judge_per_candidate"]), 4)
        cost["exec_mini_per_task_standard"] = round(20 * (cost["exec_mini_run_per_candidate"]
                                                          + cost["exec_mini_judge_per_candidate_standard"]), 4)
    cost["gpt52_label_per_task"] = round(20 * (cost["gpt52_run_per_candidate"] + cost["gpt52_judge_per_candidate"]), 4)
    rep["cost"] = cost
    # server calls per candidate: probes actually sent (not refused as not callable, not lost to a failed connection)
    sent = [sum(1 for pr in r.get("probes") or [] if not str(pr.get("error_info") or "").startswith(
        ("tool not callable", "connection failed"))) for r in T.recs.values()]
    rep["probe_calls_per_candidate"] = round(float(np.mean(sent)), 3)
    if cheap_runs:
        executed = [sum(1 for st in r.get("steps") or [] if not str(st.get("output", "")).startswith("Tool call limit reached"))
                    for r in cheap_runs if r.get("connected")]
        rep["exec_mini_runs"] = {"runs": len(cheap_runs), "connected": sum(bool(r.get("connected")) for r in cheap_runs),
                                 "mean_server_calls": round(float(np.mean(executed)), 3) if executed else None,
                                 "max_server_calls": max(executed) if executed else None,
                                 "judged": len(cheap_j), "unparsable": sum(j["score"] is None for j in cheap_j)}

    # 7. concentration of relevant servers across test tasks
    rel_by_server = collections.Counter(s for x in sc for s in T.pools[x]["candidates"] if T.lab[(x, s)])
    rep["concentration"] = {"relevant_slots": sum(rel_by_server.values()), "distinct_relevant_servers": len(rel_by_server),
                            "top5_counts": [c for _, c in rel_by_server.most_common(5)],
                            "tasks_touching_a_server_relevant_in_5_or_more": sum(
                                any(T.lab[(x, s)] and rel_by_server[s] >= 5 for s in T.pools[x]["candidates"]) for x in sc)}
    # 8. why seed servers fail their own task (test, seed in pool)
    why = collections.Counter()
    for x, p in T.pools.items():
        seed = T.queries[x]["seed_sid"]
        if seed not in p["candidates"]:
            continue
        r = T.runs[(x, seed)]
        st = r.get("steps") or []
        if T.lab[(x, seed)]:
            why["relevant"] += 1
        elif not r.get("connected") or r.get("stop") == "no_callable_tools":
            why["no_connection_or_no_callable_tool"] += 1
        elif not st:
            why["no_tool_call_some_tool_hidden" if (r.get("n_hidden") or 0) > 0 else "no_tool_call_nothing_hidden"] += 1
        elif all(z.get("is_error") for z in st):
            why["every_call_errored"] += 1
        else:
            why["calls_worked_judged_not_done"] += 1
    rep["seed_failures"] = dict(why, seed_in_pool=sum(why.values()))

    # 9. grade separation among candidates whose probe calls all worked
    pos, neg = [], []
    for (x, s_), r in T.recs.items():
        sp = r.get("scored_probes") or []
        ok = {pr["probe_id"]: bool(pr.get("success")) for pr in r.get("probes") or []}
        if not sp or not all(ok.get(pr["probe_id"]) for pr in sp) or (x, s_) not in T.lab:
            continue
        (pos if T.lab[(x, s_)] else neg).append(float(np.mean([pr["score"] for pr in sp])))
    pa, na = np.array(pos), np.array(neg)
    auc = float(np.mean([(v > na).mean() + 0.5 * (v == na).mean() for v in pa])) if len(pa) and len(na) else None
    rep["grade_auc_all_calls_ok"] = {"auc": round(auc, 3) if auc is not None else None, "relevant": len(pos), "other": len(neg)}
    # 10. timing: windows of executor calls in the ledger (gaps over an hour split windows). The test labelling run is
    # the longest GPT-5.2 window; the cheap baseline is the GPT-5.4 mini window.
    def windows(sel, gap=3600):
        out_ = []
        for t in sorted(e["t"] for e in ledger if sel(e)):
            if out_ and t - out_[-1][1] < gap:
                out_[-1][1] = t
            else:
                out_.append([t, t])
        return out_
    lab_w = max(windows(lambda e: e["tag"] == "exec" and e["model"] == REFERENCE), key=lambda w: w[1] - w[0])
    mini_w = windows(lambda e: e["tag"] == "exec" and e["model"] == MINI)
    if mini_w:
        rep["timing_hours"] = {"labelling_window": lab_w, "cheap_window": [mini_w[0][0], mini_w[-1][1]],
                               "min_gap": round((mini_w[0][0] - lab_w[1]) / 3600, 1),
                               "max_gap": round((mini_w[-1][1] - lab_w[0]) / 3600, 1)}
    # 11. task length (added 1 December 2026, post hoc, after Allen asked whether just trying depends on task size).
    # A task's length is the median number of calls the GPT-5.2 labelling executor (up to 10 allowed) made on the
    # relevant candidates of that task. Per group: NDCG@5 of each ranking, probing against just trying, how often the
    # capped attempt completed the task (mini grade >= 4) on a relevant candidate, how often the capped agent asked
    # for more calls than it was allowed, and the cost per task of each calling method.
    from scipy.stats import spearmanr
    need = {x: float(np.median([executed_calls(T.runs[(x, s)]) for s in T.pools[x]["candidates"] if T.lab[(x, s)]]))
            for x in sc}
    cj = {(j["qid"], j["sid"]): j for j in cheap_j}
    cheap_by = collections.defaultdict(list)
    for r in cheap_runs:
        cheap_by[r["qid"]].append(r)
    exec_cost = {x: sum(usd(MINI, r.get("usage") or {}) + usd(MINI, (cj.get((x, r["sid"])) or {}).get("usage") or {})
                        for r in cheap_by[x]) for x in sc}
    probe_cost = collections.Counter()
    for (x, s_), r in T.recs.items():
        probe_cost[x] += sum(v.get("usd", 0) for v in (r.get("llm") or {}).values() if isinstance(v, dict))
    for e in ledger:
        if e["tag"] == "probe" and e.get("stage") == "task_analysis" and e.get("qid") in probe_cost:
            probe_cost[e["qid"]] += e["usd"]

    def completes(x):
        g = [(cj.get((x, s)) or {}).get("score") for s in T.pools[x]["candidates"] if T.lab[(x, s)]]
        return float(np.mean([v is not None and v >= 4 for v in g]))

    groups = {}
    for name, lo, hi in (("up_to_1", -1, 1), ("1.5_to_2", 1, 2), ("2.5_to_3", 2, 3), ("over_3", 3, 1e9)):
        qs = [x for x in sc if lo < need[x] <= hi]
        a, b = [per["probe"][x]["ndcg"] for x in qs], [per["exec_mini"][x]["ndcg"] for x in qs]
        groups[name] = {"n": len(qs),
                        "ndcg@5": {m: round(float(np.mean([per[m][x]["ndcg"] for x in qs])), 4)
                                   for m in ("probe", "exec_mini", "llm_desc_callable", "hybrid")},
                        "probe_minus_exec": paired(a, b), **wlt(a, b),
                        "exec_completes_on_relevant": round(float(np.mean([completes(x) for x in qs])), 3),
                        "exec_asked_more_than_cap": round(float(np.mean([(r.get("n_tool_calls") or 0) > 2
                                                                         for x in qs for r in cheap_by[x]])), 3),
                        "exec_cost_per_task_standard": round(float(np.mean([exec_cost[x] for x in qs])), 4),
                        "probe_cost_per_task": round(float(np.mean([probe_cost[x] for x in qs])), 4)}
    rho = spearmanr([need[x] for x in sc], [per["probe"][x]["ndcg"] - per["exec_mini"][x]["ndcg"] for x in sc])
    rep["task_length"] = {"measure": "median executed calls of the GPT-5.2 labelling run over relevant candidates",
                          "median": float(np.median(list(need.values()))),
                          "at_most_2": sum(v <= 2 for v in need.values()), "n": len(sc), "groups": groups,
                          "spearman_length_vs_probe_minus_exec": {"rho": round(float(rho.statistic), 3),
                                                                  "p": round(float(rho.pvalue), 4)}}

    # 12. cost of an uncapped attempt by run length: the GPT-5.2 labelling runs on test are exactly "run the whole
    # task on the candidate" (up to 10 calls, outputs cut at 6,000 characters), graded by GPT-5.2. Standard prices.
    jref = {(j["qid"], j["sid"]): j for j in ref_j}
    by_len = collections.defaultdict(list)
    for k, r in T.runs.items():
        if not r.get("connected") or not r.get("usage"):
            continue
        n = executed_calls(r)
        g = str(n) if n <= 4 else ("5_to_9" if n < 10 else "10")
        ju = (jref.get(k) or {}).get("usage") or {}
        by_len[g].append((usd(REFERENCE, r["usage"]), usd(REFERENCE, ju), usd(MINI, r["usage"]), usd(MINI, ju),
                          r["usage"].get("prompt_tokens", 0)))
    plan_usd = sum(v.get("usd", 0) for r in T.recs.values() for k_, v in (r.get("llm") or {}).items()
                   if isinstance(v, dict) and k_ == "plan")
    all_usd = sum(v.get("usd", 0) for r in T.recs.values() for v in (r.get("llm") or {}).values() if isinstance(v, dict))
    rep["cost_by_run_length"] = {
        "pool_size": 20,
        "groups": {g: {"runs": len(v), "prompt_tokens": int(np.mean([t[4] for t in v])),
                       "gpt52_per_candidate": round(float(np.mean([t[0] + t[1] for t in v])), 4),
                       "gpt52_per_task": round(20 * float(np.mean([t[0] + t[1] for t in v])), 3),
                       "mini_prices_per_task": round(20 * float(np.mean([t[2] + t[3] for t in v])), 3)}
                   for g, v in sorted(by_len.items(), key=lambda kv: (len(kv[0]), kv[0]))},
        "probe_planning_share_of_candidate_cost": round(plan_usd / all_usd, 3)}

    out = DATA / "analyses_test.json"
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
