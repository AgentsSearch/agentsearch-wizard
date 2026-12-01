"""Every number and table the paper quotes about the full run, generated from the saved outputs. No model calls.

Reads DATA (full/data) and writes LaTeX into paper/arxiv/generated/:
- full_numbers.tex: one macro per quoted number (names start with \\F);
- tab_full_main.tex, tab_full_paired.tex, tab_full_hidden.tex, tab_full_judge.tex, tab_full_grid.tex,
  tab_full_split.tex, tab_full_ablation.tex, tab_full_length.tex, tab_full_runcost.tex.

Usage: AS_DATA=../data .venv/bin/python -I paper_numbers.py
"""
import collections
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import DATA, REFERENCE, cost_usd, read_jsonl  # noqa: E402
from rank_eval import labels  # noqa: E402

OUT = HERE.parent / "paper" / "arxiv" / "generated"
PILOT = HERE / "data" / "pilot_report.json"


def load(name):
    p = DATA / name
    return json.loads(p.read_text()) if p.exists() else None


def f3(x):
    return f"{x:.3f}"


def sgn(x):
    if abs(x) < 0.0005:  # no signed zero
        return "0.000"
    return f"{x:+.3f}".replace("-", "$-$")


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}\\%"


def num(n):
    return f"{n:,}"


def pval(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def prel(p):
    """p with its relation, for running text: $p<0.001$ or $p=0.23$."""
    return "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$" if p < 0.01 else f"$p={p:.2f}$"


def ci(c):
    return f"{c[0]:.3f} to {c[1]:.3f}".replace("-", "$-$")


class Macros:
    def __init__(self):
        self.lines = []

    def __setitem__(self, name, value):
        assert name.isalpha(), name
        self.lines.append(f"\\newcommand{{\\F{name}}}{{{value}\\xspace}}")


def main():
    M = Macros()
    queries = {q["qid"]: q for q in read_jsonl(DATA / "queries.jsonl")}
    split = {q: v["split"] for q, v in queries.items()}
    root = HERE.parent / "corpus"
    reg = json.loads((root / "registry_2026-11-29" / "summary.json").read_text())
    smp = json.loads((root / "full_sample_summary.json").read_text())
    M["RegistryActive"], M["Frame"] = num(reg["latest_active_servers"]), num(reg["frame_either"])
    M["Sample"], M["SampleRemote"], M["SampleStdio"] = num(smp["n"]), num(smp["by_kind"]["remote"]), num(smp["by_kind"]["stdio"])
    corpus = list(read_jsonl(DATA / "corpus.jsonl"))
    kinds = collections.Counter(s["spec"]["kind"] for s in corpus)
    M["Corpus"], M["Remote"], M["Stdio"] = num(len(corpus)), num(kinds["remote"]), num(kinds["stdio"])
    M["ToolsMedian"] = int(np.median([len(s.get("tools") or []) for s in corpus]))
    raw = list(read_jsonl(DATA / "queries_raw.jsonl"))
    M["QueriesRaw"], M["QueriesKept"] = num(len(raw)), num(len(queries))
    M["QueriesDropped"] = num(len(raw) - len(queries))
    M["Dev"] = num(sum(v == "dev" for v in split.values()))
    M["Test"] = num(sum(v == "test" for v in split.values()))
    pools = list(read_jsonl(DATA / "pools.jsonl"))
    M["PoolSize"] = len(pools[0]["candidates"])
    seed_in = [p for p in pools if queries[p["qid"]]["seed_sid"] in p["candidates"]]
    M["SeedInPool"] = pct(len(seed_in) / len(pools))
    M["SeedFirst"] = pct(sum(p["candidates"][0] == queries[p["qid"]]["seed_sid"] for p in pools) / len(pools))
    M["PoolServers"] = num(len({s for p in pools for s in p["candidates"]}))

    runs = list(read_jsonl(DATA / "runs.jsonl"))
    judgments = list(read_jsonl(DATA / "judgments.jsonl"))
    lab = labels(runs, judgments)
    ref = [r for r in runs if r["executor"] == REFERENCE]
    M["Runs"] = num(len(ref))
    M["Judged"] = num(sum(1 for j in judgments if j["judge"] == REFERENCE and j["executor"] == REFERENCE
                          and j["score"] is not None))
    M["ByRule"] = num(len(ref) - sum(1 for j in judgments if j["judge"] == REFERENCE and j["executor"] == REFERENCE
                                     and j["score"] is not None))

    test_runs = [r for r in ref if split[r["qid"]] == "test"]
    ok = [bool(r.get("connected")) and r.get("stop") != "no_callable_tools" for r in test_runs]  # callable after the filter
    M["TestRuns"] = num(len(test_runs))
    M["Runnable"] = pct(np.mean(ok))
    per_pool = collections.defaultdict(list)
    for r, o in zip(test_runs, ok):
        per_pool[r["qid"]].append(o)
    M["WorstPoolRunnable"] = pct(min(np.mean(v) for v in per_pool.values()), 0)
    M["HiddenShare"] = pct(np.mean([(r.get("n_hidden") or 0) > 0 for r in test_runs]))
    M["NoToolCallShare"] = pct(np.mean([(r.get("n_tool_calls") or 0) == 0 for r in test_runs if r.get("connected")]))
    test_lab = [lab[(r["qid"], r["sid"])] for r in test_runs]
    M["RelevantRate"] = pct(np.mean(test_lab))
    seed_lab = [lab[(q, v["seed_sid"])] for q, v in queries.items() if v["split"] == "test" and (q, v["seed_sid"]) in lab]
    M["SeedRelevant"] = pct(np.mean(seed_lab))
    M["SeedN"] = num(len(seed_lab))
    exec_usd = [cost_usd(REFERENCE, **{k: r["usage"][k] for k in ("prompt_tokens", "cached_tokens", "completion_tokens")})
                for r in runs if r.get("usage")]
    M["ExecPerRun"] = f"{np.mean(exec_usd):.4f}"

    ev = load("rank_eval_test.json")
    evd = load("rank_eval_dev.json")
    evh = load("rank_eval_test_no_hidden.json")
    M["TestScorable"], M["DevScorable"] = num(ev["scorable"]), num(evd["scorable"])
    M["TestScorableShare"] = pct(ev["scorable"] / ev["queries_fully_labelled"])
    m = ev["methods"]
    names = {"random": "Random", "bm25": "BM", "dense": "Dense", "hybrid": "Hybrid", "pass_rate": "PassRate",
             "llm_desc": "LLMDesc", "llm_desc_callable": "LLMCall", "prior_only": "Prior", "probe_march": "ProbeMarch",
             "probe": "Probe", "exec_mini": "Exec", "oracle": "Oracle"}
    for k, n in names.items():
        M[f"Ndcg{n}"] = f3(m[k]["ndcg@5"])
        M[f"Sone{n}"] = f3(m[k]["success@1_all"])
        M[f"Mrr{n}"] = f3(m[k]["mrr"])
        M[f"Pfive{n}"] = f3(m[k]["p@5"])
    pairs = {"ProbeHybrid": ev["vs_hybrid"]["probe"], "ProbeLLM": ev["probe_vs_llm_desc"],
             "ProbePrior": ev["probe_vs_prior_only"], "LLMHybrid": ev["vs_hybrid"]["llm_desc"],
             "PriorHybrid": ev["vs_hybrid"]["prior_only"], "BMHybrid": ev["vs_hybrid"]["bm25"],
             "DenseHybrid": ev["vs_hybrid"]["dense"], "MarchHybrid": ev["vs_hybrid"]["probe_march"],
             "ProbeLLMCall": ev["probe_vs_llm_desc_callable"], "ProbeExec": ev["probe_vs_exec_mini"],
             "ExecHybrid": ev["vs_hybrid"]["exec_mini"], "LLMCallHybrid": ev["vs_hybrid"]["llm_desc_callable"]}
    an = load("analyses_test.json")
    for n, k in (("ExecLLMCall", "exec_mini_vs_llm_desc_callable"), ("ExecPrior", "exec_mini_vs_prior_only"),
                 ("LLMCallLLM", "llm_desc_callable_vs_llm_desc")):
        pairs[n] = an["other_pairs"][k]
    for n, d in pairs.items():
        for metric, tag in (("ndcg@5", "Ndcg"), ("success@1_all", "Sone")):
            M[f"D{tag}{n}"] = sgn(d[metric]["mean_diff"])
            M[f"D{tag}{n}CI"] = ci(d[metric]["ci95"])
            M[f"D{tag}{n}P"] = prel(d[metric]["p_randomisation"])
    M["RelGainLLM"] = pct(ev["probe_vs_llm_desc"]["ndcg@5"]["mean_diff"] / m["llm_desc"]["ndcg@5"])
    M["RelGainHybrid"] = pct(ev["vs_hybrid"]["probe"]["ndcg@5"]["mean_diff"] / m["hybrid"]["ndcg@5"])
    M["RelGainLLMCall"] = pct(ev["probe_vs_llm_desc_callable"]["ndcg@5"]["mean_diff"] / m["llm_desc_callable"]["ndcg@5"])
    for k, n in names.items():  # success@1 over scorable tasks only
        if k in an["success@1_scorable"]:
            M[f"SoneSc{n}"] = f3(an["success@1_scorable"][k])
    for n, k in (("ProbeExec", "exec_mini"), ("ProbeLLMCall", "llm_desc_callable")):
        w = an["seed_split"]["all_scorable"]["probe_vs"][k]
        M[f"Win{n}"], M[f"Loss{n}"], M[f"Tie{n}"] = w["wins"], w["losses"], w["ties"]
    for n, k in (("ExecLLMCall", "exec_mini_vs_llm_desc_callable"),):
        w = an["other_pairs"][k]
        M[f"Win{n}"], M[f"Loss{n}"], M[f"Tie{n}"] = w["wins"], w["losses"], w["ties"]
    # Holm-adjusted p-values of probing against each baseline
    hadj = an["holm"]["adjusted"]
    M["HolmN"] = len(hadj)
    for b, n in (("llm_desc", "LLM"), ("llm_desc_callable", "LLMCall"), ("prior_only", "Prior"), ("exec_mini", "Exec"),
                 ("hybrid", "Hybrid")):
        for metric, tag in (("ndcg@5", "Ndcg"), ("success@1", "Sone")):
            if f"{b}|{metric}" in hadj:
                M[f"Holm{tag}Probe{n}"] = prel(hadj[f"{b}|{metric}"])
    # where the gain comes from: call success, task-independent health, seed split
    for sp_ in ("dev", "test"):
        tag = "Dev" if sp_ == "dev" else "Test"
        c = an["call_ok"][sp_]
        M[f"CallOkNdcg{tag}"], M[f"CallOkProbeNdcg{tag}"] = f3(c["call_ok"]["ndcg@5"]), f3(c["probe"]["ndcg@5"])
        M[f"DCallOk{tag}"], M[f"DCallOk{tag}CI"] = sgn(c["call_ok_minus_probe_ndcg"]["mean_diff"]), ci(c["call_ok_minus_probe_ndcg"]["ci95"])
        M[f"DCallOk{tag}P"] = prel(c["call_ok_minus_probe_ndcg"]["p_randomisation"])
        M[f"DCallOkSone{tag}"] = sgn(c["call_ok_minus_probe_s1"]["mean_diff"])
        M[f"DCallOkSone{tag}P"] = prel(c["call_ok_minus_probe_s1"]["p_randomisation"])
        M[f"CallOkSoneSc{tag}"], M[f"ProbeSoneSc{tag}"] = f3(c["call_ok"]["success@1_scorable"]), f3(c["probe"]["success@1_scorable"])
        h = an["health"][sp_]
        M[f"HealthNdcg{tag}"], M[f"HealthPriorNdcg{tag}"] = f3(h["health"]["ndcg@5"]), f3(h["prior_only"]["ndcg@5"])
        M[f"DHealth{tag}"], M[f"DHealth{tag}CI"] = sgn(h["health_minus_probe_ndcg"]["mean_diff"]), ci(h["health_minus_probe_ndcg"]["ci95"])
        M[f"DHealth{tag}P"] = prel(h["health_minus_probe_ndcg"]["p_randomisation"])
        M[f"DHealthPrior{tag}"] = sgn(h["health_minus_prior_ndcg"]["mean_diff"])
        M[f"DHealthPrior{tag}P"] = prel(h["health_minus_prior_ndcg"]["p_randomisation"])
    M["HealthW"] = an["health"]["w_chosen_on_dev"]
    ss = an["seed_split"]
    M["SeedOkN"], M["SeedBadN"] = ss["seed_relevant"]["n"], ss["seed_not_relevant"]["n"]
    M["SeedInPoolScorable"] = ss["seed_in_pool_scorable"]
    M["SeedAbsentN"] = ss["seed_not_relevant_seed_absent"]
    M["SeedFailInPoolN"] = ss["seed_not_relevant"]["n"] - ss["seed_not_relevant_seed_absent"]
    gs = ss["gain_share_seed_not_relevant"]
    M["GainShareLLMCall"], M["GainShareLLM"] = pct(gs["llm_desc_callable"], 0), pct(gs["llm_desc"], 0)
    M["GainSharePrior"], M["GainShareHybrid"] = pct(gs["prior_only"], 0), pct(gs["hybrid"], 0)
    for lab_, tag in (("seed_relevant", "SeedOk"), ("seed_not_relevant", "SeedBad")):
        for k, n in (("probe", "Probe"), ("llm_desc_callable", "LLMCall"), ("llm_desc", "LLMDesc"), ("prior_only", "Prior"),
                     ("exec_mini", "Exec"), ("hybrid", "Hybrid")):
            if k in ss[lab_]["ndcg@5"]:
                M[f"{tag}Ndcg{n}"] = f3(ss[lab_]["ndcg@5"][k])
        for k, n in (("llm_desc_callable", "LLMCall"), ("exec_mini", "Exec"), ("prior_only", "Prior")):
            d = ss[lab_]["probe_vs"][k]
            M[f"{tag}DProbe{n}"], M[f"{tag}DProbe{n}P"] = sgn(d["ndcg_diff"]["mean_diff"]), prel(d["ndcg_diff"]["p_randomisation"])
            M[f"{tag}DProbe{n}CI"] = ci(d["ndcg_diff"]["ci95"])
            M[f"{tag}WinProbe{n}"], M[f"{tag}LossProbe{n}"], M[f"{tag}TieProbe{n}"] = d["wins"], d["losses"], d["ties"]
    sf = an["seed_failures"]
    M["SeedFailN"] = sf["seed_in_pool"] - sf.get("relevant", 0)
    M["SeedFailWorked"], M["SeedFailErr"] = sf.get("calls_worked_judged_not_done", 0), sf.get("every_call_errored", 0)
    M["SeedFailConn"] = sf.get("no_connection_or_no_callable_tool", 0)
    M["SeedFailNoCall"] = sf.get("no_tool_call_some_tool_hidden", 0) + sf.get("no_tool_call_nothing_hidden", 0)
    co = an["concentration"]
    M["RelServers"], M["RelSlots"], M["RelTopCount"] = co["distinct_relevant_servers"], co["relevant_slots"], co["top5_counts"][0]
    er = an["exec_mini_runs"]
    M["ExecRuns"], M["ExecConnected"] = num(er["runs"]), pct(er["connected"] / er["runs"])
    M["ExecMeanCalls"], M["ExecJudged"] = f"{er['mean_server_calls']:.2f}", num(er["judged"])
    M["ProbeMeanCalls"] = f"{an['probe_calls_per_candidate']:.2f}"
    tm = an["timing_hours"]
    M["GapMinH"], M["GapMaxH"] = f"{tm['min_gap']:.0f}", f"{tm['max_gap']:.0f}"
    rr = list(read_jsonl(DATA / "rerank_desc_callable.jsonl"))
    M["RerankCorpusSlots"], M["RerankSlots"] = num(sum(r.get("tools_source") == "corpus" for r in rr)), num(len(rr))
    ga = an["grade_auc_all_calls_ok"]
    M["GradeAUC"], M["GradeAUCRel"], M["GradeAUCOther"] = f"{ga['auc']:.2f}", num(ga["relevant"]), num(ga["other"])

    # dev tuning
    tune = load("tune_dev.json")
    frozen = load("frozen_probe_settings.json")
    M["Sigma"], M["Discr"] = frozen["sigma"], frozen["discrimination"]
    M["GridN"] = len(tune["grid"])
    M["DevNdcgChosen"], M["DevNdcgMarch"] = f3(tune["chosen"]["ndcg"]), f3(tune["march"]["ndcg"])
    M["DevNdcgHybridProbed"] = f3(tune["hybrid_same_queries"]["ndcg"])
    M["DevNdcgProbe"], M["DevNdcgLLM"] = f3(evd["methods"]["probe"]["ndcg@5"]), f3(evd["methods"]["llm_desc"]["ndcg@5"])
    M["DevNdcgHybrid"] = f3(evd["methods"]["hybrid"]["ndcg@5"])
    grid = {(g["sigma"], g["discrimination"]): g["ndcg"] for g in tune["grid"]}
    sig = sorted({s for s, _ in grid})
    dis = [None] + sorted({a for _, a in grid if a is not None})
    rows = [" & ".join(["$\\sigma_0$"] + ["planner" if a is None else f"$a={a:g}$" for a in dis]) + " \\\\ \\midrule"]
    for s in sig:
        cells = []
        for a in dis:
            v = f3(grid[(s, a)])
            cells.append(f"\\textbf{{{v}}}" if (s, a) == (frozen["sigma"], frozen["discrimination"]) else v)
        rows.append(f"{s:g} & " + " & ".join(cells) + " \\\\")
    write("tab_full_grid.tex", "\\begin{tabular}{l" + "r" * len(dis) + "}\n\\toprule\n" + "\n".join(rows)
          + "\n\\bottomrule\n\\end{tabular}\n")

    # probing coverage on test
    probes = [r for r in read_jsonl(DATA / "probes.jsonl") if split[r["qid"]] == "test"]
    sel = load("probe_selection_test.json")
    M["ProbedQueries"] = num(len({r["qid"] for r in probes}))
    M["ProbedExtra"] = num(len(sel["extra_unscorable"]))
    M["ProbeJobs"] = num(len(probes))
    M["ProbeServers"] = num(len({r["sid"] for r in probes}))
    M["ProbeGraded"] = pct(np.mean([bool(r.get("scored_probes")) for r in probes]))
    M["ProbeNone"] = pct(np.mean([not r.get("scored_probes") for r in probes]))
    M["ProbeNotConnected"] = num(sum(r.get("connected") is False for r in probes))
    M["ProbePlanError"] = num(sum(bool(r.get("plan_error")) for r in probes))
    rp = load("reprobe_pairs_validation_fix.json")
    M["Reprobed"] = num(len(rp["pairs"])) if rp else "0"
    M["DevPlanError"] = num(sum(bool(r.get("plan_error")) for r in read_jsonl(DATA / "probes.jsonl") if split[r["qid"]] == "dev"))
    M["ProbeNothingPlanned"] = num(sum(not r.get("scored_probes") and r.get("connected") is not False
                                       and not r.get("plan_error") and not r.get("n_planned") for r in probes))
    tiers = collections.Counter(r.get("tier") for r in probes)
    M["TierFull"], M["TierPartial"] = pct(tiers["FULLY_PROBED"] / len(probes)), pct(tiers["PARTIALLY_PROBED"] / len(probes))
    M["TierUntestable"] = pct(tiers["UNTESTABLE"] / len(probes))
    nprobe = [len(r["scored_probes"]) for r in probes if r.get("scored_probes")]
    M["ProbesPerGraded"] = f"{np.mean(nprobe):.1f}"
    # cost per query of probing (task analysis once, then plan and score per candidate) and of the LLM reranker
    ledger = list(read_jsonl(DATA / "ledger.jsonl"))
    ta = collections.defaultdict(float)
    for x in ledger:
        if x["tag"] == "probe" and x.get("stage") == "task_analysis" and split.get(x.get("qid")) == "test":
            ta[x["qid"]] += x["usd"]
    job = collections.defaultdict(float)
    for r in probes:
        job[r["qid"]] += sum((v or {}).get("usd", 0) for v in (r.get("llm") or {}).values())
    per_q = [ta[q] + job[q] for q in job]
    M["ProbeCostQuery"] = f"{np.mean(per_q):.2f}"
    M["ProbeCostJob"] = f"{np.mean([sum((v or {}).get('usd', 0) for v in (r.get('llm') or {}).values()) for r in probes]):.3f}"
    rr_test = [x for x in ledger if x["tag"] == "rerank_desc"]
    M["RerankCostQuery"] = f"{sum(x['usd'] for x in rr_test[-590:]) / 590:.4f}"
    M["TotalSpend"] = f"{sum(x['usd'] for x in ledger):.0f}"
    co = an["cost"]
    M["RerankCallCostQuery"] = f"{co['rerank_desc_callable_per_task']:.4f}"
    M["ExecCostQuery"] = f"{co['exec_mini_per_task_standard']:.3f}"  # standard prices: a live ranker cannot batch
    M["ExecCostQueryBatch"] = f"{co['exec_mini_per_task']:.3f}"
    M["ExecJudgeCostRunStd"] = f"{co['exec_mini_judge_per_candidate_standard']:.4f}"
    M["ExecCostRun"] = f"{co['exec_mini_run_per_candidate']:.4f}"
    M["ExecJudgeCostRun"] = f"{co['exec_mini_judge_per_candidate']:.4f}"
    M["LabelCostQuery"] = f"{co['gpt52_label_per_task']:.2f}"
    M["JudgeCostRun"] = f"{co['gpt52_judge_per_candidate']:.4f}"
    M["ProbeOverExec"] = f"{np.mean(per_q) / co['exec_mini_per_task_standard']:.0f}"

    # tables: main and paired
    order = ["random", "bm25", "dense", "hybrid", "pass_rate", "llm_desc", "llm_desc_callable", "prior_only",
             "probe_march", "probe", "exec_mini", "oracle"]
    label = {"random": "Random order", "bm25": "BM25", "dense": "Dense (BGE-small)", "hybrid": "Hybrid (pool order)",
             "pass_rate": "Server pass rate", "llm_desc": "LLM reranker, registry tools",
             "llm_desc_callable": "LLM reranker, callable tools",
             "prior_only": "Probing prior only", "probe_march": "Probing, pipeline defaults",
             "probe": "Probing, dev settings", "exec_mini": "Just try the task", "oracle": "Oracle"}
    best = {c: max(m[k][c] for k in order if k != "oracle") for c in ("ndcg@5", "p@5", "mrr", "success@1_all")}
    rows = []
    for k in order:
        v = m[k]
        cell = [f"\\textbf{{{f3(v[c])}}}" if k != "oracle" and abs(v[c] - best[c]) < 5e-5 else f3(v[c])
                for c in ("ndcg@5", "p@5", "mrr", "success@1_all")]
        rows.append(f"{label[k]} & " + " & ".join(cell) + " \\\\" + (" \\midrule" if k in ("random", "pass_rate", "probe", "exec_mini") else ""))
    write("tab_full_main.tex", "\\begin{tabular}{lrrrr}\n\\toprule\nMethod & NDCG@5 & P@5 & MRR & S@1 \\\\ \\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    prow = [("Probing $-$ hybrid", pairs["ProbeHybrid"]), ("Probing $-$ LLM reranker (callable)", pairs["ProbeLLMCall"]),
            ("Probing $-$ LLM reranker (registry)", pairs["ProbeLLM"]), ("Probing $-$ prior only", pairs["ProbePrior"]),
            ("Probing $-$ just try", pairs["ProbeExec"]), ("Just try $-$ LLM reranker (callable)", pairs["ExecLLMCall"]),
            ("Just try $-$ prior only", pairs["ExecPrior"]),
            ("LLM reranker: callable $-$ registry", pairs["LLMCallLLM"])]
    rows = [f"{n} & {sgn(d['ndcg@5']['mean_diff'])} & {ci(d['ndcg@5']['ci95'])} & {pval(d['ndcg@5']['p_randomisation'])}"
            f" & {sgn(d['success@1_all']['mean_diff'])} & {ci(d['success@1_all']['ci95'])} & {pval(d['success@1_all']['p_randomisation'])} \\\\"
            for n, d in prow]
    write("tab_full_paired.tex", "\\begin{tabular}{lrrrrrr}\n\\toprule\n& \\multicolumn{3}{c}{NDCG@5 (scorable)} & "
          "\\multicolumn{3}{c}{S@1 (all)} \\\\ \\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nComparison & $\\Delta$ & 95\\% CI & $p$ & "
          "$\\Delta$ & 95\\% CI & $p$ \\\\ \\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # where the gain comes from: seed split and ablations
    ss = an["seed_split"]
    rows = []
    for k in ("hybrid", "llm_desc", "llm_desc_callable", "prior_only", "probe", "exec_mini"):
        rows.append(f"{label[k]} & " + " & ".join(f3(ss[g]["ndcg@5"][k]) for g in ("seed_relevant", "seed_not_relevant", "all_scorable"))
                    + " \\\\")
    write("tab_full_split.tex", "\\begin{tabular}{lrrr}\n\\toprule\n& Seed works & Seed fails or absent & All \\\\\n"
          f"Method & ($n={ss['seed_relevant']['n']}$) & ($n={ss['seed_not_relevant']['n']}$) & ($n={ss['all_scorable']['n']}$) \\\\ \\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    co_, he = an["call_ok"], an["health"]
    abl = [("Probing, dev settings", co_["dev"]["probe"]["ndcg@5"], co_["test"]["probe"]["ndcg@5"], None),
           ("Grades replaced by call success", co_["dev"]["call_ok"]["ndcg@5"], co_["test"]["call_ok"]["ndcg@5"],
            co_["test"]["call_ok_minus_probe_ndcg"]),
           (f"Prior $+ {he['w_chosen_on_dev']:g}\\times$ server health", he["dev"]["health"]["ndcg@5"], he["test"]["health"]["ndcg@5"],
            he["test"]["health_minus_probe_ndcg"]),
           ("Prior only", he["dev"]["prior_only"]["ndcg@5"], he["test"]["prior_only"]["ndcg@5"], None)]
    rows = [f"{n} & {f3(d)} & {f3(t)} & " + ("" if c is None else f"{sgn(c['mean_diff'])} ({ci(c['ci95'])})") + " \\\\"
            for n, d, t, c in abl]
    write("tab_full_ablation.tex", "\\begin{tabular}{lrrl}\n\\toprule\nScore & Dev & Test & Test $-$ probing (95\\% CI) \\\\ \\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # task length (post hoc, 1 December 2026) and the cost of an uncapped attempt by run length
    tl = an["task_length"]
    M["LenMedian"], M["LenShortN"] = f"{tl['median']:g}", num(tl["at_most_2"])
    M["LenRho"], M["LenRhoP"] = f"{tl['spearman_length_vs_probe_minus_exec']['rho']:.2f}", prel(tl["spearman_length_vs_probe_minus_exec"]["p"])
    gname = {"up_to_1": ("One", "0 to 1"), "1.5_to_2": ("Two", "1.5 to 2"), "2.5_to_3": ("Three", "2.5 to 3"), "over_3": ("Long", "over 3")}
    rows = []
    for g, (n, lab_) in gname.items():
        d = tl["groups"][g]
        M[f"Len{n}N"] = d["n"]
        M[f"Len{n}NdcgProbe"], M[f"Len{n}NdcgExec"] = f3(d["ndcg@5"]["probe"]), f3(d["ndcg@5"]["exec_mini"])
        M[f"Len{n}NdcgLLMCall"] = f3(d["ndcg@5"]["llm_desc_callable"])
        M[f"Len{n}DProbeExec"] = sgn(d["probe_minus_exec"]["mean_diff"])
        M[f"Len{n}DProbeExecCI"] = ci(d["probe_minus_exec"]["ci95"])
        M[f"Len{n}DProbeExecP"] = prel(d["probe_minus_exec"]["p_randomisation"])
        M[f"Len{n}Completes"] = pct(d["exec_completes_on_relevant"], 0)
        M[f"Len{n}AskedMore"] = pct(d["exec_asked_more_than_cap"], 0)
        rows.append(f"{lab_} & {d['n']} & {f3(d['ndcg@5']['probe'])} & {f3(d['ndcg@5']['exec_mini'])} & "
                    f"{f3(d['ndcg@5']['llm_desc_callable'])} & {pct(d['exec_completes_on_relevant'], 0)} \\\\")
    ec = [d["exec_cost_per_task_standard"] for d in tl["groups"].values()]
    pc = [d["probe_cost_per_task"] for d in tl["groups"].values()]
    M["LenExecCostMin"], M["LenExecCostMax"] = f"{min(ec):.2f}", f"{max(ec):.2f}"
    M["LenProbeCostMin"], M["LenProbeCostMax"] = f"{min(pc):.2f}", f"{max(pc):.2f}"
    write("tab_full_length.tex", "\\begin{tabular}{lrrrrr}\n\\toprule\n"
          "Calls needed & Tasks & Probing & Just try & Reranker & Just try completes \\\\ \\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    rc = an["cost_by_run_length"]
    M["ProbePlanShare"] = pct(rc["probe_planning_share_of_candidate_cost"], 0)
    rlab = {"0": "0", "1": "1", "2": "2", "3": "3", "4": "4", "5_to_9": "5 to 9", "10": "10 (limit)"}
    rows = []
    for g, lab_ in rlab.items():
        d = rc["groups"][g]
        rows.append(f"{lab_} & {num(d['runs'])} & {num(d['prompt_tokens'])} & {d['gpt52_per_task']:.2f} & {d['mini_prices_per_task']:.2f} \\\\")
    G = rc["groups"]
    M["RunCostZero"], M["RunCostTwo"], M["RunCostThree"] = (f"{G[k]['gpt52_per_task']:.2f}" for k in ("0", "2", "3"))
    M["RunCostTen"], M["RunCostTenMini"] = f"{G['10']['gpt52_per_task']:.2f}", f"{G['10']['mini_prices_per_task']:.2f}"
    M["RunTokZero"], M["RunTokTen"] = num(G["0"]["prompt_tokens"]), num(G["10"]["prompt_tokens"])
    M["RunTenN"] = num(G["10"]["runs"])
    write("tab_full_runcost.tex", "\\begin{tabular}{lrrrr}\n\\toprule\n"
          "Calls in run & Runs & Prompt tokens & GPT-5.2 & GPT-5.4 mini prices \\\\ \\midrule\n"
          + "\n".join(rows) + "\n\\midrule\n"
          f"Probing as run & & & & {an['cost']['probe_per_task']:.2f} \\\\\n"
          f"Just try, two calls & & & & {an['cost']['exec_mini_per_task_standard']:.2f} \\\\\n"
          "\\bottomrule\n\\end{tabular}\n")

    # without candidates whose run hid a tool
    mh = evh["methods"]
    M["HiddenScorable"] = num(evh["scorable"])
    for k, n in names.items():
        M[f"HNdcg{n}"] = f3(mh[k]["ndcg@5"])
    hp = {"ProbeLLM": evh["probe_vs_llm_desc"], "ProbePrior": evh["probe_vs_prior_only"], "ProbeHybrid": evh["vs_hybrid"]["probe"],
          "ProbeLLMCall": evh.get("probe_vs_llm_desc_callable"), "ProbeExec": evh.get("probe_vs_exec_mini")}
    hp = {k: v for k, v in hp.items() if v}
    for n, d in hp.items():
        M[f"HDNdcg{n}"] = sgn(d["ndcg@5"]["mean_diff"])
        M[f"HDNdcg{n}CI"] = ci(d["ndcg@5"]["ci95"])
        M[f"HDNdcg{n}P"] = prel(d["ndcg@5"]["p_randomisation"])
    rows = [f"{label[k]} & {f3(m[k]['ndcg@5'])} & {f3(mh[k]['ndcg@5'])} \\\\"
            for k in ["bm25", "dense", "hybrid", "llm_desc", "llm_desc_callable", "prior_only", "probe", "exec_mini"] if k in mh]
    write("tab_full_hidden.tex", "\\begin{tabular}{lrr}\n\\toprule\nMethod & All candidates & No hidden tools \\\\ \\midrule\n"
          + "\n".join(rows) + f"\n\\midrule\nScorable test queries & {ev['scorable']} & {evh['scorable']} \\\\"
          + "\n\\bottomrule\n\\end{tabular}\n")

    # label quality: pilot judges against Fable, the test check and the re-run
    pilot = json.loads(PILOT.read_text())["judge_vs_fable"] if PILOT.exists() else None
    fab = load("fable_test_report.json")
    rer = load("label_rerun_test.json")
    rows = []
    if pilot:
        for model, name in (("gpt-5.2-2025-12-11", "GPT-5.2"), ("gpt-5.4-mini-2026-03-17", "GPT-5.4 mini"),
                            ("gpt-5.4-nano-2026-03-17", "GPT-5.4 nano")):
            v = pilot[model]
            rows.append(f"Pilot: {name} vs Fable & {v['n']} & {v['kappa']:.2f} & {v['kappa_ci'][0]:.2f} to {v['kappa_ci'][1]:.2f}"
                        f" & {pct(v['agreement'])} \\\\")
        M["PilotKappa"] = f"{pilot['gpt-5.2-2025-12-11']['kappa']:.2f}"
    pe = fab["population_estimate"]
    M["FableKappa"], M["FableKappaCI"] = f"{pe['kappa']:.2f}", f"{pe['kappa_ci95'][0]:.2f} to {pe['kappa_ci95'][1]:.2f}"
    M["FableAgree"], M["FableN"] = pct(pe["agreement"]), fab["graded"]
    M["FableJudgeRate"], M["FableFableRate"] = pct(pe["judge_relevant_rate"]), pct(pe["fable_relevant_rate"])
    M["FablePrecision"], M["FableRecall"] = f"{pe['judge_precision_vs_fable']:.2f}", f"{pe['judge_recall_vs_fable']:.2f}"
    M["FableSampleKappa"] = f"{fab['sample_unweighted']['kappa']:.2f}"
    M["FableWeightedFive"] = f"{fab['sample_unweighted']['weighted_kappa_5pt']:.2f}"
    s = fab["per_stratum"]["seed"]
    M["FableSeedJudge"], M["FableSeedFable"], M["FableSeedBoth"] = s["judge_relevant"], s["fable_relevant"], s["both_relevant"]
    rows.append(f"Test: GPT-5.2 vs Fable$^\\ast$ & {fab['graded']} & {pe['kappa']:.2f} & {pe['kappa_ci95'][0]:.2f} to "
                f"{pe['kappa_ci95'][1]:.2f} & {pct(pe['agreement'])} \\\\")
    if rer:
        M["RerunPairs"], M["RerunKappa"] = num(rer["pairs_with_both_labels"]), f"{rer['kappa']:.2f}"
        M["RerunKappaCI"] = f"{rer['kappa_ci95'][0]:.2f} to {rer['kappa_ci95'][1]:.2f}"
        M["RerunAgree"] = pct(rer["agreement"])
        M["RerunRelFirst"], M["RerunRelSecond"] = rer["relevant_first"], rer["relevant_second"]
        M["RerunBoth"] = rer["table_first_by_second"]["11"]
        rows.append(f"Test: GPT-5.2 run twice & {num(rer['pairs_with_both_labels'])} & {rer['kappa']:.2f} & "
                    f"{rer['kappa_ci95'][0]:.2f} to {rer['kappa_ci95'][1]:.2f} & {pct(rer['agreement'])} \\\\")
    write("tab_full_judge.tex", "\\begin{tabular}{lrrrr}\n\\toprule\nCheck & $n$ & $\\kappa$ & 95\\% CI & Agreement \\\\ \\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    write("full_numbers.tex", "% Generated by pilot/paper_numbers.py from full/data. Do not edit by hand.\n"
          + "\n".join(M.lines) + "\n")
    print(f"{len(M.lines)} macros and 9 tables -> {OUT}")


def write(name, text):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text)


if __name__ == "__main__":
    main()
