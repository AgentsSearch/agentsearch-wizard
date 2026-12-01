# Full run: code and data for "Towards an Agent Search Engine"

This directory holds the code and the saved outputs behind every number in the paper. The ranking evaluation, the analyses and the paper's numbers and tables can be recomputed from the saved data without any model call.

## Layout

| Path | Contents |
|---|---|
| `code/` | The experiment scripts and their tests. `README.md` and `RESULTS.md` describe the 30-task pilot that came first. |
| `code/data/pilot_report.json` | Pilot results, read by `paper_numbers.py`. |
| `sandbox/` | Discovery sweep: starts each self-hosted server in Docker or connects to its remote endpoint, then lists its tools. It never calls a tool. |
| `sandbox/runs/` | Discovery targets and results for the full run and the pilot (gzipped). |
| `corpus/` | Registry crawl summary, the processed registry table (gzipped) and the scripts that built it and drew the server sample. |
| `data/` | Saved outputs of the full run (gzipped). |
| `redaction_report.json` | How many credential-like values were masked in each file (see the end of this file). |

The scripts find each other through relative paths. Keep this layout. Scoring imports the probing pipeline from `repos/probing-pipeline` next to `code/`. Clone it there:

```bash
git clone -b arxiv-fixes https://github.com/AgentsSearch/probing-pipeline full_run/repos/probing-pipeline
```

The raw registry crawl (about 390 MB of API pages) is not included. `corpus/scripts/crawl_registry.py` fetches it again from the official MCP registry. Live servers change, which means a new crawl will not match ours exactly. We can share our copy on request.

## Recompute the results without model calls

```bash
cd full_run/data && gunzip -k *.gz && for f in *.tar.gz; do tar xzf "$f"; done
cd ../sandbox/runs && gunzip -k *.gz
cd ../../corpus/registry_2026-11-29 && gunzip -k servers.jsonl.gz
cd ../../code
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt -e ../repos/probing-pipeline
export AS_DATA=$PWD/../data
.venv/bin/python -I rank_eval.py --split dev
.venv/bin/python -I rank_eval.py --split test
.venv/bin/python -I rank_eval.py --split test --exclude-hidden
.venv/bin/python -I analyses.py
.venv/bin/python -I paper_numbers.py
.venv/bin/python -I -m pytest -q tests
```

`paper_numbers.py` writes the LaTeX macros and tables into `paper/arxiv/generated/` next to `code/`.

## Scripts that make paid model calls

These need an OpenAI key in the file named by `AS_SECRETS` (default `~/agentsearch-arxiv/secrets/.env`). Each one logs every call with its tokens and cost to `data/ledger.jsonl` and stops at the cap in `PILOT_CAP_USD`.

| Script | What it calls |
|---|---|
| `querygen.py` | GPT-5.2 writes tasks from server documentation |
| `screen.py` | GPT-5.2 screens tasks nobody could complete |
| `execute.py` | GPT-5.2 (labels) or GPT-5.4 mini (just try the task) runs each task on each candidate |
| `judge.py` | GPT-5.2 or GPT-5.4 mini grades each run, through the Batch API |
| `probe.py` | GPT-5.4 mini plans and grades the probes |
| `rerank.py` | GPT-5.4 mini reranks each pool from descriptions |

`label_rerun.py` draws the pairs for the second labelling run and compares the labels. `execute.py` and `judge.py` make its calls. `fable_check.py` prepares blind files for the Claude Fable 5.2 reference grades and reads them back. It makes no API call itself. Discovery (`sandbox/discover.py`), retrieval (`retrieve.py`), dev tuning (`tune_dev.py`) and every analysis script make no model call.

Model snapshots: `gpt-5.2-2025-12-11` (executor and judge), `gpt-5.4-mini-2026-03-17` (probing, reranker, the just-try agent and its grader), `BAAI/bge-small-en-v1.5` (dense retrieval), `all-MiniLM-L6-v2` (tool index in the probing pipeline).

## Data files

| File | Contents |
|---|---|
| `corpus.jsonl` | The 1,170 servers: how to start or reach each one, its description and its callable tools |
| `queries_raw.jsonl` | Every generated task with its seed server |
| `queries_screened_all.jsonl` | The screen's verdict on every task |
| `queries.jsonl` | The 786 kept tasks with their dev or test split |
| `pools.jsonl` | The 20 candidates of each task, in hybrid order, with BM25 and dense scores |
| `runs.jsonl` | Every GPT-5.2 labelling run: tool calls, outputs, final answer, tokens and timings |
| `judgments.jsonl` | The GPT-5.2 judge's score and reason for each run |
| `runs_rerun.jsonl`, `judgments_rerun.jsonl`, `rerun_pairs_test.json`, `label_rerun_test.json` | The second run of 1,180 test pairs and its agreement with the first |
| `fable_test_sample.jsonl`, `fable_test_labels.jsonl`, `fable_test_report.json` | The 300 test runs graded by Claude Fable 5.2 and the agreement report |
| `fable_test_inputs.tar.gz`, `fable_test_raw.tar.gz` | The blind files the Fable graders read and their raw answers |
| `probes.jsonl` | One record per probed candidate: plan, probes, outputs, grades, prior and score |
| `probe_selection_dev.json`, `probe_selection_test.json` | Which tasks were probed |
| `reprobe_pairs_validation_fix.json` | The 46 test jobs probed again after the validation fix |
| `tune_dev.json`, `frozen_probe_settings.json` | The 42-setting dev grid and the settings frozen before test |
| `rerank_desc.jsonl`, `rerank_desc_callable.jsonl` | The LLM reranker's scores with registry and with callable tool lists |
| `cheap_pairs_test.json`, `runs_cheap.jsonl`, `judgments_cheap.jsonl` | The just-try baseline: pairs, runs and grades |
| `live_tools.jsonl` | Each server's live callable tool list, saved during the just-try runs |
| `rank_eval_*.json` | Ranking metrics and paired tests per split, with and without servers that hid tools, with per-task values |
| `analyses_test.json` | Ablations, seed split, Holm correction, task length and cost analyses |
| `ledger.jsonl` | Every paid model call with its tag, model, tokens and cost |

Backups, logs, Batch API files, the pickled task graphs and the tool index are left out. They are intermediate files the results do not read.

## Masked credentials

The run transcripts and the registry table hold what public servers returned or published. Some of it looked like credentials: private keys, GitHub tokens, API keys and bearer tokens, most of them examples or demo keys from the servers' own documentation. Before release `code/redact_release.py` replaced every such value with `[redacted]`, placeholders included. `redaction_report.json` lists how many values it masked in each file, never the values. No metric reads these strings. The masking also changed the wording of a few generated tasks that quote an example configuration.
