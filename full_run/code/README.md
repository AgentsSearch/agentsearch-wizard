# Execution-label pilot

A small run of the full experiment. It measures four things before the big run:
- the real cost per run;
- how many pool candidates actually run;
- whether a cheaper executor gives the same labels;
- whether a cheaper judge agrees with GPT-5.2 and with humans.

Allen approved a budget of $40 to $90 on 29 November 2026. `common.Ledger` stops all paid calls at $90.

## Steps

| Step | Script | Paid |
|---|---|---|
| Corpus: servers the sandbox sweep reached that have at least one callable tool, at most 2 per registry namespace | `corpus.py` | no |
| 30 queries generated from server documentation by GPT-5.2, as AgentSearchBench did | `querygen.py` | yes, $0.07 |
| Pools of 20 candidates per query: 0.5 BM25 + 0.5 BGE-small cosine, each min-max scaled | `retrieve.py` | no |
| Every candidate run by two executors (GPT-5.2 and GPT-5.4 mini) | `execute.py` | yes |
| Every run scored 1 to 5 by three judges (GPT-5.2, GPT-5.4 mini, GPT-5.4 nano) through the Batch API | `judge.py` | yes |
| 150 runs, stratified by the GPT-5.2 judge's score, graded by Claude Fable 5.2 in place of people (Allen's decision, 29 November). Human labels via `data/label_page.html` stay optional | `labels.py` | no |
| Analysis | `analyse.py` | no |

Run from `pilot/` with `.venv/bin/python -I <script>`. The frozen corpus is `data/corpus_frozen_*.jsonl`.

## Settings

- **Models:** pinned snapshots `gpt-5.2-2025-12-11`, `gpt-5.4-mini-2026-03-17` and `gpt-5.4-nano-2026-03-17`.
- **Executor:**
  - reasoning off for both models. GPT-5.4 mini rejects function tools with reasoning on Chat Completions;
  - at most 10 tool calls and 12 model turns per run;
  - a 60 s limit per tool call and 7 minutes per run;
  - tool outputs cut to 6,000 characters.
- **Containers:** each self-hosted server starts in a fresh container for every run, with these limits:
  - 640 MB of memory, 1 CPU and 256 processes;
  - no capabilities, no new privileges and no host files;
  - no secrets.

  A package cache volume for each server is deleted after its runs.
- **Tool safety (`safety.py`):**
  - on remote servers we don't host, tools are read-only. Any tool whose name or annotations suggest a write is hidden;
  - on self-hosted servers, only tools that send things to the outside world are hidden.
- **Judge (`judge.py`, rubric v1):**
  - it sees the request, every tool call with its output and the final answer;
  - it never sees the server's name or description, or any probe;
  - an answer that doesn't rest on useful tool output scores at most 2;
  - a score of 4 or more counts as relevant. AgentSearchBench's own judge prompt is withheld, so the rubric is ours;
  - reasoning is set to low.
- **Unrunnable candidates:** a candidate that fails to connect, or has no callable tools, counts as not relevant.

## Reference grader

Allen decided on 29 November 2026 that Claude Fable 5.2 grades the 150 sampled runs in place of human labellers.
- Five Claude Code subagents, model Fable 5.2, high effort, 30 runs each.
- Each saw only a blind file with the request, the tool calls with outputs and the final answer. That is the same evidence and truncation as the GPT judges, with the same rubric text word for word.
- They were told to read only that file, use no web and write nothing. Scores are in `data/fable_labels.csv`.
- Limits the paper must state:
  - this is a cross-family LLM check, not human validation;
  - a Claude Code subagent cannot be pinned to a snapshot the way an API call can;
  - each subagent graded 30 runs in one context, while each GPT judgment was a separate call.

## Known limits of the pilot

- 30 queries are enough to measure cost and agreement. They are too few for retrieval claims. The bar for the full run is 300 test plus 100 dev queries (DECISIONS item 0).
- Some generated queries need private files, hardware or an account. Every candidate fails those. The full run needs a feasibility filter before execution.
- The corpus is the part of the discovery sweep that had finished when the pilot started.
