# AgentSearch Eval

## arXiv paper

The experiments behind the paper "Towards an Agent Search Engine: Ranking Agents by Running Them" live in [`full_run/`](full_run/README.md), with the code, the data and instructions for recomputing every number without model calls. The rest of this repository is the evaluation framework from the March 2026 report.

Evaluation framework for measuring how well an AI agent search engine ranks agents for user queries. Uses an LLM-as-judge approach (Claude via Anthropic API) to produce relevance grades, then computes ranking quality metrics and calibration statistics.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env  # add your ANTHROPIC_API_KEY and API_TOKEN
```

Requires Python 3.11+.

## Usage

### Evaluate a pre-ranked dataset

```bash
python run_evaluation.py sample_data.json --output-dir eval_output
# or after install:
agentsearch-eval sample_data.json --output-dir eval_output
```

Runs three sequential modules on an existing dataset:
1. **Module A** — LLM judge grades each (query, agent) pair
2. **Module B** — Computes ranking metrics across all conditions
3. **Module C** — Measures calibration of predicted probabilities

### Full pipeline (search + probe + rank + evaluate)

```bash
python run_pipeline.py evaluation_tasks.json --config config/default.yaml --output-dir eval_output --save-dataset
# or:
agentsearch-pipeline evaluation_tasks.json
```

`config/default.yaml` probes every candidate with the probe service's `full_coverage` preset. To reproduce the March 2026 runs, pass `--config config/march.yaml`: it probes only the top 5 vector results with the `march` preset.

Orchestrates: vector/keyword search -> probe -> rank -> assemble dataset -> evaluate.

## Architecture

### Module A: Ground Truth Grading (`ground_truth.py`)

Sends each (query, agent_output) pair to Claude as an LLM judge. The judge evaluates **capability match** — whether the agent has the right tools and demonstrated ability for the query, informed by probe test results when available.

- Grades: 0 (not relevant), 1 (partially relevant), 2 (highly relevant)
- Returns justification and confidence score
- Cached to `_grade_cache.json` to avoid redundant API calls
- Parallel grading with configurable thread pool

### Module B: Ranking Metrics (`ranking_metrics.py`)

Computes NDCG@5, NDCG@10, Precision@5, and MRR across five ranking conditions:

| Condition | Description |
|---|---|
| `keyword` | BM25/keyword search rank |
| `semantic` | Vector similarity rank |
| `probe_augmented` | LCB formula: `theta - k*(1+prior)*sigma`, capped for UNTESTABLE |
| `semantic_enriched` | Blended: `(1-alpha)*semantic_score + alpha*theta`, alpha varies by tier (FP=0.3, PP=0.15, UT=0) |
| `semantic_enriched_fp` | Same blend but only FULLY_PROBED gets alpha (PP and UT = pure semantic) |

Also produces stratified NDCG@5 broken down by testability tier.

### Module C: Calibration (`calibration.py`)

Measures how well an agent's `theta` (predicted relevance probability) matches observed relevance (grade >= 1). Computes Expected Calibration Error (ECE) overall and per testability tier. Outputs a reliability diagram PNG.

## Pipeline Components

### Search (`search_client.py`)

HTTP client for the search service (default `localhost:8000`). Calls `/search` (vector) and `/search/keyword` endpoints. Returns `SearchResult` objects with agent metadata, similarity scores, and quality signals (documentation_quality, arena_elo, community_rating).

### Probe (`probe_client.py`)

HTTP client for the probe service (default `localhost:8002`). Tests whether agents' tools actually work for a given query. Returns:
- **ProbeResult**: theta, sigma, confidence, testability_tier, probe_summary
- **TaskDAG**: intent, domain, subtask decomposition, critical path, estimated difficulty
- **AgentDetail**: probe execution funnel (generated/validated/executed), error codes

### Ranking (`ranking.py`)

Pure computation module with three ranking strategies:
- `compute_rank_scores()` — probe-augmented (LCB)
- `compute_enriched_scores()` — semantic + probe blend (all probed tiers)
- `compute_enriched_fp_only_scores()` — semantic + probe blend (FULLY_PROBED only)

## Data Model

All data structures are frozen dataclasses (`models.py`).

```
Dataset → QueryRecord → AgentRecord
                          ├── rankings (keyword, semantic, probe_augmented, semantic_enriched, semantic_enriched_fp)
                          ├── search signals (semantic_score, documentation_quality, arena_elo, community_rating)
                          ├── probe signals (theta, sigma, confidence, probe_summary, probes_*, error_code)
                          └── testability_tier (FULLY_PROBED | PARTIALLY_PROBED | UNTESTABLE)

QueryRecord also stores task decomposition metadata (intent, domain, difficulty, node_count, critical_path)
```

## Data Format

Input JSON shape: `{"queries": [{"query_id", "query_text", "agents": [...]}]}`. See `sample_data.json` for the full schema.

`evaluation_tasks.json` contains 35 human-written evaluation scenarios used as pipeline input.

## Configuration

`config/default.yaml`:

```yaml
search:
  base_url: "http://localhost:8000"
  timeout: 30
  retries: 3
  limit: 5                  # results per search

probe:
  base_url: "http://localhost:8002"
  timeout: 120
  retries: 2
  probe_top_n: null         # null: every candidate; n: top n vector results (March: 5)
  preset: full_coverage     # probe-service preset; March: "march"

ranking:
  k: 1.0                    # LCB confidence multiplier
  untestable_ceiling: 0.3   # Max probe-augmented score for UNTESTABLE
  enrichment_alpha: 0.3     # Semantic-enriched blending weight

defaults:
  theta: 0.1
  sigma: 0.5
  testability_tier: "UNTESTABLE"
  prior_influence: 1.0

missing_rank: 6
```

## Output Files

All outputs go to `--output-dir` (default: `eval_output/`):

| File | Description |
|---|---|
| `ranking_results.json` | Per-condition metrics, per-query breakdown, stratified NDCG@5 |
| `calibration_results.json` | ECE, bucket details, ECE per tier |
| `_grade_cache.json` | Cached LLM judge grades (delete to re-grade) |
| `reliability_diagram.png` | Calibration curve visualization |
| `dataset.json` | Assembled dataset (when `--save-dataset` used with pipeline) |

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | Yes | Anthropic API key for LLM judge |
| `API_TOKEN` | No | Bearer token for search service |
