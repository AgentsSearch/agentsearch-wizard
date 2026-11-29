# Report statistics (35 queries, 10000 bootstrap resamples, seed 0)

## Conditions (mean, 95% bootstrap CI over queries)

| Condition | NDCG@5 | NDCG@10 | P@5 | MRR |
|---|---|---|---|---|
| keyword | 0.6885 [0.587, 0.787] | 0.8027 [0.739, 0.867] | 0.4171 [0.354, 0.486] | 0.8495 [0.751, 0.938] |
| semantic | 0.7495 [0.688, 0.808] | 0.8678 [0.827, 0.905] | 0.3943 [0.331, 0.463] | 0.9429 [0.886, 0.986] |
| probe_augmented | 0.7147 [0.644, 0.783] | 0.8332 [0.781, 0.882] | 0.3943 [0.331, 0.463] | 0.8738 [0.793, 0.943] |
| semantic_enriched | 0.7513 [0.687, 0.811] | 0.8698 [0.826, 0.909] | 0.3943 [0.331, 0.463] | 0.9381 [0.876, 0.986] |
| semantic_enriched_fp | 0.7476 [0.685, 0.807] | 0.8661 [0.823, 0.906] | 0.3943 [0.331, 0.463] | 0.9286 [0.871, 0.986] |

## Paired differences (A minus B)

| A - B | metric | mean diff | 95% CI | wins/losses/ties | p (sign-flip) | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| semantic-keyword | ndcg_at_5 | +0.0610 | [-0.0617, +0.1883] | 15/17/3 | 0.360 | 0.513 |
| semantic-keyword | ndcg_at_10 | +0.0651 | [-0.0146, +0.1468] | 15/17/3 | 0.128 | 0.286 |
| semantic-keyword | precision_at_5 | -0.0229 | [-0.0914, +0.0514] | 10/15/10 | 0.650 | 0.270 |
| semantic-keyword | mrr | +0.0933 | [-0.0210, +0.2115] | 8/4/23 | 0.148 | 0.068 |
| semantic_enriched-semantic | ndcg_at_5 | +0.0019 | [-0.0146, +0.0244] | 2/4/29 | 0.938 | 0.688 |
| semantic_enriched-semantic | ndcg_at_10 | +0.0020 | [-0.0142, +0.0237] | 2/4/29 | 0.938 | 0.688 |
| semantic_enriched-semantic | precision_at_5 | +0.0000 | [+0.0000, +0.0000] | 0/0/35 | 1.000 | 1.000 |
| semantic_enriched-semantic | mrr | -0.0048 | [-0.0476, +0.0381] | 1/2/32 | 1.000 | 1.000 |
| semantic_enriched_fp-semantic | ndcg_at_5 | -0.0018 | [-0.0079, +0.0023] | 1/1/33 | 1.000 | 1.000 |
| semantic_enriched_fp-semantic | ndcg_at_10 | -0.0017 | [-0.0074, +0.0023] | 1/1/33 | 1.000 | 1.000 |
| semantic_enriched_fp-semantic | precision_at_5 | +0.0000 | [+0.0000, +0.0000] | 0/0/35 | 1.000 | 1.000 |
| semantic_enriched_fp-semantic | mrr | -0.0143 | [-0.0429, +0.0000] | 0/1/34 | 1.000 | 1.000 |
| probe_augmented-semantic | ndcg_at_5 | -0.0348 | [-0.0846, +0.0152] | 6/17/12 | 0.188 | 0.068 |
| probe_augmented-semantic | ndcg_at_10 | -0.0346 | [-0.0846, +0.0155] | 6/17/12 | 0.190 | 0.066 |
| probe_augmented-semantic | precision_at_5 | +0.0000 | [+0.0000, +0.0000] | 0/0/35 | 1.000 | 1.000 |
| probe_augmented-semantic | mrr | -0.0690 | [-0.1571, +0.0095] | 2/7/26 | 0.152 | 0.152 |
| semantic_enriched-semantic_enriched_fp | ndcg_at_5 | +0.0037 | [-0.0117, +0.0253] | 1/3/31 | 1.000 | 0.875 |
| semantic_enriched-semantic_enriched_fp | ndcg_at_10 | +0.0037 | [-0.0117, +0.0253] | 1/3/31 | 1.000 | 0.875 |
| semantic_enriched-semantic_enriched_fp | precision_at_5 | +0.0000 | [+0.0000, +0.0000] | 0/0/35 | 1.000 | 1.000 |
| semantic_enriched-semantic_enriched_fp | mrr | +0.0095 | [-0.0143, +0.0429] | 1/1/33 | 1.000 | 1.000 |

## Coverage

```
{
  "n_queries": 35,
  "n_pairs": 309,
  "n_unique_agents": 101,
  "pairs_by_tier": {
    "UNTESTABLE": 242,
    "FULLY_PROBED": 30,
    "PARTIALLY_PROBED": 37
  },
  "pairs_by_source_and_tier": {
    "keyword_only/UNTESTABLE": 134,
    "semantic_top5/FULLY_PROBED": 30,
    "semantic_top5/PARTIALLY_PROBED": 37,
    "semantic_top5/UNTESTABLE": 108
  },
  "sent_to_probing": 175,
  "sent_to_probing_by_outcome": {
    "executed_all_discarded_low_confidence": 27,
    "FULLY_PROBED": 30,
    "no_probe_generated": 78,
    "PARTIALLY_PROBED": 37,
    "error:PROBE_VALIDATION_FAILED": 3
  },
  "queries_with_any_fully_probed": 22,
  "queries_with_any_probed": 28,
  "queries_with_2plus_fully_probed": 8,
  "candidates_per_query": {
    "9": 22,
    "6": 1,
    "8": 6,
    "10": 5,
    "7": 1
  }
}
```
