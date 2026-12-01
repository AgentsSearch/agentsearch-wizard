# Pilot results, 29 November 2026

Every number below comes from `analyse.py`, which writes `data/pilot_report.json`. Labels: a run is relevant when the GPT-5.2 judge scores it 4 or 5 on the GPT-5.2 executor's run. A candidate that failed to connect or had no callable tools counts as not relevant.

## Size and cost

- 30 queries, pools of 20, 2 executors: 1,200 runs. 1,172 were judgeable by each judge.
- Total spend $12.98 against a $90 cap.

| Item | Cost | Per run |
|---|---|---|
| Executor GPT-5.2 | $7.76 | $0.0134 |
| Executor GPT-5.4 mini | $2.24 | $0.0039 |
| Judge GPT-5.2 (Batch API) | $1.94 | $0.0017 |
| Judge GPT-5.4 mini (Batch API) | $0.78 | $0.0007 |
| Judge GPT-5.4 nano (Batch API) | $0.20 | $0.0002 |

## Coverage at run time

- 592 of 600 reference runs connected (98.7%). 586 had callable tools (97.7%).
- The executor called at least one tool in 271 of 600 runs (45%). Most pool candidates are off-topic, so the model often declines to try.
- The corpus is servers that passed the discovery sweep, so these rates are higher than the sweep's 77% (stdio) and 58% (remote).

## Description-performance gap

- The seed server (whose documentation produced the query) was in the pool for 29 of 30 queries. Description retrieval ranked it first in 23 of them.
- The seed completed its own query in only 9 of 29 cases (31%).
- Precision of the description ranking: 0.367 at 1, 0.087 at 5 and 0.028 at 20.
- 17 of 30 queries had no relevant candidate at all. In 8 of the 13 others, the seed was the only relevant one.
- The top-ranked candidate was relevant in 11 of the 13 queries that had any relevant candidate. So in this pilot, re-ranking could have helped in at most 2 queries.

What this means: descriptions overstate what servers can do, which agrees with AgentSearchBench. In most queries where the best-matching server fails, though, nothing else in the pool works either. Whether probing helps depends on how often a working alternative sits lower in the pool. The full run must measure that.

## Executors

- Both executors give a relevant rate of 2.8% over the 600 pool slots.
- They agree on 98.3% of labels. Cohen's kappa 0.70 (95% bootstrap CI 0.49 to 0.85).

## Judges

Against Claude Fable 5.2 on the 150-run sample (Fable relevant rate 10%; see `README.md`, "Reference grader"):

| Judge | Kappa (relevant or not) | 95% CI | Agreement | Weighted kappa, 5-point |
|---|---|---|---|---|
| GPT-5.2 | 0.79 | 0.61 to 0.93 | 96.0% | 0.85 |
| GPT-5.4 mini | 0.66 | 0.46 to 0.83 | 92.7% | 0.79 |
| GPT-5.4 nano | 0.50 | 0.25 to 0.72 | 91.3% | 0.72 |

- GPT-5.2: 13 of Fable's 15 relevant runs found, 4 false positives.
- GPT-5.4 mini: 13 found, 9 false positives.
- GPT-5.4 nano: 8 found, 6 false positives.
- Mini against GPT-5.2 on all 586 reference runs: kappa 0.65 (0.47 to 0.79).
- Nano against GPT-5.2 on 585 reference runs: kappa 0.51 (0.29 to 0.68). One nano batch request failed, which is why it has one run fewer.
- Under the rule fixed in advance (cheapest judge within 0.05 kappa of the best), GPT-5.2 stays as judge. Nano is 0.29 below it and misses 7 of Fable's 15 relevant runs, so it is ruled out too.

Caveat: the sample was stratified by the GPT-5.2 judge's own score, so all its positives (and all its 3s) were included while runs it scored 1 or 2 were sampled at 16% and 30%. That may flatter GPT-5.2 in this table. The full run should stratify on something judge-independent.

## Fable grading checks

- 13 items had a line over 2,000 characters, which the file reader cuts. Those 13 were re-graded from a wrapped copy and the re-grade is used. The re-grade matched the first pass on 11 of 13. Neither change crossed the relevant line.
- Inputs: `data/fable_inputs/`. Both passes: `data/fable_labels_raw.jsonl`.

## Fixes made during the pilot (apply to the full run)

- Cache volumes leaked because `docker run --rm` releases them late. Removal now retries.
- One remote had every run fail with "tool schemas rejected repeatedly". All schemas are now loosened after two rejections.
- Disk checks are split by kind: remotes run down to 1.5 GB free, self-hosted servers need 6 GB.
- The last 79 runs used the fixed code. None of them touched the changed paths except volume removal.
