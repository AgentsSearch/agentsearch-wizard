from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

from eval_framework.models import (
    ConditionMetrics,
    Dataset,
    PerQueryBreakdown,
    RankingResults,
    RelevanceGrade,
    StratifiedNDCG,
)

CONDITIONS = ["keyword", "semantic", "probe_augmented", "semantic_enriched", "semantic_enriched_fp"]


class RankingEvaluator:
    """Module B: Computes NDCG, Precision@k, and MRR for each ranking condition."""

    def __init__(
        self,
        dataset: Dataset,
        grades: list[RelevanceGrade],
        output_dir: Path,
    ) -> None:
        self._dataset = dataset
        self._output_dir = output_dir
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._grade_lookup: dict[tuple[str, str], int] = {
            (g.query_id, g.agent_id): g.grade for g in grades
        }

    def evaluate(self) -> RankingResults:
        """Compute all ranking metrics, print a table, save results."""
        per_query: list[PerQueryBreakdown] = []

        for query in self._dataset.queries:
            for condition in CONDITIONS:
                # Sort agents by their rank under this condition (ascending)
                sorted_agents = sorted(
                    query.agents,
                    key=lambda a: getattr(a.rankings, condition),
                )
                relevances = [
                    self._grade_lookup.get((query.query_id, a.agent_id), 0)
                    for a in sorted_agents
                ]
                per_query.append(
                    PerQueryBreakdown(
                        query_id=query.query_id,
                        condition=condition,
                        ndcg_at_5=self._ndcg(relevances, 5),
                        ndcg_at_10=self._ndcg(relevances, 10),
                        precision_at_5=self._precision_at_k(relevances, 5),
                        mrr=self._mrr(relevances),
                    )
                )

        # Aggregate per-condition (macro average across queries)
        per_condition: list[ConditionMetrics] = []
        for condition in CONDITIONS:
            rows = [r for r in per_query if r.condition == condition]
            n = len(rows)
            if n == 0:
                continue
            per_condition.append(
                ConditionMetrics(
                    condition=condition,
                    ndcg_at_5=sum(r.ndcg_at_5 for r in rows) / n,
                    ndcg_at_10=sum(r.ndcg_at_10 for r in rows) / n,
                    precision_at_5=sum(r.precision_at_5 for r in rows) / n,
                    mrr=sum(r.mrr for r in rows) / n,
                )
            )

        # Stratified NDCG@5 by testability tier
        stratified: list[StratifiedNDCG] = []
        for query in self._dataset.queries:
            for condition in CONDITIONS:
                tier_agents: dict[str, list] = {}
                for a in query.agents:
                    tier_agents.setdefault(a.testability_tier.value, []).append(a)

                for tier, agents in tier_agents.items():
                    sorted_agents = sorted(
                        agents,
                        key=lambda a: getattr(a.rankings, condition),
                    )
                    relevances = [
                        self._grade_lookup.get((query.query_id, a.agent_id), 0)
                        for a in sorted_agents
                    ]
                    stratified.append(
                        StratifiedNDCG(
                            tier=tier,
                            condition=condition,
                            ndcg_at_5=self._ndcg(relevances, 5),
                            count=len(sorted_agents),
                        )
                    )

        # Aggregate stratified across queries
        strat_agg: list[StratifiedNDCG] = []
        seen: set[tuple[str, str]] = set()
        for s in stratified:
            key = (s.tier, s.condition)
            if key not in seen:
                seen.add(key)
                matching = [x for x in stratified if (x.tier, x.condition) == key]
                avg_ndcg = sum(x.ndcg_at_5 for x in matching) / len(matching)
                total_count = sum(x.count for x in matching)
                strat_agg.append(
                    StratifiedNDCG(
                        tier=s.tier,
                        condition=s.condition,
                        ndcg_at_5=avg_ndcg,
                        count=total_count,
                    )
                )

        results = RankingResults(
            per_condition=per_condition,
            per_query=per_query,
            stratified=strat_agg,
        )

        self._print_table(results)
        self._save(results)
        return results

    # ── Metric functions ─────────────────────────────────────────────

    @staticmethod
    def _dcg(relevances: list[int], k: int) -> float:
        """Discounted cumulative gain: Σ (2^rel - 1) / log2(i + 2)."""
        score = 0.0
        for i, rel in enumerate(relevances[:k]):
            score += (2**rel - 1) / math.log2(i + 2)
        return score

    @staticmethod
    def _ndcg(relevances: list[int], k: int) -> float:
        """Normalized DCG@k. Returns 0.0 if ideal DCG is 0."""
        dcg = RankingEvaluator._dcg(relevances, k)
        ideal = sorted(relevances, reverse=True)
        ideal_dcg = RankingEvaluator._dcg(ideal, k)
        if ideal_dcg == 0.0:
            return 0.0
        return dcg / ideal_dcg

    @staticmethod
    def _precision_at_k(relevances: list[int], k: int) -> float:
        """Fraction of top-k items with grade >= 1."""
        top_k = relevances[:k]
        if not top_k:
            return 0.0
        return sum(1 for r in top_k if r >= 1) / len(top_k)

    @staticmethod
    def _mrr(relevances: list[int]) -> float:
        """Reciprocal rank of the first relevant item (grade >= 1)."""
        for i, rel in enumerate(relevances):
            if rel >= 1:
                return 1.0 / (i + 1)
        return 0.0

    # ── Output ───────────────────────────────────────────────────────

    def _print_table(self, results: RankingResults) -> None:
        header = f"{'Condition':<20} {'NDCG@5':>8} {'NDCG@10':>8} {'P@5':>8} {'MRR':>8}"
        print("\n" + "=" * len(header))
        print("RANKING EVALUATION RESULTS")
        print("=" * len(header))
        print(header)
        print("-" * len(header))
        for cm in results.per_condition:
            print(
                f"{cm.condition:<20} {cm.ndcg_at_5:>8.4f} {cm.ndcg_at_10:>8.4f} "
                f"{cm.precision_at_5:>8.4f} {cm.mrr:>8.4f}"
            )
        print("-" * len(header))

        if results.stratified:
            print("\nStratified NDCG@5 by Testability Tier:")
            print(f"  {'Tier':<20} {'Condition':<20} {'NDCG@5':>8} {'Count':>6}")
            for s in results.stratified:
                print(f"  {s.tier:<20} {s.condition:<20} {s.ndcg_at_5:>8.4f} {s.count:>6}")
        print()

    def _save(self, results: RankingResults) -> None:
        out_path = self._output_dir / "ranking_results.json"
        with open(out_path, "w") as f:
            json.dump(asdict(results), f, indent=2)
        print(f"Ranking results saved to {out_path}")
