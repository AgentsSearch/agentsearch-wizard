from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_framework.models import (
    CalibrationBucket,
    CalibrationResults,
    Dataset,
    RelevanceGrade,
)

# 5 equal-width bins; last bin is closed on both ends to include theta=1.0
BIN_EDGES = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]


class CalibrationEvaluator:
    """Module C: Computes ECE and produces reliability diagrams."""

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

    def evaluate(self) -> CalibrationResults:
        """Compute ECE overall and per tier, plot reliability diagram, save results."""
        # Collect (theta, binary_outcome, tier) triples
        records: list[tuple[float, int, str]] = []
        for query in self._dataset.queries:
            for agent in query.agents:
                grade = self._grade_lookup.get(
                    (query.query_id, agent.agent_id), 0
                )
                outcome = 1 if grade >= 1 else 0
                records.append((agent.theta, outcome, agent.testability_tier.value))

        # Overall buckets + ECE
        buckets = self._compute_buckets(records)
        ece = self._compute_ece(buckets, len(records))

        # ECE stratified by tier
        tier_records: dict[str, list[tuple[float, int, str]]] = {}
        for r in records:
            tier_records.setdefault(r[2], []).append(r)

        ece_by_tier: dict[str, float] = {}
        for tier, recs in sorted(tier_records.items()):
            tier_buckets = self._compute_buckets(recs)
            ece_by_tier[tier] = self._compute_ece(tier_buckets, len(recs))

        results = CalibrationResults(
            ece=ece,
            buckets=buckets,
            ece_by_tier=ece_by_tier,
        )

        self._plot_reliability(buckets)
        self._save(results)

        print(f"\n  Overall ECE: {ece:.4f}")
        for tier, val in ece_by_tier.items():
            print(f"  ECE ({tier}): {val:.4f}")

        return results

    @staticmethod
    def _compute_buckets(
        records: list[tuple[float, int, str]],
    ) -> list[CalibrationBucket]:
        buckets: list[CalibrationBucket] = []
        for i, (lower, upper) in enumerate(BIN_EDGES):
            in_bucket = []
            for theta, outcome, _tier in records:
                if i == len(BIN_EDGES) - 1:
                    # Last bin: closed on both ends [0.8, 1.0]
                    if lower <= theta <= upper:
                        in_bucket.append((theta, outcome))
                else:
                    # Half-open [lower, upper)
                    if lower <= theta < upper:
                        in_bucket.append((theta, outcome))

            count = len(in_bucket)
            if count == 0:
                buckets.append(
                    CalibrationBucket(
                        bucket_index=i,
                        lower=lower,
                        upper=upper,
                        mean_predicted=0.0,
                        observed_rate=0.0,
                        count=0,
                    )
                )
            else:
                mean_pred = sum(t for t, _ in in_bucket) / count
                obs_rate = sum(o for _, o in in_bucket) / count
                buckets.append(
                    CalibrationBucket(
                        bucket_index=i,
                        lower=lower,
                        upper=upper,
                        mean_predicted=mean_pred,
                        observed_rate=obs_rate,
                        count=count,
                    )
                )
        return buckets

    @staticmethod
    def _compute_ece(buckets: list[CalibrationBucket], total: int) -> float:
        if total == 0:
            return 0.0
        ece = 0.0
        for b in buckets:
            if b.count > 0:
                ece += (b.count / total) * abs(b.mean_predicted - b.observed_rate)
        return ece

    def _plot_reliability(self, buckets: list[CalibrationBucket]) -> None:
        non_empty = [b for b in buckets if b.count > 0]
        if not non_empty:
            return

        midpoints = [b.mean_predicted for b in non_empty]
        observed = [b.observed_rate for b in non_empty]
        counts = [b.count for b in non_empty]

        # Binomial error bars: sqrt(p*(1-p)/n)
        errors = [
            math.sqrt(b.observed_rate * (1 - b.observed_rate) / b.count)
            for b in non_empty
        ]

        fig, ax = plt.subplots(figsize=(7, 6))

        # Diagonal reference line
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")

        # Bar chart
        bar_width = 0.15
        ax.bar(
            midpoints,
            observed,
            width=bar_width,
            alpha=0.4,
            color="steelblue",
            label="Observed frequency",
        )

        # Scatter with error bars
        ax.errorbar(
            midpoints,
            observed,
            yerr=errors,
            fmt="o",
            color="steelblue",
            capsize=4,
            label="Observed ± binomial SE",
        )

        # Annotate counts
        for x, y, c in zip(midpoints, observed, counts):
            ax.annotate(f"n={c}", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8)

        ax.set_xlabel("Mean predicted probability (θ)")
        ax.set_ylabel("Observed success rate (grade ≥ 1)")
        ax.set_title("Reliability Diagram")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)

        fig.tight_layout()
        out_path = self._output_dir / "reliability_diagram.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"  Reliability diagram saved to {out_path}")

    def _save(self, results: CalibrationResults) -> None:
        out_path = self._output_dir / "calibration_results.json"
        with open(out_path, "w") as f:
            json.dump(asdict(results), f, indent=2)
        print(f"  Calibration results saved to {out_path}")
