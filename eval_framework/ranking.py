"""Pure computation module for probe-augmented ranking (LCB ranking)."""
from __future__ import annotations

from dataclasses import dataclass

from eval_framework.config import RankingConfig


@dataclass
class RankCandidate:
    agent_id: str
    theta: float
    sigma: float
    prior_influence: float
    testability_tier: str


def compute_rank_scores(
    candidates: list[RankCandidate],
    config: RankingConfig,
) -> dict[str, int]:
    """Compute probe-augmented ranks for a list of candidates.

    Returns a dict mapping agent_id to 1-based rank.
    """
    scored: list[tuple[float, float, str]] = []
    for c in candidates:
        score = c.theta - config.k * (1 + c.prior_influence) * c.sigma
        if c.testability_tier == "UNTESTABLE":
            score = min(score, config.untestable_ceiling)
        scored.append((score, c.theta, c.agent_id))

    # Sort descending by rank_score, then by theta descending for ties
    scored.sort(key=lambda x: (-x[0], -x[1]))

    return {agent_id: rank for rank, (_, _, agent_id) in enumerate(scored, start=1)}
