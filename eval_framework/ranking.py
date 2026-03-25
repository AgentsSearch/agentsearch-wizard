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


@dataclass
class EnrichedCandidate:
    agent_id: str
    theta: float
    testability_tier: str
    semantic_score: float


def _rank_enriched(
    candidates: list[EnrichedCandidate],
    tier_alphas: dict[str, float],
) -> dict[str, int]:
    """Rank candidates by blended score with per-tier alpha values.

    enriched_score = (1 - alpha) * semantic_score + alpha * theta

    Returns a dict mapping agent_id to 1-based rank.
    """
    scored: list[tuple[float, float, str]] = []
    for c in candidates:
        alpha = tier_alphas.get(c.testability_tier, 0.0)
        enriched = (1 - alpha) * c.semantic_score + alpha * c.theta
        scored.append((enriched, c.semantic_score, c.agent_id))

    scored.sort(key=lambda x: (-x[0], -x[1]))
    return {agent_id: rank for rank, (_, _, agent_id) in enumerate(scored, start=1)}


def compute_enriched_scores(
    candidates: list[EnrichedCandidate],
    config: RankingConfig,
) -> dict[str, int]:
    """Semantic-enriched: FP gets full alpha, PP gets half alpha, UT gets 0."""
    return _rank_enriched(candidates, {
        "FULLY_PROBED": config.enrichment_alpha,
        "PARTIALLY_PROBED": config.enrichment_alpha * 0.5,
        "UNTESTABLE": 0.0,
    })


def compute_enriched_fp_only_scores(
    candidates: list[EnrichedCandidate],
    config: RankingConfig,
) -> dict[str, int]:
    """Semantic-enriched (FP only): only FULLY_PROBED gets alpha, all others pure semantic."""
    return _rank_enriched(candidates, {
        "FULLY_PROBED": config.enrichment_alpha,
        "PARTIALLY_PROBED": 0.0,
        "UNTESTABLE": 0.0,
    })
