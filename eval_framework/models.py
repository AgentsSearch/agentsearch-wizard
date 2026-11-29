from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class TestabilityTier(StrEnum):
    FULLY_PROBED = "FULLY_PROBED"
    PARTIALLY_PROBED = "PARTIALLY_PROBED"
    UNTESTABLE = "UNTESTABLE"


@dataclass(frozen=True)
class Rankings:
    keyword: int
    semantic: int
    probe_augmented: int
    semantic_enriched: int
    semantic_enriched_fp: int = 0


@dataclass(frozen=True)
class AgentRecord:
    agent_id: str
    agent_output: str
    theta: float
    sigma: float
    testability_tier: TestabilityTier
    prior_influence: float
    rankings: Rankings
    # Search signals
    semantic_score: float = 0.0
    documentation_quality: float | None = None
    arena_elo: float | None = None
    community_rating: float | None = None
    is_available: bool = True
    # Probe signals
    confidence: float = 0.0
    probe_summary: str = ""
    probes_generated: int = 0
    probes_validated: int = 0
    probes_executed: int = 0
    error_code: str | None = None
    # Prior before any probe and the probes kept for scoring, so calibration can
    # compare prior and posterior on the same pairs and theta can be recomputed.
    # None for datasets made before the probe service returned them.
    prior_theta: float | None = None
    prior_sigma: float | None = None
    scored_probes: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class QueryRecord:
    query_id: str
    query_text: str
    agents: list[AgentRecord]
    # Task decomposition metadata (from probe TaskDAG)
    task_intent: str = ""
    task_domain: str = ""
    task_difficulty: float = 0.0
    task_node_count: int = 0
    task_critical_path: list[str] | None = None


@dataclass(frozen=True)
class Dataset:
    queries: list[QueryRecord]


@dataclass(frozen=True)
class RelevanceGrade:
    query_id: str
    agent_id: str
    grade: int  # 0, 1, or 2
    justification: str
    judge_confidence: float


@dataclass(frozen=True)
class ConditionMetrics:
    condition: str
    ndcg_at_5: float
    ndcg_at_10: float
    precision_at_5: float
    mrr: float


@dataclass(frozen=True)
class PerQueryBreakdown:
    query_id: str
    condition: str
    ndcg_at_5: float
    ndcg_at_10: float
    precision_at_5: float
    mrr: float


@dataclass(frozen=True)
class StratifiedNDCG:
    tier: str
    condition: str
    ndcg_at_5: float
    count: int


@dataclass(frozen=True)
class RankingResults:
    per_condition: list[ConditionMetrics]
    per_query: list[PerQueryBreakdown]
    stratified: list[StratifiedNDCG]


@dataclass(frozen=True)
class CalibrationBucket:
    bucket_index: int
    lower: float
    upper: float
    mean_predicted: float
    observed_rate: float
    count: int


@dataclass(frozen=True)
class CalibrationResults:
    ece: float
    buckets: list[CalibrationBucket]
    ece_by_tier: dict[str, float]
    # Prior vs posterior on the same pairs, per probed tier. Empty when the
    # dataset has no prior_theta (datasets made before March 2026 fixes).
    paired_prior_vs_posterior: dict[str, dict] = field(default_factory=dict)
