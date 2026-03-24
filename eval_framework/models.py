from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class AgentRecord:
    agent_id: str
    agent_output: str
    theta: float
    sigma: float
    testability_tier: TestabilityTier
    prior_influence: float
    rankings: Rankings


@dataclass(frozen=True)
class QueryRecord:
    query_id: str
    query_text: str
    agents: list[AgentRecord]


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
