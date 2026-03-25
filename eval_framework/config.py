"""Load pipeline configuration from YAML into frozen dataclasses."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class SearchConfig:
    base_url: str
    timeout: int
    retries: int


@dataclass(frozen=True)
class ProbeConfig:
    base_url: str
    timeout: int
    retries: int


@dataclass(frozen=True)
class RankingConfig:
    k: float
    untestable_ceiling: float
    enrichment_alpha: float


@dataclass(frozen=True)
class DefaultsConfig:
    theta: float
    sigma: float
    testability_tier: str
    prior_influence: float


@dataclass(frozen=True)
class PipelineConfig:
    search: SearchConfig
    probe: ProbeConfig
    ranking: RankingConfig
    defaults: DefaultsConfig
    missing_rank: int


def load_config(path: Path | str) -> PipelineConfig:
    """Load pipeline configuration from a YAML file."""
    with open(path) as f:
        raw = yaml.safe_load(f)

    return PipelineConfig(
        search=SearchConfig(**raw["search"]),
        probe=ProbeConfig(**raw["probe"]),
        ranking=RankingConfig(**raw["ranking"]),
        defaults=DefaultsConfig(**raw["defaults"]),
        missing_rank=raw["missing_rank"],
    )
