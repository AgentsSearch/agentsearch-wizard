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
    limit: int = 5  # results per search (vector and keyword); 5 in March


@dataclass(frozen=True)
class ProbeConfig:
    base_url: str
    timeout: int
    retries: int
    # Which candidates to probe. None: every candidate in the merged pool,
    # keyword-only results included. n: the top n vector results only. The
    # March runs probed the vector results only, which were the top 5.
    probe_top_n: int | None = None
    # Probe-service preset: "march" or "full_coverage". None: service default.
    preset: str | None = None

    def __post_init__(self) -> None:
        if self.probe_top_n is not None and self.probe_top_n < 1:
            raise ValueError(f"probe_top_n must be None or >= 1, got {self.probe_top_n}")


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
