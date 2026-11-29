"""HTTP client for the probe service (port 8002)."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import httpx

from eval_framework.config import ProbeConfig
from eval_framework.search_client import SearchResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProbeResult:
    agent_id: str
    theta: float
    sigma: float
    confidence: float
    testability_tier: str
    probe_summary: str
    prior_influence: float
    prior_theta: float | None = None
    prior_sigma: float | None = None
    scored_probes: tuple[dict, ...] = ()


@dataclass(frozen=True)
class AgentDetail:
    agent_id: str
    probes_generated: int
    probes_validated: int
    probes_executed: int
    error_code: str | None
    error_detail: str | None


@dataclass(frozen=True)
class TaskDAG:
    query: str
    intent: str
    domain: str
    nodes: list[dict]  # [{id, description, capability, difficulty, is_discriminative}]
    critical_path: list[str]
    estimated_difficulty: float


@dataclass(frozen=True)
class ProbeResponse:
    rankings: list[ProbeResult]
    task_dag: TaskDAG | None
    agent_details: dict[str, AgentDetail]  # keyed by agent_id


class ProbeClient:
    """Client for the probe endpoint."""

    def __init__(self, config: ProbeConfig) -> None:
        self._config = config
        self._client = httpx.Client(
            base_url=config.base_url,
            timeout=config.timeout,
        )

    def probe(self, query: str, candidates: list[SearchResult]) -> ProbeResponse | None:
        """POST /probe with the query and the candidates to probe."""
        payload = {
            "query": query,
            "candidates": [
                self._build_candidate(c) for c in candidates
            ],
        }
        if self._config.preset is not None:
            payload["preset"] = self._config.preset

        last_err: Exception | None = None
        for attempt in range(self._config.retries):
            try:
                resp = self._client.post("/probe", json=payload)
                if resp.status_code == 503 and "Preset" in resp.text:
                    # A missing preset will not appear on retry. Stop the run
                    # rather than fill the dataset with unprobed defaults.
                    raise RuntimeError(f"Probe service cannot run this preset: {resp.text}")
                resp.raise_for_status()
                return self._parse_response(resp.json())
            except (httpx.HTTPError, KeyError, TypeError) as exc:
                last_err = exc
                wait = 2 ** attempt
                logger.warning(
                    "Probe attempt %d failed: %s. Retrying in %ds...",
                    attempt + 1, exc, wait,
                )
                time.sleep(wait)

        logger.error("Probe failed after %d retries: %s", self._config.retries, last_err)
        return None

    @staticmethod
    def _build_candidate(c: SearchResult) -> dict:
        """Build a CandidateAgentIn payload from a SearchResult."""
        candidate: dict = {
            "agent_id": c.agent_id,
            "score": c.score,
            "remotes": [
                {"type": r["type"], "url": r["url"]}
                for r in (c.remotes or [])
                if isinstance(r, dict) and "type" in r and "url" in r
            ],
            "description": c.description,
            "tools": [
                {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "input_schema": t.get("inputSchema", t.get("input_schema", {})),
                }
                for t in (c.tools or [])
                if isinstance(t, dict)
            ],
            "is_available": c.is_available,
        }

        # Optional fields
        sent_optional: list[str] = []
        skipped_optional: list[str] = []

        for field, value, skip_val in [
            ("documentation_quality", c.documentation_quality, None),
            ("arena_elo", c.arena_elo, None),
            ("community_rating", c.community_rating, None),
            ("llm_extracted", c.llm_extracted, None),
        ]:
            if value is not skip_val:
                candidate[field] = value
                sent_optional.append(field)
            else:
                skipped_optional.append(field)

        if c.testability_tier and c.testability_tier != "n/a":
            candidate["testability_tier"] = c.testability_tier
            sent_optional.append("testability_tier")
        else:
            skipped_optional.append("testability_tier")

        # Log what's being sent
        tools_count = len(candidate["tools"])
        remotes_count = len(candidate["remotes"])
        logger.info(
            "  Probe candidate %s: tools=%d, remotes=%d, sent=[%s], skipped=[%s]",
            c.agent_id, tools_count, remotes_count,
            ", ".join(sent_optional) if sent_optional else "none",
            ", ".join(skipped_optional) if skipped_optional else "none",
        )

        return candidate

    def _parse_response(self, data: dict) -> ProbeResponse:
        """Parse the full probe response including rankings, task_dag, and agent_details."""
        # Parse rankings
        rankings: list[ProbeResult] = []
        for item in data.get("rankings", []):
            rankings.append(
                ProbeResult(
                    agent_id=item["agent_id"],
                    theta=float(item.get("theta", 0.0)),
                    sigma=float(item.get("sigma", 0.5)),
                    confidence=float(item.get("confidence", 0.0)),
                    testability_tier=item.get("testability_tier", "UNTESTABLE"),
                    probe_summary=item.get("probe_summary", ""),
                    prior_influence=float(item.get("prior_influence", 1.0)),
                    prior_theta=(float(item["prior_theta"]) if item.get("prior_theta") is not None else None),
                    prior_sigma=(float(item["prior_sigma"]) if item.get("prior_sigma") is not None else None),
                    scored_probes=tuple(item.get("scored_probes") or ()),
                )
            )

        # Parse task_dag
        task_dag: TaskDAG | None = None
        raw_dag = data.get("task_dag")
        if raw_dag:
            task_dag = TaskDAG(
                query=raw_dag.get("query", ""),
                intent=raw_dag.get("intent", ""),
                domain=raw_dag.get("domain", ""),
                nodes=raw_dag.get("nodes", []),
                critical_path=raw_dag.get("critical_path", []),
                estimated_difficulty=float(raw_dag.get("estimated_difficulty", 0.0)),
            )

        # Parse agent_details
        agent_details: dict[str, AgentDetail] = {}
        for ad in data.get("agent_details", []):
            aid = ad.get("agent_id", "")
            agent_details[aid] = AgentDetail(
                agent_id=aid,
                probes_generated=ad.get("probes_generated", 0),
                probes_validated=ad.get("probes_validated", 0),
                probes_executed=ad.get("probes_executed", 0),
                error_code=ad.get("error_code"),
                error_detail=ad.get("error_detail"),
            )

        return ProbeResponse(
            rankings=rankings,
            task_dag=task_dag,
            agent_details=agent_details,
        )

    def close(self) -> None:
        self._client.close()
