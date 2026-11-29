"""HTTP client for the search service (port 8000)."""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

import httpx

from eval_framework.config import SearchConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchResult:
    agent_id: str
    description: str
    tools: list[dict]  # [{name, description, inputSchema}, ...]
    remotes: list[dict]  # [{type, url}, ...]
    is_available: bool
    documentation_quality: float | None
    score: float
    testability_tier: str
    rank: int
    arena_elo: float | None = None
    community_rating: float | None = None
    llm_extracted: dict | None = None


class SearchClient:
    """Client for keyword and vector search endpoints."""

    def __init__(self, config: SearchConfig) -> None:
        self._config = config
        token = os.environ.get("API_TOKEN", "")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._client = httpx.Client(
            base_url=config.base_url,
            timeout=config.timeout,
            headers=headers,
        )

    def vector_search(self, query: str) -> list[SearchResult]:
        """POST /search for vector (semantic) search."""
        return self._do_search("/search", query)

    def keyword_search(self, query: str) -> list[SearchResult]:
        """POST /search/keyword for keyword search."""
        return self._do_search("/search/keyword", query)

    def _do_search(self, endpoint: str, query: str) -> list[SearchResult]:
        """Execute a search request with retry logic."""
        last_err: Exception | None = None
        for attempt in range(self._config.retries):
            try:
                resp = self._client.post(endpoint, json={"query": query, "limit": self._config.limit})
                resp.raise_for_status()
                return self._parse_results(resp.json())
            except (httpx.HTTPError, KeyError, TypeError) as exc:
                last_err = exc
                wait = 2 ** attempt
                logger.warning(
                    "Search %s attempt %d failed: %s. Retrying in %ds...",
                    endpoint, attempt + 1, exc, wait,
                )
                time.sleep(wait)

        logger.error("Search %s failed after %d retries: %s", endpoint, self._config.retries, last_err)
        return []

    def _parse_results(self, data: list[dict] | dict) -> list[SearchResult]:
        """Parse raw JSON response into SearchResult objects."""
        items = data if isinstance(data, list) else data.get("results", [])
        results: list[SearchResult] = []
        for i, item in enumerate(items):
            agent_id = item.get("agent_id") or item.get("id")
            description = item.get("description", "")
            if not agent_id:
                logger.warning("Skipping search result with missing agent_id at index %d", i)
                continue
            if not description:
                logger.warning("Skipping agent %s with empty description", agent_id)
                continue
            results.append(
                SearchResult(
                    agent_id=agent_id,
                    description=description,
                    tools=item.get("tools", []),
                    remotes=item.get("remotes", []),
                    is_available=item.get("is_available", True),
                    documentation_quality=item.get("documentation_quality"),
                    score=float(item.get("score", 0.0)),
                    testability_tier=item.get("testability_tier", "UNTESTABLE"),
                    rank=i + 1,  # 1-based rank
                    arena_elo=item.get("arena_elo"),
                    community_rating=item.get("community_rating"),
                    llm_extracted=item.get("llm_extracted"),
                )
            )
        return results

    def close(self) -> None:
        self._client.close()
