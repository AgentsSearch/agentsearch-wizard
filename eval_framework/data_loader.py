from __future__ import annotations

import json
from pathlib import Path

from eval_framework.models import (
    AgentRecord,
    Dataset,
    QueryRecord,
    Rankings,
    TestabilityTier,
)


def load_dataset(path: Path) -> Dataset:
    """Load and validate the ranked-agent dataset from a JSON file."""
    with open(path) as f:
        raw = json.load(f)

    queries: list[QueryRecord] = []
    for q in raw["queries"]:
        agents: list[AgentRecord] = []
        for a in q["agents"]:
            rank_data = a["rankings"]
            rankings = Rankings(
                keyword=int(rank_data["keyword"]),
                semantic=int(rank_data["semantic"]),
                probe_augmented=int(rank_data["probe_augmented"]),
                semantic_enriched=int(rank_data.get("semantic_enriched", rank_data["semantic"])),
                semantic_enriched_fp=int(rank_data.get("semantic_enriched_fp", rank_data.get("semantic_enriched", rank_data["semantic"]))),
            )
            agent = AgentRecord(
                agent_id=str(a["agent_id"]),
                agent_output=str(a["agent_output"]),
                theta=float(a["theta"]),
                sigma=float(a["sigma"]),
                testability_tier=TestabilityTier(a["testability_tier"]),
                prior_influence=float(a["prior_influence"]),
                rankings=rankings,
                semantic_score=float(a.get("semantic_score", 0.0)),
                documentation_quality=a.get("documentation_quality"),
                arena_elo=a.get("arena_elo"),
                community_rating=a.get("community_rating"),
                is_available=bool(a.get("is_available", True)),
                confidence=float(a.get("confidence", 0.0)),
                probe_summary=str(a.get("probe_summary", "")),
                probes_generated=int(a.get("probes_generated", 0)),
                probes_validated=int(a.get("probes_validated", 0)),
                probes_executed=int(a.get("probes_executed", 0)),
                error_code=a.get("error_code"),
                prior_theta=(float(a["prior_theta"]) if a.get("prior_theta") is not None else None),
                prior_sigma=(float(a["prior_sigma"]) if a.get("prior_sigma") is not None else None),
                scored_probes=list(a.get("scored_probes") or []),
            )
            agents.append(agent)

        query = QueryRecord(
            query_id=str(q["query_id"]),
            query_text=str(q["query_text"]),
            agents=agents,
            task_intent=str(q.get("task_intent", "")),
            task_domain=str(q.get("task_domain", "")),
            task_difficulty=float(q.get("task_difficulty", 0.0)),
            task_node_count=int(q.get("task_node_count", 0)),
            task_critical_path=q.get("task_critical_path"),
        )
        queries.append(query)

    return Dataset(queries=queries)
