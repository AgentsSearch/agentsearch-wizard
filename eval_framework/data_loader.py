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
            rankings = Rankings(
                keyword=int(a["rankings"]["keyword"]),
                semantic=int(a["rankings"]["semantic"]),
                probe_augmented=int(a["rankings"]["probe_augmented"]),
            )
            agent = AgentRecord(
                agent_id=str(a["agent_id"]),
                agent_output=str(a["agent_output"]),
                theta=float(a["theta"]),
                sigma=float(a["sigma"]),
                testability_tier=TestabilityTier(a["testability_tier"]),
                prior_influence=float(a["prior_influence"]),
                rankings=rankings,
            )
            agents.append(agent)

        query = QueryRecord(
            query_id=str(q["query_id"]),
            query_text=str(q["query_text"]),
            agents=agents,
        )
        queries.append(query)

    return Dataset(queries=queries)
