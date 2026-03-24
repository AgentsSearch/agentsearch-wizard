"""Load evaluation tasks from evaluation_tasks.json."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvalTask:
    task_id: str
    query: str
    expected_intent: str
    expected_domain: str
    difficulty: str


def load_tasks(path: Path | str) -> list[EvalTask]:
    """Read evaluation_tasks.json (flat array) into EvalTask dataclasses."""
    with open(path) as f:
        raw = json.load(f)

    tasks: list[EvalTask] = []
    for item in raw:
        tasks.append(
            EvalTask(
                task_id=item["id"],
                query=item["query"],
                expected_intent=item["expected_intent"],
                expected_domain=item["expected_domain"],
                difficulty=item["difficulty"],
            )
        )
    return tasks
