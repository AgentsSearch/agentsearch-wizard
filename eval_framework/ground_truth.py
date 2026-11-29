from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic

from eval_framework.models import Dataset, RelevanceGrade

_JUDGE_PROMPT = """\
You are an impartial relevance judge for an AI agent search engine.

A user has submitted a query and the search engine returned an agent as a candidate result. You are given the agent's profile which may include: its description, available tools, a task decomposition of what the query requires, and probe test results showing whether the agent's tools actually work for this query.

Your job: assess how well this agent could fulfill the user's query. Focus on CAPABILITY MATCH — does this agent have the right tools, endpoints, and demonstrated ability to handle what the user is asking for?

Key evaluation criteria:
- Does the agent's toolset cover the capabilities the query requires?
- If probe results are present (e.g. "P1: PASS"), did the agent pass functional tests relevant to the query?
- Does the agent's domain and description align with the query's intent?
- An agent with a generic description but relevant working tools is MORE useful than an agent with a matching description but no functional tools.

Grade on this scale:
- 0: Not relevant — the agent lacks the tools or capabilities needed for the query, or its domain is completely unrelated.
- 1: Partially relevant — the agent has some relevant capabilities but cannot fully address the query (e.g., covers some subtasks but not others, or tools are only tangentially related).
- 2: Highly relevant — the agent has the right tools and demonstrated capability to handle the query. Probe results (if present) confirm functional alignment.

Respond with ONLY a JSON object (no markdown fences) with these fields:
- "grade": integer (0, 1, or 2)
- "justification": string (1-2 sentences explaining your grade)
- "confidence": number between 0.0 and 1.0 (your confidence in this grade)

User query: {query_text}

Agent profile: {agent_output}
"""


# Probe-blind variant. The prompt above shows the judge each agent's probe
# outcomes and asks it to reward "demonstrated capability", so labels made with
# it are not independent of the probe signal being evaluated. This variant
# grades from the description, the tools and the query decomposition only.
_JUDGE_PROMPT_BLIND = """\
You are an impartial relevance judge for an AI agent search engine.

A user has submitted a query and the search engine returned an agent as a candidate result. You are given the agent's profile, which may include its description, its available tools and a task decomposition of what the query requires.

Your job: assess how well this agent could fulfill the user's query. Focus on CAPABILITY MATCH: does this agent have the right tools and endpoints to handle what the user is asking for?

Key evaluation criteria:
- Does the agent's toolset cover the capabilities the query requires?
- Does the agent's domain and description align with the query's intent?
- An agent with a generic description but relevant tools is MORE useful than an agent with a matching description but no relevant tools.

Grade on this scale:
- 0: Not relevant. The agent lacks the tools or capabilities needed for the query, or its domain is completely unrelated.
- 1: Partially relevant. The agent has some relevant capabilities but cannot fully address the query (e.g. it covers some subtasks but not others, or its tools are only tangentially related).
- 2: Highly relevant. The agent has the right tools to handle the query.

Respond with ONLY a JSON object (no markdown fences) with these fields:
- "grade": integer (0, 1, or 2)
- "justification": string (1-2 sentences explaining your grade)
- "confidence": number between 0.0 and 1.0 (your confidence in this grade)

User query: {query_text}

Agent profile: {agent_output}
"""

# Lines that ExecutionPipeline._build_agent_output adds from probe results.
_PROBE_LINE_PREFIXES = ("Probe Test Results:", "Testability:", "Probes:")


def strip_probe_results(agent_output: str) -> str:
    """Remove probe outcome lines so the judge cannot see them."""
    return "\n".join(
        line for line in agent_output.splitlines()
        if not line.lstrip().startswith(_PROBE_LINE_PREFIXES)
    )


class GroundTruthJudge:
    """Module A: Uses an LLM to produce relevance grades for (query, agent) pairs."""

    def __init__(
        self,
        output_dir: Path,
        model: str = "claude-opus-4-6",
        blind_to_probes: bool = False,
        blind_prompt: str = "neutral",
    ) -> None:
        """blind_prompt chooses the prompt used when blind_to_probes is set:
        "neutral" drops the probe criteria from the rubric; "original" keeps the
        March wording and only strips the probe lines from the profile. Running
        both separates the effect of hiding probes from the effect of rewording.
        """
        if blind_prompt not in ("neutral", "original"):
            raise ValueError(f"blind_prompt must be 'neutral' or 'original', got {blind_prompt!r}")
        self._client = anthropic.Anthropic()
        self._model = model
        self._blind = blind_to_probes
        self._blind_prompt = blind_prompt
        if blind_to_probes and blind_prompt == "neutral":
            self._prompt = _JUDGE_PROMPT_BLIND
        else:
            self._prompt = _JUDGE_PROMPT
        self._output_dir = output_dir
        self._output_dir.mkdir(parents=True, exist_ok=True)
        # Separate cache per judge variant, so labels from one never stand in
        # for another.
        if not blind_to_probes:
            cache_name = "_grade_cache.json"
        elif blind_prompt == "neutral":
            cache_name = "_grade_cache_blind.json"
        else:
            cache_name = "_grade_cache_blind_original_prompt.json"
        self._cache_path = self._output_dir / cache_name
        self._cache: dict[str, dict] = self._load_cache()
        self._lock = threading.Lock()

    def _load_cache(self) -> dict[str, dict]:
        if self._cache_path.exists():
            with open(self._cache_path) as f:
                return json.load(f)
        return {}

    def _flush_cache(self) -> None:
        with open(self._cache_path, "w") as f:
            json.dump(self._cache, f, indent=2)

    def grade(
        self,
        query_id: str,
        query_text: str,
        agent_id: str,
        agent_output: str,
    ) -> RelevanceGrade:
        """Return a cached grade or call the judge API.

        The cache key is query_id::agent_id. New entries also store a hash of the
        full prompt. A cached entry whose hash does not match the current prompt
        (the query text or the profile changed) is graded again. Entries without
        a hash (made before this change) are reused, as before.
        """
        cache_key = f"{query_id}::{agent_id}"
        if self._blind:
            agent_output = strip_probe_results(agent_output)
        prompt_hash = hashlib.sha256(
            self._prompt.format(query_text=query_text, agent_output=agent_output).encode()
        ).hexdigest()

        entry = self._cache.get(cache_key)
        if entry is not None and entry.get("prompt_sha256", prompt_hash) == prompt_hash:
            return RelevanceGrade(
                query_id=query_id,
                agent_id=agent_id,
                grade=entry["grade"],
                justification=entry["justification"],
                judge_confidence=entry["confidence"],
            )

        result = self._call_judge(query_text, agent_output)
        # Record which judge and which exact prompt made the label.
        result = {**result, "model": self._model, "blind_to_probes": self._blind,
                  "blind_prompt": self._blind_prompt if self._blind else None,
                  "prompt_sha256": prompt_hash}

        with self._lock:
            self._cache[cache_key] = result
            self._flush_cache()

        return RelevanceGrade(
            query_id=query_id,
            agent_id=agent_id,
            grade=result["grade"],
            justification=result["justification"],
            judge_confidence=result["confidence"],
        )

    def batch_grade(
        self, dataset: Dataset, *, max_workers: int = 4
    ) -> list[RelevanceGrade]:
        """Grade every (query, agent) pair in the dataset with parallel API calls."""
        # Build work items preserving original order
        work: list[tuple[int, str, str, str, str]] = []
        idx = 0
        for query in dataset.queries:
            for agent in query.agents:
                work.append((
                    idx,
                    query.query_id,
                    query.query_text,
                    agent.agent_id,
                    agent.agent_output,
                ))
                idx += 1

        total = len(work)
        results: list[RelevanceGrade | None] = [None] * total
        done_count = 0
        count_lock = threading.Lock()

        def _grade_one(item: tuple[int, str, str, str, str]) -> None:
            nonlocal done_count
            i, qid, qtxt, aid, aout = item
            cache_key = f"{qid}::{aid}"
            cached = cache_key in self._cache
            with count_lock:
                done_count += 1
                n = done_count
            status = "cached" if cached else "calling API"
            print(f"  [{n}/{total}] {cache_key} ({status})")
            results[i] = self.grade(qid, qtxt, aid, aout)

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_grade_one, item) for item in work]
            for future in as_completed(futures):
                future.result()  # raise any exceptions

        return [g for g in results if g is not None]

    def _call_judge(self, query_text: str, agent_output: str) -> dict:
        """Send the judge prompt to the API and parse the JSON response."""
        prompt = self._prompt.format(
            query_text=query_text,
            agent_output=agent_output,
        )

        for attempt in range(4):
            try:
                with self._client.messages.stream(
                    model=self._model,
                    max_tokens=128000,
                    thinking={
                        "type": "adaptive",
                    },
                    messages=[{"role": "user", "content": prompt}],
                ) as stream:
                    message = stream.get_final_message()
            except anthropic.RateLimitError:
                wait = 30 * (attempt + 1)
                print(f"    Rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue

            # Extract text block (skip thinking blocks)
            text = ""
            for block in message.content:
                if block.type == "text":
                    text = block.text.strip()
                    break

            try:
                parsed = json.loads(text)
                grade = int(parsed["grade"])
                if grade not in (0, 1, 2):
                    raise ValueError(f"Grade must be 0, 1, or 2, got {grade}")
                return {
                    "grade": grade,
                    "justification": str(parsed["justification"]),
                    "confidence": float(parsed["confidence"]),
                }
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                if attempt < 1:
                    print(f"    Parse error ({exc}), retrying...")
                    continue
                raise RuntimeError(
                    f"Failed to parse judge response after attempts: {text}"
                ) from exc

        raise RuntimeError("Rate limited after all retries")
