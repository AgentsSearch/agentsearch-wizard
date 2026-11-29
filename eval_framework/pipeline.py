"""Execution pipeline: search, probe, rank, assemble Dataset."""
from __future__ import annotations

import dataclasses
import logging

from eval_framework.config import PipelineConfig
from eval_framework.models import (
    AgentRecord,
    Dataset,
    QueryRecord,
    Rankings,
    TestabilityTier,
)
from eval_framework.probe_client import (
    AgentDetail,
    ProbeClient,
    ProbeResponse,
    ProbeResult,
    TaskDAG,
)
from eval_framework.ranking import (
    EnrichedCandidate,
    RankCandidate,
    compute_enriched_fp_only_scores,
    compute_enriched_scores,
    compute_rank_scores,
)
from eval_framework.search_client import SearchClient, SearchResult
from eval_framework.task_loader import EvalTask

logger = logging.getLogger(__name__)


class ExecutionPipeline:
    """Orchestrates search → probe → rank → assemble for each query."""

    def __init__(self, config: PipelineConfig) -> None:
        self._config = config
        self._search = SearchClient(config.search)
        self._probe = ProbeClient(config.probe)

    def run(self, tasks: list[EvalTask]) -> Dataset:
        """Execute the full pipeline for all evaluation tasks."""
        query_records: list[QueryRecord] = []
        skipped: list[str] = []

        for i, task in enumerate(tasks, 1):
            print(f"  [{i}/{len(tasks)}] Processing: {task.task_id}")
            record = self._process_task(task)
            if record is None:
                skipped.append(task.task_id)
                continue
            query_records.append(record)

        if skipped:
            print(f"\n  Warning: Skipped {len(skipped)} queries (both searches failed): {skipped}")

        return Dataset(queries=query_records)

    def _process_task(self, task: EvalTask) -> QueryRecord | None:
        """Process a single evaluation task through the full pipeline."""
        # Step 1: Call both searches
        vector_results = self._search.vector_search(task.query)
        keyword_results = self._search.keyword_search(task.query)

        if not vector_results and not keyword_results:
            logger.warning("Both searches returned empty for %s, skipping.", task.task_id)
            return None

        # Step 2: Merge by agent_id (vector data is canonical)
        merged = self._merge_results(vector_results, keyword_results)
        overlap = {r.agent_id for r in vector_results} & {r.agent_id for r in keyword_results}
        print(f"    Search: vector={len(vector_results)}, keyword={len(keyword_results)}, overlap={len(overlap)}, merged={len(merged)}")

        # Step 3: Probe the selected candidates (see ProbeConfig.probe_top_n)
        vector_agent_ids = {r.agent_id for r in vector_results}
        to_probe = self._select_probe_candidates(vector_results, keyword_results)
        n_kw = sum(1 for c in to_probe if c.agent_id not in vector_agent_ids)
        print(f"    Probing {len(to_probe)} candidates ({n_kw} keyword-only)...")
        probe_response = self._probe_agents(task.query, to_probe)

        # Extract probe data
        probe_map: dict[str, ProbeResult] = {}
        detail_map: dict[str, AgentDetail] = {}
        task_dag: TaskDAG | None = None
        if probe_response:
            probe_map = {pr.agent_id: pr for pr in probe_response.rankings}
            detail_map = probe_response.agent_details
            task_dag = probe_response.task_dag

            probed_tiers = {}
            for pr in probe_response.rankings:
                probed_tiers[pr.testability_tier] = probed_tiers.get(pr.testability_tier, 0) + 1
            tier_summary = ", ".join(f"{t}={c}" for t, c in sorted(probed_tiers.items()))
            dag_info = f"intent={task_dag.intent}, domain={task_dag.domain}, subtasks={len(task_dag.nodes)}" if task_dag else "none"
            print(f"    Probe results: {len(probe_map)} ranked [{tier_summary}], task_dag=[{dag_info}]")

            for pr in probe_response.rankings:
                detail = detail_map.get(pr.agent_id)
                probes_info = f"{detail.probes_executed}/{detail.probes_generated} executed" if detail else "no detail"
                print(f"      {pr.agent_id}: {pr.probe_summary} | tier={pr.testability_tier} | {probes_info}")
        else:
            print(f"    Probe FAILED — applying defaults to all agents")

        # Step 4: Apply probe results or defaults, build rank candidates
        rank_candidates: list[RankCandidate] = []
        agent_data: dict[str, dict] = {}

        for agent_id, info in merged.items():
            if agent_id in probe_map:
                pr = probe_map[agent_id]
                theta = pr.theta
                sigma = pr.sigma
                tier_str = pr.testability_tier
                prior_influence = pr.prior_influence
                confidence = pr.confidence
                probe_summary = pr.probe_summary
                prior_theta = pr.prior_theta
                prior_sigma = pr.prior_sigma
                scored_probes = list(pr.scored_probes)
            elif agent_id in vector_agent_ids:
                # Vector result but probe failed — apply defaults
                theta = self._config.defaults.theta
                sigma = self._config.defaults.sigma
                tier_str = self._config.defaults.testability_tier
                prior_influence = self._config.defaults.prior_influence
                confidence = 0.0
                probe_summary = ""
                prior_theta = None
                prior_sigma = None
                scored_probes = []
            else:
                # Keyword-only result — apply defaults
                theta = self._config.defaults.theta
                sigma = self._config.defaults.sigma
                tier_str = self._config.defaults.testability_tier
                prior_influence = self._config.defaults.prior_influence
                confidence = 0.0
                probe_summary = ""
                prior_theta = None
                prior_sigma = None
                scored_probes = []

            # Extract probe execution stats
            detail = detail_map.get(agent_id)
            probes_generated = detail.probes_generated if detail else 0
            probes_validated = detail.probes_validated if detail else 0
            probes_executed = detail.probes_executed if detail else 0
            error_code = detail.error_code if detail else None

            rank_candidates.append(
                RankCandidate(
                    agent_id=agent_id,
                    theta=theta,
                    sigma=sigma,
                    prior_influence=prior_influence,
                    testability_tier=tier_str,
                )
            )
            agent_data[agent_id] = {
                "description": info["description"],
                "tools": info["tools"],
                "theta": theta,
                "sigma": sigma,
                "testability_tier": tier_str,
                "prior_influence": prior_influence,
                "keyword_rank": info["keyword_rank"],
                "semantic_rank": info["semantic_rank"],
                "semantic_score": info["semantic_score"],
                "documentation_quality": info["documentation_quality"],
                "arena_elo": info["arena_elo"],
                "community_rating": info["community_rating"],
                "is_available": info["is_available"],
                "confidence": confidence,
                "probe_summary": probe_summary,
                "probes_generated": probes_generated,
                "probes_validated": probes_validated,
                "probes_executed": probes_executed,
                "error_code": error_code,
                "prior_theta": prior_theta,
                "prior_sigma": prior_sigma,
                "scored_probes": scored_probes,
            }

        # Step 5: Compute probe-augmented ranking
        pa_ranks = compute_rank_scores(rank_candidates, self._config.ranking)

        # Step 5b: Compute semantic-enriched ranking
        enriched_candidates = [
            EnrichedCandidate(
                agent_id=aid,
                theta=d["theta"],
                testability_tier=d["testability_tier"],
                semantic_score=d["semantic_score"],
            )
            for aid, d in agent_data.items()
        ]
        enriched_ranks = compute_enriched_scores(enriched_candidates, self._config.ranking)
        enriched_fp_ranks = compute_enriched_fp_only_scores(enriched_candidates, self._config.ranking)

        # Step 6: Build AgentRecords with rich agent_output
        agents: list[AgentRecord] = []
        for agent_id, data in agent_data.items():
            tier = TestabilityTier(data["testability_tier"])
            agent_output = self._build_agent_output(
                agent_id=agent_id,
                description=data["description"],
                tools=data["tools"],
                probe_result=probe_map.get(agent_id),
                agent_detail=detail_map.get(agent_id),
                task_dag=task_dag,
            )
            agents.append(
                AgentRecord(
                    agent_id=agent_id,
                    agent_output=agent_output,
                    theta=data["theta"],
                    sigma=data["sigma"],
                    testability_tier=tier,
                    prior_influence=data["prior_influence"],
                    rankings=Rankings(
                        keyword=data["keyword_rank"],
                        semantic=data["semantic_rank"],
                        probe_augmented=pa_ranks.get(agent_id, self._config.missing_rank),
                        semantic_enriched=enriched_ranks.get(agent_id, self._config.missing_rank),
                        semantic_enriched_fp=enriched_fp_ranks.get(agent_id, self._config.missing_rank),
                    ),
                    semantic_score=data["semantic_score"],
                    documentation_quality=data["documentation_quality"],
                    arena_elo=data["arena_elo"],
                    community_rating=data["community_rating"],
                    is_available=data["is_available"],
                    confidence=data["confidence"],
                    probe_summary=data["probe_summary"],
                    probes_generated=data["probes_generated"],
                    probes_validated=data["probes_validated"],
                    probes_executed=data["probes_executed"],
                    error_code=data["error_code"],
                    prior_theta=data["prior_theta"],
                    prior_sigma=data["prior_sigma"],
                    scored_probes=data["scored_probes"],
                )
            )

        # Extract TaskDAG metadata for QueryRecord
        task_intent = task_dag.intent if task_dag else ""
        task_domain = task_dag.domain if task_dag else ""
        task_difficulty = task_dag.estimated_difficulty if task_dag else 0.0
        task_node_count = len(task_dag.nodes) if task_dag else 0
        task_critical_path = task_dag.critical_path if task_dag else None

        return QueryRecord(
            query_id=task.task_id,
            query_text=task.query,
            agents=agents,
            task_intent=task_intent,
            task_domain=task_domain,
            task_difficulty=task_difficulty,
            task_node_count=task_node_count,
            task_critical_path=task_critical_path,
        )

    @staticmethod
    def _build_agent_output(
        *,
        agent_id: str,
        description: str,
        tools: list[dict],
        probe_result: ProbeResult | None,
        agent_detail: AgentDetail | None,
        task_dag: TaskDAG | None,
    ) -> str:
        """Build a rich agent_output combining description, tools, probe results, and task DAG."""
        parts: list[str] = []

        # Agent description
        parts.append(f"Agent Description: {description}")

        # Tools with descriptions
        tool_entries = []
        for t in (tools or []):
            if not isinstance(t, dict) or not t.get("name"):
                continue
            name = t["name"]
            desc = t.get("description", "")
            if desc:
                tool_entries.append(f"  - {name}: {desc}")
            else:
                tool_entries.append(f"  - {name}")
        if tool_entries:
            parts.append(f"Available Tools ({len(tool_entries)}):")
            parts.extend(tool_entries)

        # Task decomposition from probe
        if task_dag:
            subtasks = []
            for node in task_dag.nodes:
                subtasks.append(f"  - {node['id']}: {node['description']} [capability: {node.get('capability', 'unknown')}, difficulty: {node.get('difficulty', '?')}]")
            parts.append(f"Task Decomposition (intent: {task_dag.intent}, domain: {task_dag.domain}):")
            parts.extend(subtasks)

        # Probe results (without theta/sigma/confidence to avoid biasing the judge)
        if probe_result:
            parts.append(f"Probe Test Results: {probe_result.probe_summary}")
            parts.append(f"Testability: {probe_result.testability_tier}")

            if agent_detail:
                parts.append(
                    f"Probes: {agent_detail.probes_executed}/{agent_detail.probes_generated} executed"
                    + (f" | Error: {agent_detail.error_detail}" if agent_detail.error_detail else "")
                )
        else:
            parts.append("Probe Test Results: Not probed (no remote endpoints or probe service unavailable)")

        return "\n".join(parts)

    def _merge_results(
        self,
        vector_results: list[SearchResult],
        keyword_results: list[SearchResult],
    ) -> dict[str, dict]:
        """Merge vector and keyword results by agent_id. Vector data is canonical."""
        merged: dict[str, dict] = {}
        missing = self._config.missing_rank

        # Add all vector results first (canonical)
        for r in vector_results:
            merged[r.agent_id] = {
                "description": r.description,
                "tools": r.tools or [],
                "semantic_rank": r.rank,
                "keyword_rank": missing,
                "semantic_score": r.score,
                "documentation_quality": r.documentation_quality,
                "arena_elo": r.arena_elo,
                "community_rating": r.community_rating,
                "is_available": r.is_available,
            }

        # Add keyword results
        for r in keyword_results:
            if r.agent_id in merged:
                merged[r.agent_id]["keyword_rank"] = r.rank
            else:
                merged[r.agent_id] = {
                    "description": r.description,
                    "tools": r.tools or [],
                    "semantic_rank": missing,
                    "keyword_rank": r.rank,
                    "semantic_score": 0.0,
                    "documentation_quality": r.documentation_quality,
                    "arena_elo": r.arena_elo,
                    "community_rating": r.community_rating,
                    "is_available": r.is_available,
                }

        return merged

    def _select_probe_candidates(
        self,
        vector_results: list[SearchResult],
        keyword_results: list[SearchResult],
    ) -> list[SearchResult]:
        """Candidates to send to the probe service.

        probe_top_n = n: the top n vector results (March: all 5 of them).
        probe_top_n = None: every vector result, then every keyword-only
        result. Keyword-only results are sent with score 0.0, the semantic
        score the dataset records for them, because the keyword score is a
        match count, not a similarity in [0, 1].
        """
        top_n = self._config.probe.probe_top_n
        if top_n is not None:
            return list(vector_results[:top_n])
        seen = {r.agent_id for r in vector_results}
        keyword_only = []
        for r in keyword_results:
            if r.agent_id in seen:
                continue
            seen.add(r.agent_id)
            keyword_only.append(dataclasses.replace(r, score=0.0))
        return list(vector_results) + keyword_only

    def _probe_agents(
        self,
        query: str,
        candidates: list[SearchResult],
    ) -> ProbeResponse | None:
        """Probe the given candidates. Returns full ProbeResponse or None."""
        if not candidates:
            return None

        return self._probe.probe(query, candidates)

    def close(self) -> None:
        self._search.close()
        self._probe.close()
