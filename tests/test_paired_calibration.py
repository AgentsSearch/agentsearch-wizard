"""Prior and posterior calibration are compared on identical pairs."""
from __future__ import annotations

import pytest

from eval_framework.calibration import CalibrationEvaluator
from eval_framework.models import (
    AgentRecord, Dataset, QueryRecord, Rankings, RelevanceGrade, TestabilityTier,
)

R = Rankings(keyword=1, semantic=1, probe_augmented=1, semantic_enriched=1, semantic_enriched_fp=1)


def _agent(aid, tier, prior, post):
    return AgentRecord(agent_id=aid, agent_output="", theta=post, sigma=0.3,
                       testability_tier=TestabilityTier(tier), prior_influence=0.9,
                       rankings=R, prior_theta=prior)


def _evaluator(tmp_path, agents_by_query, grades):
    ds = Dataset(queries=[QueryRecord(query_id=q, query_text="", agents=a) for q, a in agents_by_query.items()])
    gs = [RelevanceGrade(query_id=q, agent_id=a, grade=g, justification="", judge_confidence=1.0)
          for (q, a), g in grades.items()]
    return CalibrationEvaluator(ds, gs, tmp_path)


def test_posterior_worse_than_prior_on_same_pairs(tmp_path):
    # Prior says 0.9 for relevant agents and 0.1 for irrelevant ones (well calibrated).
    # Probes push both to 0.5 (worse).
    agents = {f"q{i}": [_agent("good", "PARTIALLY_PROBED", 0.9, 0.5),
                        _agent("bad", "PARTIALLY_PROBED", 0.1, 0.5)] for i in range(10)}
    grades = {(f"q{i}", "good"): 2 for i in range(10)} | {(f"q{i}", "bad"): 0 for i in range(10)}
    r = _evaluator(tmp_path, agents, grades).paired_prior_vs_posterior(n_boot=500)
    pp = r["PARTIALLY_PROBED"]
    assert pp["n_pairs"] == 20 and pp["n_queries"] == 10
    assert pp["brier_prior"] == pytest.approx(0.01)
    assert pp["brier_posterior"] == pytest.approx(0.25)
    # ECE cannot see this: a constant 0.5 matches the 50% base rate, so its ECE
    # is 0 although it separates nothing. The Brier score catches it.
    assert pp["ece_posterior"] == pytest.approx(0.0)
    assert pp["ece_prior"] == pytest.approx(0.1)
    assert pp["brier_diff_ci95"][0] > 0
    assert r["ANY_PROBED"]["n_pairs"] == 20
    assert "FULLY_PROBED" not in r


def test_untestable_and_missing_prior_are_excluded(tmp_path):
    agents = {"q1": [
        _agent("ut", "UNTESTABLE", 0.5, 0.5),
        AgentRecord(agent_id="old", agent_output="", theta=0.7, sigma=0.3,
                    testability_tier=TestabilityTier.FULLY_PROBED, prior_influence=0.9, rankings=R),
        _agent("fp", "FULLY_PROBED", 0.4, 0.8),
    ]}
    grades = {("q1", "ut"): 1, ("q1", "old"): 1, ("q1", "fp"): 1}
    r = _evaluator(tmp_path, agents, grades).paired_prior_vs_posterior(n_boot=200)
    assert r["FULLY_PROBED"]["n_pairs"] == 1
    assert r["ANY_PROBED"]["n_pairs"] == 1
    assert r["FULLY_PROBED"]["brier_posterior"] == pytest.approx(0.04)


def test_no_prior_in_dataset_gives_empty_result(tmp_path):
    agents = {"q1": [AgentRecord(agent_id="a", agent_output="", theta=0.7, sigma=0.3,
                                 testability_tier=TestabilityTier.FULLY_PROBED,
                                 prior_influence=0.9, rankings=R)]}
    assert _evaluator(tmp_path, agents, {("q1", "a"): 1}).paired_prior_vs_posterior() == {}
