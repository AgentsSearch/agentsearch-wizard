"""The probe-blind judge never sees probe outcomes and keeps its own cache."""
from __future__ import annotations

from eval_framework import ground_truth
from eval_framework.ground_truth import GroundTruthJudge, strip_probe_results

OUTPUT = """Agent Description: Searches the web.
Available Tools (1):
  - search: Perform a web search.
Task Decomposition (intent: data_retrieval, domain: news):
  - S1: Search the web [capability: web_search, difficulty: 0.5]
Probe Test Results: P1: PASS; P2: FAIL
Testability: FULLY_PROBED
Probes: 2/2 executed"""


def test_strip_removes_only_probe_lines():
    s = strip_probe_results(OUTPUT)
    assert "PASS" not in s and "FULLY_PROBED" not in s and "executed" not in s
    assert "Agent Description: Searches the web." in s
    assert "- search: Perform a web search." in s
    assert "Task Decomposition" in s


def test_untested_agent_line_is_stripped_too():
    s = strip_probe_results("Agent Description: x\nProbe Test Results: Not probed (no remote endpoints)")
    assert s == "Agent Description: x"


class _FakeClient:
    pass


def _judge(tmp_path, monkeypatch, blind):
    monkeypatch.setattr(ground_truth.anthropic, "Anthropic", lambda: _FakeClient())
    j = GroundTruthJudge(output_dir=tmp_path, blind_to_probes=blind)
    seen = {}

    def fake_call(query_text, agent_output):
        seen["prompt_output"] = agent_output
        return {"grade": 1, "justification": "j", "confidence": 0.9}

    j._call_judge = fake_call
    return j, seen


def test_blind_judge_hides_probes_and_uses_own_cache(tmp_path, monkeypatch):
    j, seen = _judge(tmp_path, monkeypatch, blind=True)
    j.grade("q1", "query", "a1", OUTPUT)
    assert "PASS" not in seen["prompt_output"]
    assert (tmp_path / "_grade_cache_blind.json").exists()
    assert not (tmp_path / "_grade_cache.json").exists()
    assert "Probe" not in ground_truth._JUDGE_PROMPT_BLIND.split("User query:")[0]


def test_default_judge_unchanged(tmp_path, monkeypatch):
    j, seen = _judge(tmp_path, monkeypatch, blind=False)
    j.grade("q1", "query", "a1", OUTPUT)
    assert "P1: PASS" in seen["prompt_output"]
    assert (tmp_path / "_grade_cache.json").exists()


def test_changed_prompt_is_regraded_old_entries_reused(tmp_path, monkeypatch):
    j, seen = _judge(tmp_path, monkeypatch, blind=False)
    calls = []
    orig = j._call_judge
    j._call_judge = lambda q, o: (calls.append(q), orig(q, o))[1]
    j.grade("q1", "query v1", "a1", OUTPUT)
    j.grade("q1", "query v1", "a1", OUTPUT)          # same prompt: cached
    assert len(calls) == 1
    j.grade("q1", "query v2", "a1", OUTPUT)          # query text changed: regraded
    assert len(calls) == 2
    # An entry from before the hash existed is reused as it was.
    j._cache["q2::a2"] = {"grade": 2, "justification": "old", "confidence": 0.9}
    assert j.grade("q2", "anything", "a2", OUTPUT).grade == 2
    assert len(calls) == 2


def test_blind_original_prompt_variant(tmp_path, monkeypatch):
    monkeypatch.setattr(ground_truth.anthropic, "Anthropic", lambda: _FakeClient())
    j = GroundTruthJudge(output_dir=tmp_path, blind_to_probes=True, blind_prompt="original")
    j._call_judge = lambda q, o: {"grade": 1, "justification": "j", "confidence": 0.9}
    j.grade("q1", "query", "a1", OUTPUT)
    assert j._prompt == ground_truth._JUDGE_PROMPT
    assert (tmp_path / "_grade_cache_blind_original_prompt.json").exists()
