"""Which candidates get probed, and with which probe-service preset.

HTTP goes through httpx.MockTransport. Nothing leaves the machine.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from eval_framework.config import ProbeConfig, SearchConfig, load_config
from eval_framework.pipeline import ExecutionPipeline
from eval_framework.probe_client import ProbeClient
from eval_framework.search_client import SearchClient, SearchResult

ROOT = Path(__file__).resolve().parent.parent


def _result(agent_id: str, score: float, rank: int) -> SearchResult:
    return SearchResult(agent_id=agent_id, description="d", tools=[], remotes=[], is_available=True,
                        documentation_quality=None, score=score, testability_tier="n/a", rank=rank)


VECTOR = [_result(f"v{i}", 0.5 - i / 100, i) for i in range(1, 6)]
KEYWORD = [_result("v2", 3.0, 1), _result("k1", 4.0, 2), _result("k2", 2.0, 3), _result("k1", 1.0, 4)]


def _select(probe_top_n):
    probe = ProbeConfig(base_url="http://x", timeout=1, retries=1, probe_top_n=probe_top_n)
    stub = SimpleNamespace(_config=SimpleNamespace(probe=probe))
    return ExecutionPipeline._select_probe_candidates(stub, VECTOR, KEYWORD)


def test_march_probes_top_vector_results_only():
    assert [c.agent_id for c in _select(5)] == ["v1", "v2", "v3", "v4", "v5"]
    assert [c.agent_id for c in _select(2)] == ["v1", "v2"]


def test_none_probes_every_candidate_once():
    chosen = _select(None)
    assert [c.agent_id for c in chosen] == ["v1", "v2", "v3", "v4", "v5", "k1", "k2"]
    # Vector scores untouched; keyword-only scores become 0.0, as recorded in the dataset.
    assert chosen[1].score == VECTOR[1].score
    assert [c.score for c in chosen[5:]] == [0.0, 0.0]


def test_probe_top_n_must_be_positive():
    with pytest.raises(ValueError):
        ProbeConfig(base_url="http://x", timeout=1, retries=1, probe_top_n=0)


def test_named_configs():
    default = load_config(ROOT / "config" / "default.yaml")
    march = load_config(ROOT / "config" / "march.yaml")
    assert (default.probe.probe_top_n, default.probe.preset) == (None, "full_coverage")
    assert (march.probe.probe_top_n, march.probe.preset, march.search.limit) == (5, "march", 5)
    # Everything else is identical.
    assert replace(march.probe, probe_top_n=None, preset="full_coverage") == default.probe
    assert (march.ranking, march.defaults, march.missing_rank) == \
        (default.ranking, default.defaults, default.missing_rank)


def _probe_client(handler, preset=None, retries=2) -> ProbeClient:
    c = ProbeClient(ProbeConfig(base_url="http://probe", timeout=1, retries=retries, preset=preset))
    c._client.close()
    c._client = httpx.Client(base_url="http://probe", transport=httpx.MockTransport(handler))
    return c


def test_preset_is_sent():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"rankings": []})

    _probe_client(handler, preset="full_coverage").probe("q", VECTOR[:1])
    _probe_client(handler).probe("q", VECTOR[:1])
    assert seen[0]["preset"] == "full_coverage"
    assert "preset" not in seen[1]


def test_unavailable_preset_stops_without_retrying():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503, json={"detail": "Preset 'full_coverage' is not available: no key"})

    with pytest.raises(RuntimeError, match="cannot run this preset"):
        _probe_client(handler, preset="full_coverage", retries=3).probe("q", VECTOR[:1])
    assert len(calls) == 1


def test_search_limit_is_sent():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=[])

    c = SearchClient(SearchConfig(base_url="http://search", timeout=1, retries=1, limit=20))
    c._client.close()
    c._client = httpx.Client(base_url="http://search", transport=httpx.MockTransport(handler))
    c.vector_search("q")
    assert seen[0]["limit"] == 20
    assert SearchConfig(base_url="x", timeout=1, retries=1).limit == 5
