"""The prior and scored probes survive probe response -> dataset.json -> loader."""
from __future__ import annotations

import json
from dataclasses import asdict

from eval_framework.config import ProbeConfig
from eval_framework.data_loader import load_dataset
from eval_framework.models import AgentRecord, Dataset, QueryRecord, Rankings, TestabilityTier
from eval_framework.probe_client import ProbeClient

PROBES = [{"probe_id": "P1", "difficulty": 0.4, "discrimination": 1.5, "score": 1.0}]


def test_probe_response_fields_are_parsed():
    client = ProbeClient(ProbeConfig(base_url="http://localhost:1", timeout=1, retries=0))
    try:
        resp = client._parse_response({"rankings": [{
            "agent_id": "a1", "theta": 0.6, "sigma": 0.29, "confidence": 0.7,
            "testability_tier": "PARTIALLY_PROBED", "probe_summary": "P1: PASS",
            "prior_influence": 0.95, "prior_theta": 0.55, "prior_sigma": 0.3,
            "scored_probes": PROBES,
        }]})
    finally:
        client.close()
    r = resp.rankings[0]
    assert (r.prior_theta, r.prior_sigma, list(r.scored_probes)) == (0.55, 0.3, PROBES)


def test_old_probe_response_still_parses():
    client = ProbeClient(ProbeConfig(base_url="http://localhost:1", timeout=1, retries=0))
    try:
        resp = client._parse_response({"rankings": [{"agent_id": "a1", "theta": 0.6}]})
    finally:
        client.close()
    assert resp.rankings[0].prior_theta is None
    assert resp.rankings[0].scored_probes == ()


def test_dataset_roundtrip(tmp_path):
    agent = AgentRecord(
        agent_id="a1", agent_output="x", theta=0.6, sigma=0.29,
        testability_tier=TestabilityTier.PARTIALLY_PROBED, prior_influence=0.95,
        rankings=Rankings(keyword=1, semantic=1, probe_augmented=1, semantic_enriched=1, semantic_enriched_fp=1),
        prior_theta=0.55, prior_sigma=0.3, scored_probes=PROBES,
    )
    ds = Dataset(queries=[QueryRecord(query_id="q1", query_text="t", agents=[agent])])
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(asdict(ds)))
    loaded = load_dataset(path).queries[0].agents[0]
    assert loaded == agent


def test_march_dataset_loads_without_prior(tmp_path):
    raw = {"queries": [{"query_id": "q1", "query_text": "t", "agents": [{
        "agent_id": "a1", "agent_output": "x", "theta": 0.5, "sigma": 0.3,
        "testability_tier": "UNTESTABLE", "prior_influence": 1.0,
        "rankings": {"keyword": 1, "semantic": 1, "probe_augmented": 1},
    }]}]}
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(raw))
    a = load_dataset(path).queries[0].agents[0]
    assert a.prior_theta is None and a.scored_probes == []
