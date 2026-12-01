"""Build the pilot corpus from the sandbox discovery sweep.

A server enters the corpus if the sweep connected to it and it listed at least
one tool the executor may call. Mass publishers flood the registry (one GitHub
account publishes over 4,000 servers), so at most MAX_PER_NAMESPACE servers per
registry namespace are kept, chosen at random with a fixed seed.

Usage: .venv/bin/python -I corpus.py
"""
import collections
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import DATA, read_jsonl  # noqa: E402
from safety import visible_tools  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNS = ROOT / "sandbox" / "runs"
REGISTRY = ROOT / "corpus" / "registry_2026-11-29" / "servers.jsonl"
MAX_PER_NAMESPACE = 2
SEED = 0


def namespace(rec):
    n = rec.get("registry_name") or rec["id"]
    return n.split("/")[0] if "/" in n else n


def load(runs=RUNS, registry=REGISTRY, results_glob="results_*.jsonl"):
    meta = {}
    if registry.exists():
        for line in registry.open():
            r = json.loads(line)
            meta[r["name"]] = r
    targets = {}
    for f in sorted(runs.glob("targets_*.jsonl")):
        for t in read_jsonl(f):
            targets[t["id"]] = t
    servers = {}
    for f in sorted(runs.glob(results_glob)):
        if "smoke" in f.name:
            continue
        for r in read_jsonl(f):
            if not r.get("ok") or not r.get("tools"):
                continue
            t = targets.get(r["id"])
            if t is None:
                continue
            kind = t["kind"]
            tools, hidden = visible_tools(r["tools"], kind)
            if not tools:
                continue
            m = meta.get(r.get("registry_name") or t.get("registry_name") or "", {})
            desc = m.get("description") or t.get("description") or ""
            title = m.get("title") or t.get("title") or (r.get("server_info") or {}).get("name") or r["id"]
            spec = ({"kind": "stdio", "image": r["image"], "cmd": r["cmd"], "env": t.get("env") or {},
                     "user": r.get("run_user")} if kind == "stdio"
                    else {"kind": "remote", "url": r.get("url") or t["url"],
                          "transport": r.get("transport") or t["transport"]})
            servers[r["id"]] = {"sid": r["id"], "cls": t.get("cls"), "kind": kind,
                                "registry_name": t.get("registry_name"), "namespace": namespace(t),
                                "title": title, "description": desc, "tools": tools,
                                "hidden_at_discovery": hidden, "spec": spec}
    return servers


def cap_namespaces(servers, k=MAX_PER_NAMESPACE, seed=SEED):
    by = collections.defaultdict(list)
    for s in servers.values():
        by[s["namespace"]].append(s)
    rng = random.Random(seed)
    keep = []
    for ns in sorted(by):
        group = sorted(by[ns], key=lambda s: s["sid"])
        rng.shuffle(group)
        keep += group[:k]
    return sorted(keep, key=lambda s: s["sid"])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_*.jsonl", help="glob in sandbox/runs; the full run uses results_full.jsonl")
    a = ap.parse_args()
    servers = load(results_glob=a.results)
    kept = cap_namespaces(servers)
    DATA.mkdir(parents=True, exist_ok=True)
    out = DATA / "corpus.jsonl"
    with out.open("w") as f:
        for s in kept:
            f.write(json.dumps(s) + "\n")
    c = collections.Counter(s["kind"] for s in kept)
    print(f"connected with callable tools: {len(servers)}; after namespace cap: {len(kept)} {dict(c)} -> {out}")


if __name__ == "__main__":
    main()
