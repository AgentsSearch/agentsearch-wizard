"""Draw the full-run discovery sample from the 29 November 2026 registry crawl.

Frame: servers with a stdio package that needs no secret, or else a remote with no declared auth.
Smithery-hosted remotes (provider shut down on 31 October 2026) are excluded.
Route: stdio when a keyless package exists, otherwise the remote. This matches the sweep's projection frames.
Cap: at most MAX_PER_NAMESPACE servers per registry namespace, so mass publishers cannot dominate.
Draw: seeded shuffle of the whole frame, then take servers in order until N are kept.

Usage: python3 -I corpus/scripts/sample_full.py   (from the repo root)
Writes sandbox/runs/targets_full.jsonl and corpus/full_sample_summary.json.
"""
import collections
import json
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parents[2]
SERVERS = ROOT / "corpus/registry_2026-11-29/servers.jsonl"
OUT = ROOT / "sandbox/runs/targets_full.jsonl"
SUMMARY = ROOT / "corpus/full_sample_summary.json"
SEED = 1          # the pilot sweeps used seed 0
N = 2000
MAX_PER_NAMESPACE = 2


def target(r):
    if r["stdio_keyless"]:
        p = r["pick_package"]
        return {"id": "f/" + r["name"], "cls": "full_stdio", "kind": "stdio", "registry_name": r["name"],
                "runtime": p["runtime"], "identifier": p["identifier"], "version": p["version"],
                "args": p["args"], "env": p["env"]}
    return {"id": "f/" + r["name"], "cls": "full_remote", "kind": "remote", "registry_name": r["name"],
            "transport": r["pick_remote"]["transport"], "url": r["pick_remote"]["url"]}


def main():
    rows = [json.loads(l) for l in SERVERS.open()]
    frame = [r for r in rows if (r["stdio_keyless"] or r["remote_open"]) and not r["provider_shutdown"]]
    frame.sort(key=lambda r: r["name"])
    random.Random(SEED).shuffle(frame)
    per_ns, kept = collections.Counter(), []
    for r in frame:
        if per_ns[r["namespace"]] >= MAX_PER_NAMESPACE:
            continue
        per_ns[r["namespace"]] += 1
        kept.append(r)
        if len(kept) == N:
            break
    with OUT.open("w") as f:
        for r in kept:
            f.write(json.dumps(target(r)) + "\n")
    kinds = collections.Counter("stdio" if r["stdio_keyless"] else "remote" for r in kept)
    summary = {"seed": SEED, "n": len(kept), "frame": len(frame), "max_per_namespace": MAX_PER_NAMESPACE,
               "by_kind": dict(kinds), "namespaces": len(per_ns),
               "frame_by_kind": dict(collections.Counter("stdio" if r["stdio_keyless"] else "remote" for r in frame)),
               "runtimes": dict(collections.Counter(r["pick_package"]["runtime"] for r in kept if r["stdio_keyless"]))}
    SUMMARY.write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
