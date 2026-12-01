"""Build the server table from a raw crawl of the official MCP Registry and draw the discovery samples.

Usage (from corpus/):
    python3 -I scripts/registry_build.py registry_2026-11-29/raw registry_2026-11-29 ../sandbox/runs

Writes:
    registry_2026-11-29/servers.jsonl   one row per latest active server, with frame flags
    registry_2026-11-29/summary.json    counts per frame
    ../sandbox/runs/targets_b.jsonl     300 stdio packages with no required secret (seed 0)
    ../sandbox/runs/targets_c.jsonl     300 remotes with no declared auth (seed 0)

Frames (a server can be in both):
    stdio_keyless: has an npm, PyPI or OCI package with stdio transport and no required
                   secret environment variable (isSecret, or a name containing KEY, TOKEN,
                   SECRET or PASSWORD) and no required package argument without a value.
    remote_open:   has a streamable-http or sse remote with no required header and no
                   {template} in the URL.
Only packageArguments with a fixed value or a default are passed. runtimeArguments are never
passed, because for OCI they are docker flags (mounts, privileges).
"""
import collections
import glob
import json
import os
import random
import sys

raw, outdir, runs = sys.argv[1], sys.argv[2], sys.argv[3]
# Smithery's hosted proxy shut down on 31 October 2026. Remotes on these hosts are marked
# provider_shutdown, kept out of the remote_open frame and counted separately.
SHUTDOWN_HOSTS = ("run.tools", "server.smithery.ai")


def is_shutdown_host(url):
    import urllib.parse
    h = (urllib.parse.urlparse(url).hostname or "").lower()
    return any(h == x or h.endswith("." + x) for x in SHUTDOWN_HOSTS)
SECRETY = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL")


def is_secret(v):
    n = (v.get("name") or "").upper()
    return bool(v.get("isSecret")) or any(s in n for s in SECRETY)


def env_for(p):
    env, blockers = {}, []
    for v in p.get("environmentVariables") or []:
        val = v.get("value") if v.get("value") is not None else v.get("default")
        if v.get("isRequired") and is_secret(v) and val in (None, ""):
            blockers.append(v.get("name"))
        elif val not in (None, "") and not is_secret(v):
            env[v["name"]] = str(val)
    return env, blockers


def args_for(p):
    out, blockers = [], []
    for a in p.get("packageArguments") or []:
        val = a.get("value") if a.get("value") is not None else a.get("default")
        if val in (None, ""):
            if a.get("isRequired"):
                blockers.append(a.get("name") or a.get("valueHint") or "positional")
            continue
        if a.get("type") == "named":
            out += [a["name"], str(val)]
        else:
            out.append(str(val))
    return out, blockers


latest, entries = {}, 0
for f in sorted(glob.glob(os.path.join(raw, "page*.json"))):
    for e in json.load(open(f)).get("servers", []):
        entries += 1
        m = e.get("_meta", {}).get("io.modelcontextprotocol.registry/official", {})
        if m.get("status") == "active" and m.get("isLatest"):
            latest[e["server"]["name"]] = (e["server"], m)

rows = []
for name in sorted(latest):
    s, m = latest[name]
    pk = []
    for p in s.get("packages") or []:
        if p.get("registryType") not in ("npm", "pypi", "oci"):
            continue
        if (p.get("transport") or {}).get("type") != "stdio":
            continue
        env, eb = env_for(p)
        args, ab = args_for(p)
        pk.append({"runtime": p["registryType"], "identifier": p.get("identifier"), "version": p.get("version"),
                   "env": env, "args": args, "blockers": eb + ab})
    keyless = [p for p in pk if not p["blockers"] and p["identifier"]]
    shut = [r for r in s.get("remotes") or [] if is_shutdown_host(r.get("url") or "")]
    rem = [r for r in s.get("remotes") or []
           if r.get("type") in ("streamable-http", "sse") and "{" not in (r.get("url") or "")
           and not any(h.get("isRequired") for h in (r.get("headers") or []))
           and not is_shutdown_host(r.get("url") or "")]
    rows.append({
        "name": name, "title": s.get("title"), "description": s.get("description"), "version": s.get("version"),
        "repository": (s.get("repository") or {}).get("url"), "published_at": m.get("publishedAt"),
        "namespace": name.split("/")[0],
        "n_packages": len(s.get("packages") or []), "n_remotes": len(s.get("remotes") or []),
        "stdio_keyless": bool(keyless), "remote_open": bool(rem),
        "provider_shutdown": bool(shut) and not rem,
        "packages_raw": s.get("packages") or [], "remotes_raw": s.get("remotes") or [],
        "pick_package": keyless[0] if keyless else None,
        "pick_remote": {"transport": rem[0]["type"], "url": rem[0]["url"]} if rem else None,
    })

os.makedirs(outdir, exist_ok=True)
with open(os.path.join(outdir, "servers.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

ns = collections.Counter(r["namespace"] for r in rows)
summary = {
    "raw_entries": entries, "latest_active_servers": len(rows), "namespaces": len(ns),
    "top_namespaces": ns.most_common(10),
    "with_github_repo": sum("github.com" in (r["repository"] or "") for r in rows),
    "with_any_package": sum(r["n_packages"] > 0 for r in rows),
    "with_any_remote": sum(r["n_remotes"] > 0 for r in rows),
    "frame_stdio_keyless": sum(r["stdio_keyless"] for r in rows),
    "frame_stdio_keyless_by_runtime": dict(collections.Counter(r["pick_package"]["runtime"] for r in rows if r["stdio_keyless"])),
    "frame_remote_open": sum(r["remote_open"] for r in rows),
    "provider_shutdown_remote_only": sum(r["provider_shutdown"] for r in rows),
    "provider_shutdown_any_remote": sum(any(is_shutdown_host(x.get("url") or "") for x in r["remotes_raw"]) for r in rows),
    "provider_shutdown_not_self_hostable": sum(r["provider_shutdown"] and not r["stdio_keyless"] for r in rows),
    "frame_either": sum(r["stdio_keyless"] or r["remote_open"] for r in rows),
    "frame_neither": sum(not (r["stdio_keyless"] or r["remote_open"]) for r in rows),
}
json.dump(summary, open(os.path.join(outdir, "summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))

rng = random.Random(0)
b = rng.sample([r for r in rows if r["stdio_keyless"]], 300)
rng = random.Random(0)
c = rng.sample([r for r in rows if r["remote_open"]], 300)
with open(os.path.join(runs, "targets_b.jsonl"), "w") as f:
    for r in b:
        p = r["pick_package"]
        f.write(json.dumps({"id": "b/" + r["name"], "cls": "b_stdio_keyless", "kind": "stdio", "registry_name": r["name"],
                            "runtime": p["runtime"], "identifier": p["identifier"], "version": p["version"],
                            "args": p["args"], "env": p["env"]}) + "\n")
with open(os.path.join(runs, "targets_c.jsonl"), "w") as f:
    for r in c:
        f.write(json.dumps({"id": "c/" + r["name"], "cls": "c_remote_open", "kind": "remote", "registry_name": r["name"],
                            "transport": r["pick_remote"]["transport"], "url": r["pick_remote"]["url"]}) + "\n")
print("samples written: b", len(b), "c", len(c))
