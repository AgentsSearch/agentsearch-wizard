"""Recovery routes for the 24 March Smithery servers, whose run.tools proxy shut down on 31 October 2026.

Route a: the vendor's own MCP URL, if the registry or the March data lists one.
Route b: self-hosting in Docker from a GitHub source (via a published npm or PyPI package).
Smithery's site and API are never contacted. Only the registry crawl, the March data,
GitHub raw files and the npm and PyPI registries are read.

Usage (from corpus/):
    python3 -I scripts/march_smithery_recover.py ../repos/agentsearch-wizard/mcp_ai_agents.json \
        registry_2026-11-29/servers.jsonl march_smithery ../sandbox/runs/targets_s.jsonl
"""
import json
import os
import re
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request

corpus, servers_path, outdir, targets_path = sys.argv[1:5]
UA = {"User-Agent": "mcp-discovery/0.1"}
SHUTDOWN = ("run.tools", "server.smithery.ai")


def shut(url):
    h = (urllib.parse.urlparse(url).hostname or "").lower()
    return any(h == x or h.endswith("." + x) for x in SHUTDOWN)


def get(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""
    except Exception as e:  # noqa: BLE001
        return None, str(e).encode()


def norm(x):
    return re.sub(r"[^a-z0-9]", "", (x or "").lower())


agents = [a for a in json.load(open(corpus)) if a["source"] == "smithery"]
servers = [json.loads(l) for l in open(servers_path)]
os.makedirs(os.path.join(outdir, "raw"), exist_ok=True)
rows, targets = [], []
for a in agents:
    m = re.match(r"https://smithery\.ai/servers/(.+)$", a["source_url"])
    qual = m.group(1)
    owner, name = (qual.split("/", 1) if "/" in qual else (None, qual))
    row = {"march_name": a["name"], "smithery_qualified_name": qual, "auth_tier_march": a.get("smithery_config"),
           "march_remote": [r.get("url") for r in a.get("remotes", [])]}
    cands = []
    for s in servers:
        repo = (s.get("repository") or "").lower().rstrip("/").removesuffix(".git")
        last = s["name"].split("/")[-1]
        labels = set(re.split(r"[.\-]", s["namespace"].lower()))
        why = None
        if owner and repo.endswith(f"github.com/{owner.lower()}/{name.lower()}"):
            why = "repository url matches owner/name"
        elif owner and s["name"].lower() in (f"io.github.{owner.lower()}/{name.lower()}",
                                             f"ai.smithery/{owner.lower()}-{name.lower()}"):
            why = "registry name matches owner/name"
        elif owner and norm(last) == norm(name) and norm(owner) in norm(s["namespace"]):
            why = "namespace contains owner and name matches"
        elif not owner and name.lower() in labels and s["namespace"] != "ai.smithery":
            why = "vendor namespace matches single-word Smithery name"
        elif not owner and s["name"].lower() == f"ai.smithery/{name.lower()}":
            why = "registry name matches ai.smithery/name"
        if why:
            cands.append({"registry_name": s["name"], "why": why, "repository": s.get("repository"),
                          "remote_open": s["remote_open"], "pick_remote": s["pick_remote"],
                          "stdio_keyless": s["stdio_keyless"], "pick_package": s["pick_package"],
                          "shutdown_remotes": [r.get("url") for r in s.get("remotes_raw", []) if shut(r.get("url") or "")]})
    row["registry_candidates"] = cands
    # Route a: a vendor remote that is not on a shutdown host.
    ra = [c for c in cands if c["remote_open"] and c["pick_remote"] and not shut(c["pick_remote"]["url"])]
    row["route_a"] = ra[0]["pick_remote"] | {"from": ra[0]["registry_name"]} if ra else None
    if ra:
        targets.append({"id": "s/a/" + qual, "cls": "s_route_a", "kind": "remote", "registry_name": ra[0]["registry_name"],
                        "transport": ra[0]["pick_remote"]["transport"], "url": ra[0]["pick_remote"]["url"]})
    # Route b: a keyless package from the registry, or from the GitHub repo's manifest.
    rb = None
    pk = [c for c in cands if c["stdio_keyless"] and c["pick_package"]]
    if pk:
        rb = pk[0]["pick_package"] | {"from": "registry package of " + pk[0]["registry_name"]}
    else:
        repos = sorted({c["repository"] for c in cands if c.get("repository") and "github.com" in c["repository"]})
        row["github_repos"] = repos
        for repo in repos:
            mm = re.match(r"https?://github\.com/([^/]+)/([^/#?]+)", repo)
            if not mm:
                continue
            o, r_ = mm.group(1), mm.group(2).removesuffix(".git")
            for fn in ("package.json", "pyproject.toml"):
                st, body = get(f"https://raw.githubusercontent.com/{o}/{r_}/HEAD/{fn}")
                time.sleep(0.3)
                if st != 200:
                    continue
                open(os.path.join(outdir, "raw", f"{o}__{r_}__{fn}"), "wb").write(body)
                try:
                    if fn == "package.json":
                        pj = json.loads(body)
                        if pj.get("name") and not pj.get("private") and pj.get("bin"):
                            st2, b2 = get("https://registry.npmjs.org/" + pj["name"].replace("/", "%2f"))
                            if st2 == 200:
                                rb = {"runtime": "npm", "identifier": pj["name"],
                                      "version": json.loads(b2).get("dist-tags", {}).get("latest"),
                                      "env": {}, "args": [], "from": f"package.json in {o}/{r_}"}
                    else:
                        pp = tomllib.loads(body.decode())
                        proj = pp.get("project", {})
                        if proj.get("name") and proj.get("scripts"):
                            st2, b2 = get(f"https://pypi.org/pypi/{proj['name']}/json")
                            if st2 == 200:
                                rb = {"runtime": "pypi", "identifier": proj["name"],
                                      "version": json.loads(b2)["info"]["version"],
                                      "env": {}, "args": [], "from": f"pyproject.toml in {o}/{r_}"}
                except Exception as e:  # noqa: BLE001
                    row.setdefault("errors", []).append(f"{fn}: {e}"[:200])
                if rb:
                    break
            if rb:
                break
    row["route_b"] = rb
    if rb and a.get("smithery_config") == "required":
        row["route_b_note"] = "March config marks an upstream key as required; run without it, so failure is expected"
    if rb:
        targets.append({"id": "s/b/" + qual, "cls": "s_route_b", "kind": "stdio", "registry_name": qual,
                        "runtime": rb["runtime"], "identifier": rb["identifier"], "version": rb.get("version"),
                        "args": rb.get("args", []), "env": rb.get("env", {})})
    rows.append(row)
    print(qual, "| cands", len(cands), "| a:", bool(row["route_a"]), "| b:", (rb or {}).get("identifier"), flush=True)
json.dump(rows, open(os.path.join(outdir, "recovery.json"), "w"), indent=1)
with open(targets_path, "w") as f:
    for t in targets:
        f.write(json.dumps(t) + "\n")
print(len(targets), "targets written")
