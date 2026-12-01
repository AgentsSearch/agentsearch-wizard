"""Map the 65 March servers with github.com sources to something we can self-host.

For each repo: fetch package.json, pyproject.toml, Dockerfile and smithery.yaml from the
default branch (raw.githubusercontent.com, unauthenticated), then check whether the
package name is published on npm or PyPI. Writes march_github/mapping.json.
Usage: python3 -I map_march_github.py CORPUS_JSON OUT_DIR
"""
import json, os, re, sys, time, urllib.request, urllib.error, tomllib

UA = {"User-Agent": "mcp-discovery/0.1"}
corpus, out = sys.argv[1], sys.argv[2]
raw = os.path.join(out, "raw")

def get(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""
    except Exception as e:
        return None, str(e).encode()

agents = [a for a in json.load(open(corpus)) if "github.com" in (a.get("source_url") or "")]
rows = []
for a in agents:
    m = re.match(r"https?://github\.com/([^/]+)/([^/#?]+)", a["source_url"])
    owner, repo = m.group(1), m.group(2).removesuffix(".git")
    d = os.path.join(raw, f"{owner}__{repo}")
    os.makedirs(d, exist_ok=True)
    files = {}
    for fn in ("package.json", "pyproject.toml", "Dockerfile", "smithery.yaml"):
        st, body = get(f"https://raw.githubusercontent.com/{owner}/{repo}/HEAD/{fn}")
        files[fn] = st
        if st == 200:
            open(os.path.join(d, fn), "wb").write(body)
        time.sleep(0.3)
    row = {"name": a["name"], "repo": f"{owner}/{repo}", "files": files, "remotes": a.get("remotes", [])}
    pkg = None
    if files["package.json"] == 200:
        try:
            pj = json.load(open(os.path.join(d, "package.json")))
            deps = {**pj.get("dependencies", {}), **pj.get("devDependencies", {})}
            row["npm_name"] = pj.get("name")
            row["npm_has_bin"] = bool(pj.get("bin"))
            row["npm_uses_mcp_sdk"] = any("modelcontextprotocol" in k or k in ("fastmcp", "mcp-framework") for k in deps)
            row["npm_private"] = bool(pj.get("private"))
            row["npm_workspaces"] = bool(pj.get("workspaces"))
            if pj.get("name") and not pj.get("private"):
                st, body = get("https://registry.npmjs.org/" + pj["name"].replace("/", "%2f"))
                row["npm_published"] = st == 200
                if st == 200:
                    meta = json.loads(body)
                    row["npm_latest"] = meta.get("dist-tags", {}).get("latest")
                time.sleep(0.3)
        except Exception as e:
            row["npm_error"] = str(e)[:200]
    if files["pyproject.toml"] == 200:
        try:
            pp = tomllib.load(open(os.path.join(d, "pyproject.toml"), "rb"))
            proj = pp.get("project", {})
            row["py_name"] = proj.get("name")
            row["py_scripts"] = list((proj.get("scripts") or {}).keys())
            row["py_uses_mcp"] = any(re.match(r"(mcp|fastmcp)\b", x) for x in proj.get("dependencies", []))
            if proj.get("name"):
                st, body = get(f"https://pypi.org/pypi/{proj['name']}/json")
                row["py_published"] = st == 200
                if st == 200:
                    row["py_latest"] = json.loads(body)["info"]["version"]
                time.sleep(0.3)
        except Exception as e:
            row["py_error"] = str(e)[:200]
    # Decide.
    if row.get("npm_published") and row.get("npm_has_bin") and row.get("npm_uses_mcp_sdk"):
        row["selfhost"] = {"runtime": "npm", "identifier": row["npm_name"], "version": row.get("npm_latest")}
    elif row.get("py_published") and row.get("py_scripts") and row.get("py_uses_mcp"):
        row["selfhost"] = {"runtime": "pypi", "identifier": row["py_name"], "version": row.get("py_latest")}
    else:
        why = []
        if files["package.json"] != 200 and files["pyproject.toml"] != 200:
            why.append("no package.json or pyproject.toml at repo root")
        if files["package.json"] == 200:
            if row.get("npm_private") or row.get("npm_workspaces"):
                why.append("npm monorepo or private root package")
            elif not row.get("npm_published"):
                why.append("npm package not published")
            elif not row.get("npm_has_bin"):
                why.append("npm package has no bin entry")
            elif not row.get("npm_uses_mcp_sdk"):
                why.append("npm package does not depend on an MCP SDK")
        if files["pyproject.toml"] == 200:
            if not row.get("py_published"):
                why.append("PyPI package not published")
            elif not row.get("py_scripts"):
                why.append("PyPI package has no console script")
            elif not row.get("py_uses_mcp"):
                why.append("PyPI package does not depend on mcp")
        if files["Dockerfile"] == 200:
            why.append("has a root Dockerfile (buildable from source later)")
        row["selfhost"] = None
        row["why_not"] = why
    rows.append(row)
    print(row["name"], "->", row["selfhost"] or row["why_not"], flush=True)
json.dump(rows, open(os.path.join(out, "mapping.json"), "w"), indent=1)
