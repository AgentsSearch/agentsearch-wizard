"""Top-level listing for March repos with no package manifest at the root (GitHub contents API,
unauthenticated, under the 60 per hour limit). Adds 'root_listing' and a docs-only flag to mapping.json."""
import json, sys, time, urllib.request, urllib.error
path = sys.argv[1]
rows = json.load(open(path))
CODE = (".py", ".ts", ".js", ".mjs", ".go", ".rs", ".java", ".cs")
CODEDIRS = {"src", "server", "app", "lib", "cmd", "packages", "mcp", "mcp-server", "api"}
for r in rows:
    if r["files"]["package.json"] == 200 or r["files"]["pyproject.toml"] == 200:
        continue
    req = urllib.request.Request(f"https://api.github.com/repos/{r['repo']}/contents/", headers={"User-Agent": "mcp-discovery/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            names = [x["name"] for x in json.load(resp)]
    except urllib.error.HTTPError as e:
        names = None
        r["root_listing_error"] = e.code
    r["root_listing"] = names
    if names is not None:
        r["has_code_at_root"] = any(n.endswith(CODE) for n in names) or any(n.lower() in CODEDIRS for n in names)
    time.sleep(1.0)
json.dump(rows, open(path, "w"), indent=1)
miss = [r for r in rows if "root_listing" in r]
print(len(miss), "checked;", sum(1 for r in miss if r.get("has_code_at_root") is False), "docs or metadata only;",
      sum(1 for r in miss if r.get("has_code_at_root")), "have code;", sum(1 for r in miss if r.get("root_listing") is None), "errors")
for r in miss:
    if r.get("has_code_at_root"): print("  code:", r["name"], r["root_listing"][:12])
