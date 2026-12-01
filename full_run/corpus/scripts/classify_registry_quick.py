import json, glob, sys, collections
d = sys.argv[1]
latest = {}
total = 0
for f in sorted(glob.glob(d + "/page*.json")):
    for e in json.load(open(f)).get("servers", []):
        total += 1
        m = e.get("_meta", {}).get("io.modelcontextprotocol.registry/official", {})
        s = e["server"]
        if m.get("status") != "active" or not m.get("isLatest"): continue
        latest[s["name"]] = s
def req_secret_env(p):
    ev = p.get("environmentVariables") or []
    return [v for v in ev if v.get("isRequired") and (v.get("isSecret") or "KEY" in v.get("name","").upper() or "TOKEN" in v.get("name","").upper() or "SECRET" in v.get("name","").upper() or "PASSWORD" in v.get("name","").upper())]
def req_args(p):
    a = (p.get("packageArguments") or []) + (p.get("runtimeArguments") or [])
    return [x for x in a if x.get("isRequired") and not x.get("default") and not x.get("value")]
c = collections.Counter(); rt = collections.Counter(); gh = 0
for name, s in latest.items():
    pk = s.get("packages") or []; rm = s.get("remotes") or []
    repo = (s.get("repository") or {}).get("url","")
    if "github.com" in repo: gh += 1
    keyless_pkg = [p for p in pk if (p.get("transport") or {}).get("type") == "stdio" and not req_secret_env(p) and p.get("registryType") in ("npm","pypi","oci")]
    for p in pk: rt[p.get("registryType")] += 1
    open_remote = [r for r in rm if not any(h.get("isRequired") for h in (r.get("headers") or [])) and "{" not in r.get("url","")]
    cls = []
    if keyless_pkg: cls.append("pkg_keyless")
    if keyless_pkg and not any(req_args(p) for p in keyless_pkg): cls.append("pkg_keyless_noargs")
    if pk and not keyless_pkg: cls.append("pkg_needs_secret")
    if open_remote: cls.append("remote_no_declared_auth")
    if rm and not open_remote: cls.append("remote_declared_auth")
    if not pk and not rm: cls.append("no_install_info")
    if keyless_pkg or open_remote: cls.append("ANY_candidate")
    for x in cls: c[x] += 1
print("entries", total, "latest active servers", len(latest), "with github repo", gh)
for k, v in sorted(c.items()): print(f"  {k}: {v} ({v/len(latest):.1%})")
print("package types", dict(rt))
