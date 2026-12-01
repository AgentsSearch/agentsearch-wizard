"""Summarise discovery results. Usage (from sandbox/): .venv/bin/python -I make_report.py
Writes runs/summary.json and prints the markdown tables used in REPORT.md.

Stdio failures are re-classified from their saved stderr with the current classify_stderr()
in discover.py, so rows written by an earlier version of the client get the same classes.
"usable" means the server answered tools/list with at least one tool."""
import collections
import importlib.util
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "..", "corpus", "registry_2026-11-29")
_spec = importlib.util.spec_from_file_location("discover", os.path.join(HERE, "discover.py"))
discover = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(discover)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def load(path):
    path = os.path.join(HERE, path)
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def final(f):
    """Main results, then later passes (reruns after client fixes, OOM retries) replace rows by id."""
    rows = {r["id"]: r for r in load(f"runs/results_{f}.jsonl")}
    for suffix, flag in (("rerun", "rerun"), ("oomretry", "oom_retry")):
        for r in load(f"runs/results_{f}_{suffix}.jsonl"):
            r[flag] = True
            rows[r["id"]] = r
    for r in rows.values():
        if not r["ok"] and r["kind"] == "stdio" and r.get("error_class") not in ("timeout", "skipped_large_image"):
            r["error_class_raw"] = r.get("error_class")
            if r.get("stderr_tail") or r.get("exit_code") in (132, 137):
                new = discover.classify_stderr(r.get("stderr_tail") or "", r.get("exit_code"), r.get("error_class") == "oom")
                if new != "crashed":
                    r["error_class"] = new
                elif r.get("error_class") != "protocol_error":
                    r["error_class"] = "crashed"
            if r["error_class"] == "protocol_error" and r.get("exit_code") in (0, None) and not (r.get("stderr_tail") or "").strip():
                r["error_class"] = "exited_without_handshake"
        r["usable"] = bool(r["ok"] and r.get("tools"))
    return list(rows.values())


def rt_of(r):
    c = r.get("cmd") or []
    return "npm" if c[:1] == ["npx"] else "pypi" if c[:1] == ["uvx"] else "oci"


def pct(x):
    return f"{x:.1%}"


out = {}
classes = [("a_remote", "a", "March GitHub servers, their own remote URL"),
           ("a_selfhost", "a", "March GitHub servers, self-hosted from a published package"),
           ("b_stdio_keyless", "b", "Registry sample: stdio package, no required secret"),
           ("c_remote_open", "c", "Registry sample: remote, no declared auth"),
           ("s_route_a", "s", "March Smithery servers, vendor's own URL"),
           ("s_route_b", "s", "March Smithery servers, self-hosted")]
print("| Class | Servers | Usable (1+ tools) | Rate | Wilson 95% CI |\n|---|---|---|---|---|")
for name, f, label in classes:
    rows = [r for r in final(f) if r["cls"] == name]
    k, n = sum(r["usable"] for r in rows), len(rows)
    p, lo, hi = wilson(k, n)
    causes = collections.Counter(r["error_class"] for r in rows if not r["ok"])
    ok_rows = [r for r in rows if r["usable"]]
    ntools = sorted(len(r.get("tools") or []) for r in ok_rows)
    secs = sorted(r.get("seconds") or 0 for r in ok_rows)
    out[name] = {"label": label, "n": n, "usable": k, "rate": p, "ci": [lo, hi],
                 "answered_zero_tools": sum(1 for r in rows if r["ok"] and not r.get("tools")),
                 "causes": dict(causes.most_common()),
                 "median_tools": ntools[len(ntools) // 2] if ntools else None,
                 "median_seconds_usable": secs[len(secs) // 2] if secs else None,
                 "retried_exe": sum(1 for r in rows if r.get("retried_with_exe")),
                 "retried_exe_ok": sum(1 for r in rows if r.get("retried_with_exe") and r["usable"]),
                 "retried_mcp_v1": sum(1 for r in rows if r.get("retried_with_mcp_v1")),
                 "retried_mcp_v1_ok": sum(1 for r in rows if r.get("retried_with_mcp_v1") and r["usable"]),
                 "oom_retried": sum(1 for r in rows if r.get("oom_retry")),
                 "oom_retried_ok": sum(1 for r in rows if r.get("oom_retry") and r["usable"]),
                 "remote_fallbacks_ok": sum(1 for r in rows if len(r.get("tries") or []) > 1 and r["usable"])}
    if f in ("a", "b", "s") and name.endswith(("selfhost", "keyless", "route_b")):
        out[name]["by_runtime"] = {rt: [sum(1 for r in rows if rt_of(r) == rt and r["usable"]),
                                        sum(1 for r in rows if rt_of(r) == rt)] for rt in ("npm", "pypi", "oci")}
    if n:
        print(f"| {label} | {n} | {k} | {pct(p)} | {pct(lo)} to {pct(hi)} |")
print()
for name, v in out.items():
    if v["n"]:
        print(f"- **{v['label']}** failures: " + ", ".join(f"{k} {c}" for k, c in v["causes"].items()))
print()

# March GitHub servers: either route.
a = final("a")
names = {r["registry_name"] for r in a}
either = {r["registry_name"] for r in a if r["usable"]}
out["march_github_either"] = {"servers": 65, "with_a_target": len(names), "usable_either_route": len(either)}
print(f"March GitHub servers usable by either route today: {len(either)} of 65")

# March Smithery servers.
rec = json.load(open(os.path.join(HERE, "..", "corpus", "march_smithery", "recovery.json")))
s = {r["id"]: r for r in final("s")}
srows = []
for r in rec:
    q = r["smithery_qualified_name"]
    ra, rb = s.get("s/a/" + q), s.get("s/b/" + q)
    srows.append({"server": q, "march_auth": r["auth_tier_march"],
                  "route_a": None if ra is None else ("usable" if ra["usable"] else ra["error_class"]),
                  "route_b": None if rb is None else ("usable" if rb["usable"] else rb["error_class"]),
                  "route_b_package": (r.get("route_b") or {}).get("identifier")})
rec_ok = sum(1 for x in srows if "usable" in (x["route_a"], x["route_b"]))
out["march_smithery"] = {"servers": len(srows), "recovered": rec_ok,
                         "route_a_tried": sum(x["route_a"] is not None for x in srows),
                         "route_a_usable": sum(x["route_a"] == "usable" for x in srows),
                         "route_b_tried": sum(x["route_b"] is not None for x in srows),
                         "route_b_usable": sum(x["route_b"] == "usable" for x in srows),
                         "rows": srows}
print(f"March Smithery servers recovered by either route: {rec_ok} of {len(srows)}")
print("| Smithery server | March auth | Vendor URL | Self-hosted (package) |\n|---|---|---|---|")
for x in srows:
    if x["route_a"] or x["route_b"]:
        print(f"| {x['server']} | {x['march_auth']} | {x['route_a'] or 'none found'} | "
              f"{(x['route_b'] or 'none found')}{' (' + x['route_b_package'] + ')' if x['route_b_package'] else ''} |")
print()

# Projection onto the full registry.
summ = json.load(open(os.path.join(CORPUS, "summary.json")))
servers = [json.loads(l) for l in open(os.path.join(CORPUS, "servers.jsonl"))]
n_stdio = sum(x["stdio_keyless"] for x in servers)
n_remote_only = sum(x["remote_open"] and not x["stdio_keyless"] for x in servers)
pb, pc = out["b_stdio_keyless"], out["c_remote_open"]
st = [n_stdio * pb["rate"], n_stdio * pb["ci"][0], n_stdio * pb["ci"][1]]
ro = [n_remote_only * pc["rate"], n_remote_only * pc["ci"][0], n_remote_only * pc["ci"][1]]
tot = [st[i] + ro[i] for i in range(3)]
out["projection"] = {"stdio_keyless_frame": n_stdio, "stdio_usable_est": st,
                     "remote_only_frame": n_remote_only, "remote_only_usable_est": ro, "total_usable_est": tot}
out["registry"] = summ
print("| Frame | Servers in registry | Usable (estimate) | 95% range |\n|---|---|---|---|")
print(f"| Stdio package, no required secret | {n_stdio:,} | {st[0]:,.0f} | {st[1]:,.0f} to {st[2]:,.0f} |")
print(f"| Remote only, no declared auth (Smithery-hosted excluded) | {n_remote_only:,} | {ro[0]:,.0f} | {ro[1]:,.0f} to {ro[2]:,.0f} |")
print(f"| Total | {n_stdio + n_remote_only:,} | {tot[0]:,.0f} | {tot[1]:,.0f} to {tot[2]:,.0f} |")
print(f"\nSmithery-hosted remotes marked provider_shutdown (not contacted): {summ['provider_shutdown_any_remote']} servers, "
      f"{summ['provider_shutdown_remote_only']} with no other remote, {summ['provider_shutdown_not_self_hostable']} with no keyless package either.")

# Mass publishers: namespaces with 50 or more servers hold a large share of each frame.
ns_all = collections.Counter(x["namespace"] for x in servers)
big = {k for k, v in ns_all.items() if v >= 50}
out["mass_publishers"] = {"namespaces_ge50": len(big), "servers_in_them": sum(ns_all[k] for k in big),
                          "top": ns_all.most_common(8)}
print(f"\nNamespaces with 50+ servers: {len(big)}, holding {sum(ns_all[k] for k in big):,} of {len(servers):,} servers.")
print("| Sample | Mass-publisher servers usable | Other servers usable |\n|---|---|---|")
cap = {}
for name, frame in (("b_stdio_keyless", "stdio_keyless"), ("c_remote_open", "remote_open")):
    rows = [r for r in final(name[0]) if r["cls"] == name]
    bg = [r for r in rows if (r.get("registry_name") or "").split("/")[0] in big]
    ot = [r for r in rows if (r.get("registry_name") or "").split("/")[0] not in big]
    pb_, lb, hb = wilson(sum(r["usable"] for r in bg), len(bg))
    po, lo_, ho = wilson(sum(r["usable"] for r in ot), len(ot))
    print(f"| {name} | {sum(r['usable'] for r in bg)} of {len(bg)} ({pct(pb_) if bg else 'n/a'}) | "
          f"{sum(r['usable'] for r in ot)} of {len(ot)} ({pct(po)}, CI {pct(lo_)} to {pct(ho)}) |")
    # One server per namespace, outside mass publishers.
    n_ns = len({x["namespace"] for x in servers if x[frame] and x["namespace"] not in big
                and (frame == "stdio_keyless" or not x["stdio_keyless"])})
    cap[name] = {"namespaces": n_ns, "usable_est": [n_ns * po, n_ns * lo_, n_ns * ho],
                 "big_rate": pb_ if bg else None, "other_rate": po, "other_ci": [lo_, ho], "n_big": len(bg), "n_other": len(ot)}
out["one_per_namespace_projection"] = cap
t = [cap["b_stdio_keyless"]["usable_est"][i] + cap["c_remote_open"]["usable_est"][i] for i in range(3)]
print(f"\nOne server per namespace, mass publishers excluded: stdio {cap['b_stdio_keyless']['namespaces']:,} namespaces "
      f"(about {cap['b_stdio_keyless']['usable_est'][0]:,.0f} usable), remote-only {cap['c_remote_open']['namespaces']:,} "
      f"(about {cap['c_remote_open']['usable_est'][0]:,.0f} usable), total about {t[0]:,.0f} ({t[1]:,.0f} to {t[2]:,.0f}).")

for name in ("b_stdio_keyless", "c_remote_open"):
    f = name[0]
    ok = [r for r in final(f) if r["cls"] == name and r["usable"]]
    ns = collections.Counter((r.get("registry_name") or "").split("/")[0] for r in ok)
    out[name]["usable_namespaces"] = len(ns)
    out[name]["usable_top_namespaces"] = ns.most_common(5)
json.dump(out, open(os.path.join(HERE, "runs", "summary.json"), "w"), indent=1)
print()
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("causes", "rows")} for k, v in out.items()
                  if k not in ("registry", "projection", "march_smithery")}, indent=1))
