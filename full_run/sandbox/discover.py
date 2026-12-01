"""MCP discovery sweep: initialize + tools/list only. Never calls tools/call.

Usage (from sandbox/):
    .venv/bin/python -I discover.py TARGETS.jsonl OUT.jsonl [--stdio-par 2] [--remote-par 2]

Each target line is a JSON object with:
    id, cls, kind ("stdio" or "remote")
    stdio:  runtime ("npm" | "pypi" | "oci"), identifier, version, args (list), env (dict, non-secret only)
    remote: transport ("streamable-http" | "sse"), url

Stdio servers run in a hardened container (see docker_args). No host secrets or
host environment reach the container: docker gets only the -e values listed in
the target, which are non-secret defaults declared in the registry.
Results are appended to OUT.jsonl; ids already in OUT.jsonl are skipped (resumable).
"""
import argparse
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import uuid

import anyio
import httpx2
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

UA = "mcp-discovery/0.1"
CLIENT_INFO = types.Implementation(name="mcp-discovery", version="0.1")
NODE_IMAGE = "mcpsandbox/node:1"
PY_IMAGE = "mcpsandbox/python:1"
MEM = os.environ.get("SB_MEM", "448m")
STDIO_TIMEOUT = 120
REMOTE_TIMEOUT = 20
MIN_FREE_GB = 6.0
MAX_OCI_BYTES = 1.5e9
HERE = os.path.dirname(os.path.abspath(__file__))
# Smithery's hosted proxy shut down on 31 October 2026. Never connect to these hosts.
SHUTDOWN_HOSTS = ("run.tools", "server.smithery.ai")


def is_shutdown_host(url):
    h = (urllib.parse.urlparse(url).hostname or "").lower()
    return any(h == x or h.endswith("." + x) for x in SHUTDOWN_HOSTS)


def free_gb():
    return shutil.disk_usage("/System/Volumes/Data").free / 1e9


def docker_args(name, image, cmd, env, user=None):
    a = ["run", "-i", "--name", name, "--label", "mcpsandbox=1",
         "--memory", MEM, "--memory-swap", MEM, "--cpus", "1", "--pids-limit", "256",
         "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--log-driver", "none"]
    if user:
        a += ["--user", user] + (["-e", "HOME=/tmp"] if user.startswith("65534") else [])
    for k, v in (env or {}).items():
        a += ["-e", f"{k}={v}"]
    return a + [image] + cmd


def stdio_command(t, from_exe=None, pin_mcp_v1=False):
    rt, ident, ver = t["runtime"], t["identifier"], t.get("version")
    args = t.get("args") or []
    extra = ["--with", "mcp<2"] if pin_mcp_v1 else []
    if rt == "npm":
        spec = f"{ident}@{ver}" if ver else ident
        return NODE_IMAGE, ["npx", "-y", spec] + args, None
    if rt == "pypi":
        spec = f"{ident}=={ver}" if ver else ident
        if from_exe:
            return PY_IMAGE, ["uvx"] + extra + ["--from", spec, from_exe] + args, None
        return PY_IMAGE, ["uvx"] + extra + [spec] + args, None
    if rt == "oci":
        img = ident if (":" in ident.split("/")[-1] or "@" in ident or not ver) else f"{ident}:{ver}"
        return img, args, "65534:65534"
    raise ValueError(rt)


def classify_stderr(err, exit_code, oom):
    e = err.lower()
    if oom or exit_code == 137:
        return "oom"
    if exit_code == 132:
        return "binary_incompatible"
    if re.search(r"help: `[^`]+` \(v[0-9.]+\) was included because", e):
        return "install_failed"
    if "this is mcp 2.x" in e or "no module named 'mcp.server.fastmcp'" in e or \
            re.search(r"'server' object has no attribute '(list_tools|call_tool|list_resources|list_prompts|read_resource)'", e) or \
            re.search(r"cannot import name '[a-z_]+' from 'mcp(\.[a-z_.]+)?'", e):
        return "sdk_v2_break"
    if re.search(r"glibc_[0-9.]+' not found|glibcxx_[0-9.]+' not found|exec format error", e):
        return "binary_incompatible"
    if re.search(r": 1: import: not found|syntax error: \"\(\" unexpected", e):
        return "broken_package"
    if re.search(r"needs an optional dependency|pip install \"[a-z0-9_\-]+\[", e):
        return "missing_extra"
    if "could not determine executable to run" in e:
        return "entrypoint_unknown"
    if re.search(r"(mkdir|open|cannot create|eacces).{0,80}permission denied|permission denied.{0,40}(mkdir|/data|/app)|"
                 r"exec .{0,160}: permission denied|eacces", e):
        return "permission_denied_nonroot"
    if re.search(r"econnrefused (127\.0\.0\.1|::1|localhost)|connection refused.{0,40}(5432|6379|27017|3306)", e):
        return "needs_local_service"
    if re.search(r"npm (err|error)|e404|etarget|no matching version|404 not found|"
                 r"no solution found|failed to (download|build|resolve|fetch)|"
                 r"because .* was not found in the package registry|not found in the package registry|"
                 r"executable .* was not found|could not find|manifest unknown|pull access denied|"
                 r"repository does not exist|requires-python|error: .*distribution", e):
        return "install_failed"
    if re.search(r"(api[_ ]?keys?|token|credential|secret|unauthori[sz]ed|authentication|password).{0,60}"
                 r"(required|missing|not set|must be|is not|not found|not configured|configured|environment variable)|"
                 r"(missing|set|provide|no) .{0,40}(api[_ ]?keys?|token|credentials)", e):
        return "needs_secret"
    if re.search(r"no (config|configuration)[^\n]{0,40}(found|in)|create one first|config file .{0,30}(not found|missing)|"
                 r"missing required configuration|missing command|should be specified|pass --[a-z]|"
                 r"\b[a-z][a-z0-9_]{2,}\b (env var |environment variable )?is required|"
                 r"\b[a-z][a-z0-9_]{3,}_(url|path|dir|repo|vault|policy|host)\b[^\n]{0,40}(not set|required|set it)|"
                 r"(^|\n)\s*set [a-z][a-z0-9_]{3,} to |is not set\. point it|run it from inside a clone", e):
        return "needs_config"
    if re.search(r"needs uv\. install|`docker` executable was not found|esp-idf not found|"
                 r"(install|requires) docker desktop", e):
        return "needs_host_tool"
    return "crashed"


def pick_executable(err):
    """uvx lists the package's executables when none matches its name. Prefer one that looks like the server."""
    m = re.search(r"following executables? (?:are|is) (?:available|provided)[^\n]*\n((?:\s*-\s*\S+\s*\n?)+)", err)
    if not m:
        m = re.search(r"provides the following executables?:\s*\n((?:\s*-\s*\S+\s*\n?)+)", err)
    if not m:
        return None
    names = re.findall(r"-\s*`?([A-Za-z0-9_.\-]+)`?", m.group(1))
    for key in ("mcp", "server"):
        for n in names:
            if key in n.lower():
                return n
    return names[0] if names else None


def tool_record(tools):
    return [{"name": t.name, "description": (t.description or "")[:2000],
             "inputSchema": t.input_schema if hasattr(t, "input_schema") else getattr(t, "inputSchema", None)}
            for t in tools]


async def list_all_tools(session):
    tools, cursor = [], None
    for _ in range(20):
        params = types.PaginatedRequestParams(cursor=cursor) if cursor else None
        r = await session.list_tools(params=params)
        tools += list(r.tools)
        cursor = getattr(r, "next_cursor", None) or getattr(r, "nextCursor", None)
        if not cursor:
            break
    return tools


async def run_session(read, write):
    async with ClientSession(read, write, client_info=CLIENT_INFO) as s:
        init = await s.initialize()
        tools = await list_all_tools(s)
        info = getattr(init, "server_info", None) or getattr(init, "serverInfo", None)
        pv = getattr(init, "protocol_version", None) or getattr(init, "protocolVersion", None)
        return {"server_info": {"name": getattr(info, "name", None), "version": getattr(info, "version", None)},
                "protocol_version": pv, "tools": tool_record(tools)}


def docker(*a, timeout=60):
    try:
        return subprocess.run(["docker", *a], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(["docker", *a], 124, "", f"docker {a[0]} timed out after {timeout}s")


async def discover_stdio(t, from_exe=None, pin_mcp_v1=False):
    image, cmd, user = stdio_command(t, from_exe, pin_mcp_v1)
    rec = {"image": image, "cmd": cmd}
    if t["runtime"] == "oci":
        m = await asyncio.to_thread(docker, "manifest", "inspect", "-v", image, timeout=60)
        size = None
        if m.returncode == 0:
            try:
                js = json.loads(m.stdout)
                js = js if isinstance(js, list) else [js]
                arm = [x for x in js if (x.get("Descriptor", {}).get("platform", {}) or {}).get("architecture") == "arm64"]
                pick = (arm or js)[0]
                layers = (pick.get("SchemaV2Manifest") or pick.get("OCIManifest") or {}).get("layers", [])
                size = sum(l.get("size", 0) for l in layers)
            except Exception:
                size = None
        rec["image_bytes"] = size
        if m.returncode != 0:
            return {**rec, "ok": False, "error_class": "install_failed", "error": m.stderr.strip()[-400:]}
        if size and size > MAX_OCI_BYTES:
            return {**rec, "ok": False, "error_class": "skipped_large_image", "error": f"{size} bytes"}
        pl = await asyncio.to_thread(docker, "pull", "-q", image, timeout=300)
        if pl.returncode != 0:
            return {**rec, "ok": False, "error_class": "install_failed", "error": pl.stderr.strip()[-400:]}
        iu = await asyncio.to_thread(docker, "image", "inspect", "-f", "{{.Config.User}}", image)
        img_user = iu.stdout.strip() if iu.returncode == 0 else ""
        if img_user and img_user.split(":")[0] not in ("0", "root"):
            user = img_user
        rec["run_user"] = user
    name = "mcpsb-" + uuid.uuid4().hex[:12]
    errf = tempfile.TemporaryFile(mode="w+")
    params = StdioServerParameters(command="docker", args=docker_args(name, image, cmd, t.get("env"), user))
    t0 = time.time()
    out = {**rec}
    try:
        with anyio.fail_after(STDIO_TIMEOUT):
            async with stdio_client(params, errlog=errf) as (r, w):
                res = await run_session(r, w)
        out.update(ok=True, error_class=None, **res)
    except TimeoutError:
        out.update(ok=False, error_class="timeout", error=f"no tools/list reply in {STDIO_TIMEOUT}s")
    except BaseException as ex:  # noqa: BLE001 (record everything, including ExceptionGroup)
        if isinstance(ex, (KeyboardInterrupt, SystemExit)):
            raise
        out.update(ok=False, error_class=None, error=f"{type(ex).__name__}: {ex}"[:400])
    out["seconds"] = round(time.time() - t0, 1)
    st = await asyncio.to_thread(docker, "inspect", "-f", "{{.State.ExitCode}} {{.State.OOMKilled}}", name)
    exit_code, oom = None, False
    if st.returncode == 0:
        p = st.stdout.split()
        exit_code, oom = int(p[0]), p[1] == "true"
    await asyncio.to_thread(docker, "rm", "-f", name)
    if t["runtime"] == "oci":
        await asyncio.to_thread(docker, "rmi", "-f", image, timeout=120)
    errf.seek(0)
    err = errf.read()
    errf.close()
    out["exit_code"] = exit_code
    out["stderr_tail"] = err[-1500:]
    if not out["ok"] and out["error_class"] is None:
        out["error_class"] = classify_stderr(err, exit_code, oom)
        if out["error_class"] == "crashed" and "connection closed" not in (out.get("error") or "").lower() \
                and exit_code in (None, 0):
            out["error_class"] = "protocol_error"
    # uvx: package installs but its executable has another name. Retry once with the first listed one.
    if not out["ok"] and t["runtime"] == "pypi" and not from_exe:
        exe = pick_executable(err)
        if exe:
            again = await discover_stdio(t, from_exe=exe, pin_mcp_v1=pin_mcp_v1)
            again["retried_with_exe"] = exe
            again["first_attempt"] = {k: out.get(k) for k in ("error_class", "error", "seconds")}
            return again
    # Python servers written for mcp 1.x break when uvx resolves mcp 2.x (unbounded "mcp>=1").
    if not out["ok"] and t["runtime"] == "pypi" and not pin_mcp_v1 and out["error_class"] == "sdk_v2_break":
        again = await discover_stdio(t, from_exe=from_exe, pin_mcp_v1=True)
        again["retried_with_mcp_v1"] = True
        again["first_attempt"] = {k: out.get(k) for k in ("error_class", "error", "seconds")}
        return again
    return out


def classify_remote_error(msg, statuses, www_auth):
    if www_auth or any(c in (401, 403) for c in statuses):
        return "auth_required"
    if 402 in statuses:
        return "payment_required"
    if any(c in (404, 405, 410) for c in statuses):
        return "http_not_found"
    if any(c >= 500 for c in statuses):
        return "http_server_error"
    if any(c == 429 for c in statuses):
        return "rate_limited"
    m = msg.lower()
    if re.search(r"\b401\b|\b403\b|unauthori[sz]ed|forbidden|invalid_token|www-authenticate|"
                 r"authentication required|missing (api )?key|api key", m):
        return "auth_required"
    if re.search(r"name or service not known|nodename nor servname|getaddrinfo|connecterror|"
                 r"connection refused|certificate|ssl|network is unreachable|all connection attempts failed", m):
        return "dns_connect"
    if "redirect to" in m and "not followed" in m:
        return "redirect_cross_origin"
    return "protocol_error"


def flatten(ex):
    if isinstance(ex, BaseExceptionGroup):
        return " | ".join(flatten(e) for e in ex.exceptions)
    return f"{type(ex).__name__}: {ex}"


def same_site(a, b):
    ha, hb = urllib.parse.urlparse(a).hostname or "", urllib.parse.urlparse(b).hostname or ""
    return ha.split(".")[-2:] == hb.split(".")[-2:]


async def _remote_once(url, transport):
    statuses, www_auth = [], []

    async def hook(resp):
        statuses.append(resp.status_code)
        if resp.headers.get("www-authenticate"):
            www_auth.append(resp.headers.get("www-authenticate")[:200])

    def factory(headers=None, timeout=None, auth=None):
        h = {"User-Agent": UA, **(headers or {})}
        return httpx2.AsyncClient(headers=h, timeout=httpx2.Timeout(REMOTE_TIMEOUT), auth=auth,
                                  event_hooks={"response": [hook]})

    out = {}
    try:
        with anyio.fail_after(REMOTE_TIMEOUT):
            if transport == "sse":
                async with sse_client(url, timeout=REMOTE_TIMEOUT, sse_read_timeout=REMOTE_TIMEOUT,
                                      httpx_client_factory=factory) as (r, w):
                    res = await run_session(r, w)
            else:
                async with factory() as hc:
                    async with streamable_http_client(url, http_client=hc) as streams:
                        res = await run_session(streams[0], streams[1])
        out.update(ok=True, error_class=None, **res)
    except TimeoutError:
        out.update(ok=False, error_class="timeout", error=f"no tools/list reply in {REMOTE_TIMEOUT}s")
    except BaseException as ex:  # noqa: BLE001
        if isinstance(ex, (KeyboardInterrupt, SystemExit)):
            raise
        msg = flatten(ex)[:600]
        out.update(ok=False, error_class=classify_remote_error(msg, statuses, www_auth), error=msg)
    out["http_statuses"] = statuses[:10]
    if www_auth:
        out["www_authenticate"] = www_auth[0]
    return out


async def discover_remote(t):
    t0 = time.time()
    url, transport = t["url"], t["transport"]
    if is_shutdown_host(url):
        return {"url": url, "transport": transport, "ok": False, "error_class": "provider_shutdown",
                "error": "Smithery hosted proxy shut down on 31 October 2026; not contacted", "seconds": 0.0}
    out = await _remote_once(url, transport)
    tries = [{"url": url, "transport": transport, "error_class": out.get("error_class")}]
    if not out["ok"]:
        err = out.get("error") or ""
        # Declared SSE but the server answers plain JSON: it speaks streamable HTTP.
        if transport == "sse" and "expected response with content type 'text/event-stream'" in err.lower():
            out = await _remote_once(url, "streamable-http")
            tries.append({"url": url, "transport": "streamable-http", "error_class": out.get("error_class")})
        else:
            m = re.search(r"Redirect to (\S+) not followed", err)
            if m and same_site(url, m.group(1)) and not is_shutdown_host(m.group(1)):
                url = m.group(1).rstrip(";,.")
                out = await _remote_once(url, transport)
                tries.append({"url": url, "transport": transport, "error_class": out.get("error_class")})
    out.update(url=url, transport=tries[-1]["transport"], tries=tries, seconds=round(time.time() - t0, 1))
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets")
    ap.add_argument("out")
    ap.add_argument("--stdio-par", type=int, default=2)
    ap.add_argument("--remote-par", type=int, default=2)
    a = ap.parse_args()
    assert a.stdio_par + a.remote_par <= 4, "at most 4 connections overall"
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    targets = [json.loads(l) for l in open(a.targets) if l.strip()]
    targets = [t for t in targets if t["id"] not in done]
    # A kind with no slots is skipped, not queued (a zero semaphore would wait forever).
    targets = [t for t in targets if (t["kind"] == "stdio" and a.stdio_par > 0) or (t["kind"] == "remote" and a.remote_par > 0)]
    print(f"{len(targets)} targets to run, {len(done)} already done", flush=True)
    lock = asyncio.Lock()
    host_locks = {}
    ss, rs = asyncio.Semaphore(a.stdio_par), asyncio.Semaphore(a.remote_par)
    stop = {"flag": False}

    async def write(t, res):
        res = {"id": t["id"], "cls": t["cls"], "kind": t["kind"], "registry_name": t.get("registry_name"), **res}
        async with lock:
            with open(a.out, "a") as f:
                f.write(json.dumps(res) + "\n")
            print(f"{t['id'][:60]:60s} {res['ok']!s:5s} {res.get('error_class') or ''} "
                  f"{len(res.get('tools') or [])} tools {res.get('seconds')}s", flush=True)

    async def one(t):
        try:
            await _one(t)
        except Exception as ex:  # noqa: BLE001
            await write(t, {"ok": False, "error_class": "harness_error", "error": f"{type(ex).__name__}: {ex}"[:400]})

    async def _one(t):
        if stop["flag"]:
            return
        if t["kind"] == "stdio":
            async with ss:
                if free_gb() < MIN_FREE_GB:
                    stop["flag"] = True
                    print(f"STOP: host free space {free_gb():.1f} GB < {MIN_FREE_GB}", flush=True)
                    return
                res = await discover_stdio(t)
        else:
            host = urllib.parse.urlparse(t["url"]).hostname or ""
            hl = host_locks.setdefault(host, asyncio.Lock())
            async with hl, rs:
                res = await discover_remote(t)
        await write(t, res)

    await asyncio.gather(*(one(t) for t in targets))
    subprocess.run(["docker", "ps", "-aq", "--filter", "label=mcpsandbox=1"], capture_output=True)
    left = subprocess.run(["docker", "ps", "-aq", "--filter", "label=mcpsandbox=1"],
                          capture_output=True, text=True).stdout.split()
    if left:
        subprocess.run(["docker", "rm", "-f", *left], capture_output=True)


if __name__ == "__main__":
    asyncio.run(main())
