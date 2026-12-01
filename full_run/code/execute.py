"""Run every pool candidate on its query and save the transcript.

For each (query, server, executor) the executor model gets the server's callable
tools and the user's request. It may call up to MAX_TOOL_CALLS tools over at
most MAX_TURNS model turns. Self-hosted servers start in a fresh hardened
container for every run. A per-server package cache volume keeps restarts fast
and is deleted once that server's runs finish.

Usage: .venv/bin/python -I execute.py [--executors gpt-5.2-2025-12-11 gpt-5.4-mini-2026-03-17]
                                      [--queries N] [--candidates N] [--par 4]
       --max-calls N lowers the tool-call limit (the cheap "just try the task" baseline uses 2).
       --save-tools PATH appends each server's live tool list once (callable tools and hidden names).
"""
import argparse
import asyncio
import collections
import contextlib
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import uuid

import anyio

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "sandbox"))
from common import DATA, LLM, Ledger, BudgetExceeded, REFERENCE, MINI, load_secrets, read_jsonl, append_jsonl  # noqa: E402
from safety import visible_tools  # noqa: E402

MAX_TOOL_CALLS = 10
MAX_TURNS = 12
TOOL_TIMEOUT = 60
CONNECT_TIMEOUT = 150
RUN_TIMEOUT = 420
OUTPUT_CHARS = 6000
# GPT-5.4 mini rejects function tools with reasoning on Chat Completions, so both executors run with it off.
EXEC_REASONING = "none"
MIN_FREE_GB = 6.0
MIN_FREE_GB_REMOTE = 1.5
# Free space on Docker's own virtual disk, where npx and uvx installs land. The Mac's disk can have room
# while Docker's is full; every install then fails with ENOSPC and the client sees only "Connection closed".
MIN_DOCKER_FREE_GB = float(os.environ.get("SB_MIN_DOCKER_GB", "5.0"))  # set lower for catch-up passes
DF_IMAGE = "mcpsandbox/node:1"
MEM = "640m"
UA = "mcp-research-client/0.1"

SYSTEM = ("You are a helpful assistant. You can use the tools of one external service. "
          "Use them to complete the user's request and base your answer on what they return. "
          "If the tools cannot do what is asked, say so plainly. "
          "Do not ask the user follow-up questions. Make reasonable assumptions instead.")


# ---------- tool plumbing ----------

def openai_name(name, used):
    base = re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:60] or "tool"
    n, i = base, 1
    while n in used:
        n, i = f"{base[:57]}_{i}", i + 1
    used.add(n)
    return n


def openai_tools(tools, limit=128):
    out, mapping, used = [], {}, set()
    for t in tools[:limit]:
        schema = t.get("inputSchema") or {}
        if not isinstance(schema, dict) or schema.get("type") != "object":
            schema = {"type": "object", "properties": {}}
        schema = {k: v for k, v in schema.items() if k != "$schema"}
        schema.setdefault("properties", {})
        n = openai_name(t["name"], used)
        mapping[n] = t["name"]
        out.append({"type": "function", "function": {"name": n, "description": (t.get("description") or "")[:1000],
                                                     "parameters": schema}})
    return out, mapping


def result_text(res):
    parts = []
    for c in getattr(res, "content", None) or []:
        ty = getattr(c, "type", "")
        if ty == "text":
            parts.append(c.text)
        elif ty == "resource":
            r = getattr(c, "resource", None)
            parts.append(getattr(r, "text", None) or f"[resource {getattr(r, 'uri', '')}]")
        elif ty == "resource_link":
            parts.append(f"[link {getattr(c, 'uri', '')}]")
        else:
            parts.append(f"[{ty or 'content'}]")
    sc = getattr(res, "structured_content", None)
    if sc is not None and not any(p.strip() for p in parts):
        parts.append(json.dumps(sc)[:OUTPUT_CHARS])
    return "\n".join(parts)


def tool_dicts(live):
    out = []
    for t in live:
        ann = getattr(t, "annotations", None)
        a = {}
        if ann is not None:
            for k in ("read_only_hint", "destructive_hint", "open_world_hint", "idempotent_hint"):
                v = getattr(ann, k, None)
                if v is not None:
                    a[k] = v
        out.append({"name": t.name, "description": t.description or "",
                    "inputSchema": getattr(t, "input_schema", None) or getattr(t, "inputSchema", None),
                    "annotations": a})
    return out


# ---------- the agent loop (no I/O besides llm and call_tool) ----------

async def chat_tools(llm, tag, model, messages, fn_tools, n_calls):
    """One model turn. Replaces a tool's schema with a permissive one if the API rejects it."""
    from openai import BadRequestError

    def loosen(t):
        if t["function"]["parameters"] != PERMISSIVE:
            t["function"]["parameters"] = dict(PERMISSIVE)
            t["function"]["description"] += " (Arguments schema withheld: pass a JSON object.)"

    for attempt in range(6):
        kw = {}
        if fn_tools:
            kw = {"tools": fn_tools, "tool_choice": "auto" if n_calls < MAX_TOOL_CALLS else "none"}
        try:
            return await llm.chat(tag, model, messages, reasoning_effort=EXEC_REASONING, max_completion_tokens=4000, **kw)
        except BadRequestError as ex:
            m = re.search(r"[Ii]nvalid schema for function '([^']+)'", str(ex))
            if not m:
                raise
            hit = [t for t in fn_tools if t["function"]["name"] == m.group(1)]
            # after two rejections, or if the named tool is unknown, loosen every schema at once
            for t in (fn_tools if attempt >= 2 or not hit else hit):
                loosen(t)
    raise RuntimeError("tool schemas rejected repeatedly")


PERMISSIVE = {"type": "object", "properties": {}, "additionalProperties": True}


async def run_agent(llm, model, query, tools, call_tool, out=None, tag="exec"):
    """tools: list of tool dicts. call_tool(name, args) -> (text, is_error).
    out: dict updated in place, so a timeout keeps the partial transcript."""
    out = {} if out is None else out
    fn_tools, mapping = openai_tools(tools)
    names = {t["name"] for t in tools}
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": query}]
    usage = collections.Counter()
    out.update(steps=[], final="", stop="max_turns", n_tool_calls=0, usage={})
    for _turn in range(MAX_TURNS):
        resp, u = await chat_tools(llm, tag, model, messages, fn_tools, out["n_tool_calls"])
        usage.update(u)
        out["usage"] = dict(usage)
        msg = resp.choices[0].message
        calls = list(getattr(msg, "tool_calls", None) or [])
        if not calls:
            out["final"] = msg.content or ""
            out["stop"] = "final"
            break
        messages.append({"role": "assistant", "content": msg.content or None,
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                        for c in calls]})
        for c in calls:
            out["n_tool_calls"] += 1
            name = mapping.get(c.function.name, c.function.name)
            step = {"tool": name, "args_raw": (c.function.arguments or "")[:2000], "is_error": True, "seconds": 0.0}
            try:
                args = json.loads(c.function.arguments or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments are not an object")
            except ValueError as ex:
                text = f"Invalid JSON arguments: {ex}"
            else:
                step["args"] = args
                if out["n_tool_calls"] > MAX_TOOL_CALLS:
                    text = "Tool call limit reached. Answer with what you have."
                elif name not in names:
                    text = f"Unknown tool {name}."
                else:
                    t0 = time.time()
                    try:
                        text, step["is_error"] = await call_tool(name, args)
                    except Exception as ex:  # noqa: BLE001
                        text = f"Tool failed: {type(ex).__name__}: {str(ex)[:300]}"
                    step["seconds"] = round(time.time() - t0, 1)
            text = (text or "")[:OUTPUT_CHARS]
            step["output"] = text
            out["steps"].append(step)
            messages.append({"role": "tool", "tool_call_id": c.id, "content": text})
    return out


# ---------- connecting to servers ----------

def docker(*a, timeout=120):
    return subprocess.run(["docker", *a], capture_output=True, text=True, timeout=timeout)


def rm_volume(vol, tries=6):
    """docker run --rm releases its volume a moment after exit, so retry before giving up."""
    for i in range(tries):
        if docker("volume", "rm", "-f", vol).returncode == 0:
            return True
        time.sleep(2 * (i + 1))
    print(f"warning: could not remove volume {vol}", flush=True)
    return False


def free_gb():
    return shutil.disk_usage("/System/Volumes/Data").free / 1e9


def parse_df_gb(out):
    """Available GB from `df -Pk` output (last line, fourth column, in 1K blocks)."""
    return int(out.strip().splitlines()[-1].split()[3]) * 1024 / 1e9


_DOCKER_FREE = {"t": 0.0, "gb": None}


def docker_free_gb(max_age=30):
    """Free GB on Docker's virtual disk, measured at most every max_age seconds. 0 if it cannot be read."""
    now = time.time()
    if _DOCKER_FREE["gb"] is None or now - _DOCKER_FREE["t"] > max_age:
        r = docker("run", "--rm", "--network", "none", "--entrypoint", "df", DF_IMAGE, "-Pk", "/", timeout=60)
        try:
            gb = parse_df_gb(r.stdout) if r.returncode == 0 else 0.0
        except (IndexError, ValueError):
            gb = 0.0
        _DOCKER_FREE.update(t=now, gb=gb)
    return _DOCKER_FREE["gb"]


def volume_name(sid):
    return "pilotcache-" + hashlib.sha1(sid.encode()).hexdigest()[:12]


def uses_cache(spec):
    return spec["kind"] == "stdio" and spec["cmd"] and spec["cmd"][0] in ("npx", "uvx")


def make_volume(spec, vol):
    docker("volume", "create", vol)
    # images run as uid 1000 (node / runner); a new volume is root-owned
    docker("run", "--rm", "--user", "0", "--network", "none", "-v", f"{vol}:/cache", "--entrypoint", "chown",
           spec["image"], "-R", "1000:1000", "/cache")


def stdio_args(spec, name, vol=None):
    a = ["run", "-i", "--rm", "--name", name, "--label", "pilotsb=1",
         "--memory", MEM, "--memory-swap", MEM, "--cpus", "1", "--pids-limit", "256",
         "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--log-driver", "none"]
    if spec.get("user"):
        a += ["--user", spec["user"]] + (["-e", "HOME=/tmp"] if spec["user"].startswith("65534") else [])
    if vol:
        a += ["-v", f"{vol}:/cache", "-e", "npm_config_cache=/cache/npm", "-e", "UV_CACHE_DIR=/cache/uv"]
    for k, v in (spec.get("env") or {}).items():
        a += ["-e", f"{k}={v}"]
    return a + [spec["image"]] + list(spec["cmd"])


@contextlib.asynccontextmanager
async def connect(spec, vol=None):
    from mcp import ClientSession, StdioServerParameters, types
    from mcp.client.stdio import stdio_client
    client_info = types.Implementation(name="mcp-research-client", version="0.1")
    async with contextlib.AsyncExitStack() as st:
        if spec["kind"] == "stdio":
            name = "pilotsb-" + uuid.uuid4().hex[:12]
            st.push_async_callback(asyncio.to_thread, docker, "rm", "-f", name)
            errf = st.enter_context(open("/dev/null", "w"))
            params = StdioServerParameters(command="docker", args=stdio_args(spec, name, vol))
            r, w = await st.enter_async_context(stdio_client(params, errlog=errf))
        else:
            import httpx2
            hc = await st.enter_async_context(httpx2.AsyncClient(headers={"User-Agent": UA},
                                                                 timeout=httpx2.Timeout(TOOL_TIMEOUT)))
            if spec["transport"] == "sse":
                from mcp.client.sse import sse_client

                def factory(headers=None, timeout=None, auth=None):
                    return httpx2.AsyncClient(headers={"User-Agent": UA, **(headers or {})},
                                              timeout=httpx2.Timeout(TOOL_TIMEOUT), auth=auth)
                r, w = await st.enter_async_context(sse_client(spec["url"], timeout=TOOL_TIMEOUT,
                                                               sse_read_timeout=TOOL_TIMEOUT,
                                                               httpx_client_factory=factory))
            else:
                from mcp.client.streamable_http import streamable_http_client
                streams = await st.enter_async_context(streamable_http_client(spec["url"], http_client=hc))
                r, w = streams[0], streams[1]
        s = await st.enter_async_context(ClientSession(r, w, client_info=client_info))
        live, cursor = [], None
        with anyio.fail_after(CONNECT_TIMEOUT):
            await s.initialize()
            for _ in range(20):
                params = types.PaginatedRequestParams(cursor=cursor) if cursor else None
                res = await s.list_tools(params=params)
                live += list(res.tools)
                cursor = getattr(res, "next_cursor", None)
                if not cursor:
                    break
        yield s, tool_dicts(live)


def leaf_exc(ex):
    while getattr(ex, "exceptions", None):
        ex = ex.exceptions[0]
    return ex


def find_exc(ex, cls):
    if isinstance(ex, cls):
        return ex
    for sub in getattr(ex, "exceptions", ()) or ():
        hit = find_exc(sub, cls)
        if hit is not None:
            return hit
    return None


async def run_job(llm, server, query, model, vol):
    t0 = time.time()
    rec = {"qid": query["qid"], "sid": server["sid"], "executor": model, "kind": server["kind"], "connected": False}
    try:
        with anyio.fail_after(RUN_TIMEOUT):
            async with connect(server["spec"], vol) as (s, live):
                tools, hidden = visible_tools(live, server["kind"])
                rec["_live_tools"] = live  # popped before saving; written once per server with --save-tools
                rec.update(connected=True, n_tools_live=len(live), n_hidden=hidden,
                           connect_seconds=round(time.time() - t0, 1))  # container start or remote handshake

                async def call_tool(name, args):
                    with anyio.fail_after(TOOL_TIMEOUT + 15):
                        res = await s.call_tool(name, args, read_timeout_seconds=TOOL_TIMEOUT)
                    return result_text(res), bool(getattr(res, "is_error", False))

                if not tools:
                    rec.update(stop="no_callable_tools", steps=[], final="", n_tool_calls=0, usage={})
                else:
                    await run_agent(llm, model, query["query"], tools, call_tool, out=rec)
    except BaseException as ex:  # noqa: BLE001
        if isinstance(ex, (KeyboardInterrupt, SystemExit)):
            raise
        b = find_exc(ex, BudgetExceeded)
        if b is not None:
            raise b
        if find_exc(ex, TimeoutError) is not None:
            rec["error"] = "timeout"
        else:
            leaf = leaf_exc(ex)
            rec["error"] = f"{type(leaf).__name__}: {str(leaf)[:300]}"
        if rec.get("connected"):
            rec["stop"] = "error"
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--executors", nargs="+", default=[REFERENCE, MINI])
    ap.add_argument("--queries", type=int, default=None)
    ap.add_argument("--candidates", type=int, default=None)
    ap.add_argument("--par", type=int, default=4)
    ap.add_argument("--split", default=None, help="run only pools whose query has this split (dev or test)")
    ap.add_argument("--out", default=str(DATA / "runs.jsonl"))
    ap.add_argument("--pairs", default=None, help="JSON file whose \"pairs\" list holds [qid, sid]; run only those")
    ap.add_argument("--max-calls", type=int, default=None, help="tool-call limit per run (default MAX_TOOL_CALLS)")
    ap.add_argument("--save-tools", default=None, help="append each server's live tool list once to this JSONL file")
    a = ap.parse_args()
    global MAX_TOOL_CALLS
    if a.max_calls is not None:
        MAX_TOOL_CALLS = a.max_calls
    saved_tools = {r["sid"] for r in read_jsonl(a.save_tools)} if a.save_tools else set()
    load_secrets()
    corpus = {s["sid"]: s for s in read_jsonl(DATA / "corpus.jsonl")}
    queries = {q["qid"]: q for q in read_jsonl(DATA / "queries.jsonl")}
    pools = [p for p in read_jsonl(DATA / "pools.jsonl")
             if a.split is None or queries[p["qid"]].get("split") == a.split][: a.queries]
    done = {(r["qid"], r["sid"], r["executor"]) for r in read_jsonl(a.out)}
    only = {tuple(x) for x in json.loads(pathlib.Path(a.pairs).read_text())["pairs"]} if a.pairs else None
    by_server = collections.defaultdict(list)
    for p in pools:
        for sid in p["candidates"][: a.candidates]:
            if only is not None and (p["qid"], sid) not in only:
                continue
            for m in a.executors:
                if (p["qid"], sid, m) not in done:
                    by_server[sid].append((queries[p["qid"]], m))
    llm = LLM(Ledger(), max_concurrency=8)
    sem = asyncio.Semaphore(a.par)
    stop = asyncio.Event()
    print(f"{sum(map(len, by_server.values()))} runs over {len(by_server)} servers; spent so far ${llm.ledger.total:.2f}",
          flush=True)

    async def do_server(sid, jobs):
        async with sem:
            if stop.is_set():
                return
            server = corpus[sid]
            # remotes use no local disk; self-hosted servers pull packages into Docker
            need = MIN_FREE_GB if server["spec"]["kind"] == "stdio" else MIN_FREE_GB_REMOTE
            if free_gb() < need:
                print(f"skipping {sid}: only {free_gb():.1f} GB free, needs {need} GB", flush=True)
                return
            if server["spec"]["kind"] == "stdio":
                dgb = await asyncio.to_thread(docker_free_gb)
                if dgb < MIN_DOCKER_FREE_GB:  # skipped servers write no record, so a rerun picks them up
                    print(f"skipping {sid}: Docker's disk has {dgb:.1f} GB free, needs {MIN_DOCKER_FREE_GB}", flush=True)
                    return
            vol = volume_name(sid) if uses_cache(server["spec"]) else None
            if vol:
                await asyncio.to_thread(make_volume, server["spec"], vol)
            try:
                for q, m in jobs:
                    if stop.is_set():
                        return
                    try:
                        rec = await run_job(llm, server, q, m, vol)
                    except BudgetExceeded as ex:
                        print(f"stopping: {ex}", flush=True)
                        stop.set()
                        return
                    if a.max_calls is not None:
                        rec["max_tool_calls"] = MAX_TOOL_CALLS
                    live = rec.pop("_live_tools", None)
                    if a.save_tools and live is not None and sid not in saved_tools:
                        saved_tools.add(sid)
                        tools, hidden = visible_tools(live, server["kind"])
                        keep = {t["name"] for t in tools}
                        append_jsonl(a.save_tools, {"sid": sid, "t": round(time.time()), "n_live": len(live),
                                                    "n_hidden": hidden, "callable": tools,
                                                    "hidden_names": [t["name"] for t in live if t["name"] not in keep]})
                    append_jsonl(a.out, rec)
            finally:
                if vol:
                    await asyncio.to_thread(rm_volume, vol)
                spec = server["spec"]  # never remove the shared sandbox images
                if spec["kind"] == "stdio" and not uses_cache(spec) and not spec["image"].startswith("mcpsandbox/"):
                    await asyncio.to_thread(docker, "rmi", "-f", server["spec"]["image"])
            print(f"done {sid} ({len(jobs)} runs); spent ${llm.ledger.total:.2f}", flush=True)

    await asyncio.gather(*(do_server(sid, jobs) for sid, jobs in sorted(by_server.items())))
    print(f"finished; spent ${llm.ledger.total:.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
