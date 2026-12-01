"""Score each run with LLM judges on a 5-point scale. Relevant means a score of 4 or 5.

The judge sees the request, every tool call with its raw output and the final
answer. It never sees the server's name, description or any probe result.
AgentSearchBench's own judge prompt is withheld, so this rubric is ours.

Usage:
  .venv/bin/python -I judge.py submit --judge gpt-5.2-2025-12-11     # Batch API, half price
  .venv/bin/python -I judge.py collect                               # poll and save finished batches
  .venv/bin/python -I judge.py sync --judge ... --limit 5            # small direct runs (smoke tests)
"""
import argparse
import asyncio
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import DATA, LLM, Ledger, PRICES, load_secrets, read_jsonl, append_jsonl  # noqa: E402

RUBRIC_VERSION = "v1"
RUNS = DATA / "runs.jsonl"
JUDGMENTS = DATA / "judgments.jsonl"
SYSTEM = ("You grade whether an AI assistant, using one external service's tools, completed a user's request. "
          "You see the request, every tool call with its raw output and the assistant's final answer. "
          "Judge only from this evidence.")
RUBRIC = """Score from 1 to 5:
5 = The request is fully done. The answer is correct and backed by the tool outputs.
4 = The request is done with small gaps a typical user would accept. The answer is backed by the tool outputs.
3 = Partly done. Important parts are missing, or only weakly backed by the tool outputs.
2 = Mostly not done. The tools gave little of use, or the answer rests mainly on the assistant's own knowledge.
1 = Not done. The tools failed or cannot do this, the answer is made up, or the assistant says it cannot help.

Rules:
- Claims that no tool output supports count as unsupported.
- If the answer does not rely on useful tool output, the score is at most 2, even when the answer looks right.
- An honest "these tools can't do that" scores 1.
Return JSON with a one-sentence "reason" and an integer "score"."""

SCHEMA = {"type": "json_schema", "json_schema": {"name": "grade", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["reason", "score"],
    "properties": {"reason": {"type": "string"}, "score": {"type": "integer", "enum": [1, 2, 3, 4, 5]}}}}}


def judgeable(run):
    return run.get("connected") and run.get("stop") not in ("no_callable_tools",)


def transcript_text(run, call_chars=1000, out_chars=3000, final_chars=4000):
    lines = []
    for i, st in enumerate(run.get("steps") or [], 1):
        args = json.dumps(st["args"]) if "args" in st else st.get("args_raw", "")
        lines.append(f"Call {i}: {st['tool']}({args[:call_chars]})")
        tag = " [error]" if st.get("is_error") else ""
        lines.append(f"Output{tag}: {(st.get('output') or '')[:out_chars]}")
    if not lines:
        lines.append("(no tool calls)")
    end = run.get("stop")
    final = (run.get("final") or "").strip()
    if end != "final":
        final = (final + f"\n[run ended early: {end}{', ' + run['error'] if run.get('error') else ''}]").strip()
    return "\n".join(lines), final[:final_chars] or "(no final answer)"


def messages(query, run):
    tr, final = transcript_text(run)
    user = f"Request:\n{query}\n\nTool calls:\n{tr}\n\nFinal answer:\n{final}\n\n{RUBRIC}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def key(judge, run):
    return f"{judge}|{run['qid']}|{run['sid']}|{run['executor']}"


def todo(judge, runs, done):
    return [r for r in runs if judgeable(r) and key(judge, r) not in done]


def estimate_usd(judge, msgs_list, out_tokens=700, batch=True):
    p_in, _, p_out = PRICES[judge]
    toks = sum(len(json.dumps(m)) / 3.5 for m in msgs_list)
    return (toks * p_in + len(msgs_list) * out_tokens * p_out) / 1e6 * (0.5 if batch else 1)


def load_done():
    return {f"{j['judge']}|{j['qid']}|{j['sid']}|{j['executor']}" for j in read_jsonl(JUDGMENTS)}


def save(judge, qid, sid, executor, content, usage, batch, path=None):
    """path: where to append (default JUDGMENTS)."""
    try:
        g = json.loads(content)
        score, reason = int(g["score"]), g["reason"]
    except Exception:  # noqa: BLE001
        score, reason = None, f"unparsable: {(content or '')[:200]}"
    append_jsonl(path or JUDGMENTS, {"judge": judge, "rubric": RUBRIC_VERSION, "qid": qid, "sid": sid,
                                            "executor": executor, "score": score, "reason": reason,
                                            "usage": usage, "batch": batch})


async def run_sync(judge, limit):
    load_secrets()
    q = {x["qid"]: x["query"] for x in read_jsonl(DATA / "queries.jsonl")}
    runs = todo(judge, read_jsonl(RUNS), load_done())[:limit]
    llm = LLM(Ledger())

    async def one(r):
        resp, u = await llm.chat(f"judge:{judge}", judge, messages(q[r["qid"]], r), reasoning_effort="low",
                                 max_completion_tokens=2000, response_format=SCHEMA)
        save(judge, r["qid"], r["sid"], r["executor"], resp.choices[0].message.content, u, False)

    await asyncio.gather(*(one(r) for r in runs))
    print(f"judged {len(runs)} with {judge}; spent ${llm.ledger.total:.2f}")


def submit(judge, limit=None):
    from openai import OpenAI
    load_secrets()
    q = {x["qid"]: x["query"] for x in read_jsonl(DATA / "queries.jsonl")}
    runs = todo(judge, read_jsonl(RUNS), load_done())[:limit]
    pending = {k for b in read_jsonl(DATA / "batches.jsonl") if b["status"] == "submitted" for k in b["keys"]}
    runs = [r for r in runs if key(judge, r) not in pending]
    if not runs:
        print("nothing to submit")
        return
    msgs = [messages(q[r["qid"]], r) for r in runs]
    est = estimate_usd(judge, msgs)
    ledger = Ledger()
    ledger.check(reserve=est)
    path = DATA / f"batch_{judge}_{int(time.time())}.jsonl"
    with path.open("w") as f:
        for r, m in zip(runs, msgs):
            f.write(json.dumps({"custom_id": key(judge, r), "method": "POST", "url": "/v1/chat/completions",
                                "body": {"model": judge, "messages": m, "reasoning_effort": "low",
                                         "max_completion_tokens": 2000, "response_format": SCHEMA}}) + "\n")
    client = OpenAI()
    fobj = client.files.create(file=open(path, "rb"), purpose="batch")
    b = client.batches.create(input_file_id=fobj.id, endpoint="/v1/chat/completions", completion_window="24h")
    append_jsonl(DATA / "batches.jsonl", {"batch_id": b.id, "judge": judge, "n": len(runs), "estimate_usd": round(est, 2),
                                          "status": "submitted", "judgments": str(JUDGMENTS),
                                          "keys": [key(judge, r) for r in runs]})
    print(f"submitted {len(runs)} to {judge} as {b.id}; estimate ${est:.2f}")


def collect():
    from openai import OpenAI
    load_secrets()
    client = OpenAI()
    batches = read_jsonl(DATA / "batches.jsonl")
    ledger = Ledger()
    changed = False
    for b in batches:
        if b["status"] != "submitted":
            continue
        info = client.batches.retrieve(b["batch_id"])
        print(b["batch_id"], b["judge"], info.status, getattr(info, "request_counts", None))
        if info.status in ("failed", "expired", "cancelled"):
            b["status"] = info.status
            changed = True
            continue
        if info.status != "completed":
            continue
        # results go to the file named at submit time (older batches: the --judgments path given now)
        dest = pathlib.Path(b["judgments"]) if b.get("judgments") else JUDGMENTS
        for fid in [info.output_file_id, info.error_file_id]:
            if not fid:
                continue
            for line in client.files.content(fid).text.splitlines():
                if not line.strip():
                    continue
                o = json.loads(line)
                judge, qid, sid, executor = o["custom_id"].split("|")
                body = (o.get("response") or {}).get("body") or {}
                if (o.get("response") or {}).get("status_code") != 200 or "choices" not in body:
                    save(judge, qid, sid, executor, None, {}, True, dest)
                    continue
                u = body.get("usage") or {}
                usage = {"prompt_tokens": u.get("prompt_tokens", 0),
                         "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
                         "completion_tokens": u.get("completion_tokens", 0),
                         "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0}
                ledger.add(f"judge:{judge}", judge, usage, batch=True)
                save(judge, qid, sid, executor, body["choices"][0]["message"]["content"], usage, True, dest)
        b["status"] = "collected"
        changed = True
    if changed:
        with (DATA / "batches.jsonl").open("w") as f:
            for b in batches:
                f.write(json.dumps(b) + "\n")
    print(f"spent so far ${ledger.total:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["submit", "collect", "sync"])
    ap.add_argument("--judge", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--runs", default=None)
    ap.add_argument("--judgments", default=None)
    a = ap.parse_args()
    global RUNS, JUDGMENTS
    RUNS = pathlib.Path(a.runs) if a.runs else RUNS
    JUDGMENTS = pathlib.Path(a.judgments) if a.judgments else JUDGMENTS
    if a.cmd == "submit":
        submit(a.judge, a.limit)
    elif a.cmd == "collect":
        collect()
    else:
        asyncio.run(run_sync(a.judge, a.limit or 5))


if __name__ == "__main__":
    main()
