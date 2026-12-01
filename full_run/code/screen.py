"""Screen generated queries for ones no external tool service could fulfil, then split dev and test.

Rule decided with Allen on 29 November 2026: drop queries that need the user's private files or data,
an account or login, hardware or physical presence, or an action that changes something (create, send,
post, buy, book, delete). Keep everything else. The seed server does not have to succeed.

The screen sees only the query text. It never sees the seed server, the pool or any run, so it cannot
favour a ranking method. GPT-5.2 at low reasoning effort, fixed prompt, one call per query.

Near-duplicates: before the screen, a query whose BGE-small cosine similarity to an earlier query (by qid)
is at least DUP_COSINE is dropped, so two clones of one server cannot add the same task twice. No paid calls.

Split: feasible queries are shuffled with a fixed seed; DEV_SHARE of them go to dev, the rest to test.

Usage: .venv/bin/python -I screen.py            (reads DATA/queries_raw.jsonl, writes DATA/queries.jsonl)
"""
import argparse
import asyncio
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import DATA, LLM, Ledger, REFERENCE, load_secrets, read_jsonl  # noqa: E402

SPLIT_SEED = 0
DEV_SHARE = 0.25
DUP_COSINE = 0.92
SYSTEM = "You check whether a request to an AI assistant could be fulfilled by some public online tool service."
PROMPT = """Request:
{query}

Could an AI assistant fulfil this request using a public tool service it can call (for example a search,
data, conversion, lookup or analysis service), with no further input from the user?

Answer "no" only if the request needs at least one of these:
- the user's own files, notes, documents, inbox, campaigns or other private data that the request does not include;
- an account, login, subscription or API key belonging to the user;
- operating hardware, sensors or a local device, or being physically present (advice about the user's devices is fine);
- an action on the user's behalf that changes their accounts or the outside world: sending messages, posting,
  buying, paying, booking, deleting, or signing up for or creating accounts.

These are fine: public data, lookups, calculations, conversions, analysis of text or URLs given in the request,
advice, and starting a report, scan, audit or other job inside the tool service itself.
Details a tool could look up or fill with a sensible default are fine. Do not guess that a service would
probably need an account. Do not judge whether a particular service exists. When unsure, answer "yes".
Return JSON: {{"feasible": "yes" or "no", "reason": "one short sentence"}}"""

SCHEMA = {"type": "json_schema", "json_schema": {"name": "screen", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["feasible", "reason"],
    "properties": {"feasible": {"type": "string", "enum": ["yes", "no"]}, "reason": {"type": "string"}}}}}


async def screen_one(llm, q):
    resp, _ = await llm.chat("screen", REFERENCE, [{"role": "system", "content": SYSTEM},
                                                  {"role": "user", "content": PROMPT.format(query=q["query"])}],
                             reasoning_effort="low", max_completion_tokens=1000, response_format=SCHEMA)
    g = json.loads(resp.choices[0].message.content)
    return {**q, "feasible": g["feasible"] == "yes", "screen_reason": g["reason"]}


def near_duplicates(rows, threshold=DUP_COSINE, vecs=None):
    """qids of rows that repeat an earlier row (by qid order). vecs are unit vectors, one per row."""
    import numpy as np
    rows = sorted(rows, key=lambda r: r["qid"])
    if vecs is None:
        from retrieve import embed
        vecs = embed([r["query"] for r in rows], query=False)
    v = np.asarray(vecs, dtype=float)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    dup, kept = set(), []
    for i, r in enumerate(rows):
        if kept and float(np.max(v[kept] @ v[i])) >= threshold:
            dup.add(r["qid"])
        else:
            kept.append(i)
    return dup


def assign_splits(rows, seed=SPLIT_SEED, dev_share=DEV_SHARE):
    ok = sorted((r for r in rows if r["feasible"]), key=lambda r: r["qid"])
    random.Random(seed).shuffle(ok)
    n_dev = round(len(ok) * dev_share)
    dev = {r["qid"] for r in ok[:n_dev]}
    return [{**r, "split": ("dev" if r["qid"] in dev else "test") if r["feasible"] else None} for r in rows]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(DATA / "queries_raw.jsonl"))
    ap.add_argument("--out", default=str(DATA / "queries.jsonl"))
    ap.add_argument("--all", default=str(DATA / "queries_screened_all.jsonl"))
    a = ap.parse_args()
    load_secrets()
    raw = read_jsonl(pathlib.Path(a.raw))
    dups = near_duplicates(raw)
    llm = LLM(Ledger(), max_concurrency=16)
    rows = list(await asyncio.gather(*(screen_one(llm, q) for q in raw if q["qid"] not in dups)))
    rows += [{**q, "feasible": False, "screen_reason": "near-duplicate of an earlier query"} for q in raw if q["qid"] in dups]
    rows = assign_splits(sorted(rows, key=lambda r: r["qid"]))
    with open(a.all, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(a.out, "w") as f:
        for r in rows:
            if r["feasible"]:
                f.write(json.dumps(r) + "\n")
    n_ok = sum(r["feasible"] for r in rows)
    n_dev = sum(r["split"] == "dev" for r in rows)
    print(f"{len(dups)} near-duplicates dropped; {len(rows) - len(dups)} screened; feasible {n_ok} (dev {n_dev}, test {n_ok - n_dev}); spent so far ${llm.ledger.total:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
