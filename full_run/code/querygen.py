"""Generate task queries from server documentation, as AgentSearchBench did.

A seeded sample of servers is drawn from the corpus. For each one GPT-5.2 reads
the server's title, description and callable tools and writes one realistic
request. The prompt and the seed are fixed before any results are seen.

Usage: .venv/bin/python -I querygen.py --n 30
"""
import argparse
import asyncio
import json
import random
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import DATA, LLM, Ledger, REFERENCE, load_secrets, read_jsonl, append_jsonl  # noqa: E402

SYSTEM = ("You write realistic requests that people give to AI assistants. "
          "You never mention the software that will serve the request.")

PROMPT = """Below is the documentation of one tool service an AI assistant can use.

Title: {title}
Description: {description}
Tools:
{tools}

Write one realistic request a user might give an AI assistant that this service's tools could fulfil.
Rules:
- It is self-contained and gives concrete inputs (names, places, dates, numbers, URLs or text).
- It needs no login, account or private data from the user.
- It does not name the service, its company or any tool.
- One or two sentences, in the user's voice.
Return JSON: {{"query": "..."}}"""


def tools_text(tools, limit=25):
    lines = []
    for t in tools[:limit]:
        d = (t.get("description") or "").replace("\n", " ")[:200]
        props = list(((t.get("inputSchema") or {}).get("properties") or {}).keys())[:8]
        lines.append(f"- {t['name']}({', '.join(props)}): {d}")
    return "\n".join(lines)


def pick_seeds(corpus, n, seed=0):
    ok = [s for s in corpus if len(s["description"]) >= 20]
    rng = random.Random(seed)
    rng.shuffle(ok)
    return sorted(ok[:n], key=lambda s: s["sid"])


async def generate(llm, server):
    msg = PROMPT.format(title=server["title"], description=server["description"][:1500],
                        tools=tools_text(server["tools"]))
    resp, _ = await llm.chat("querygen", REFERENCE, [{"role": "system", "content": SYSTEM},
                                                    {"role": "user", "content": msg}],
                             reasoning_effort="low", max_completion_tokens=2000,
                             response_format={"type": "json_object"})
    return json.loads(resp.choices[0].message.content)["query"].strip()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="p")
    ap.add_argument("--width", type=int, default=3)
    ap.add_argument("--out", default=str(DATA / "queries.jsonl"))
    a = ap.parse_args()
    load_secrets()
    corpus = read_jsonl(DATA / "corpus.jsonl")
    out = pathlib.Path(a.out)
    done = {q["seed_sid"] for q in read_jsonl(out)}
    seeds = [s for s in pick_seeds(corpus, a.n, a.seed) if s["sid"] not in done]
    llm = LLM(Ledger())
    n0 = len(done)

    async def one(i, s):
        q = await generate(llm, s)
        append_jsonl(out, {"qid": f"{a.prefix}{n0 + i:0{a.width}d}", "query": q, "seed_sid": s["sid"]})

    await asyncio.gather(*(one(i, s) for i, s in enumerate(seeds)))
    print(f"{len(read_jsonl(out))} queries; spent so far ${llm.ledger.total:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
