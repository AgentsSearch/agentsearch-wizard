"""Shared pieces for the pilot: secrets, prices, the spend ledger and LLM calls.

The ledger is an operational guard for the approved pilot budget. It is not part
of the paper's method and nothing from it goes into the paper.
"""
import asyncio
import json
import os
import pathlib
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
# AS_DATA points every script at another run directory (the full run uses ../full/data).
DATA = pathlib.Path(os.environ.get("AS_DATA") or HERE / "data")
SECRETS = pathlib.Path(os.environ.get("AS_SECRETS") or pathlib.Path.home() / "agentsearch-arxiv" / "secrets" / ".env")

# USD per million tokens: (input, cached input, output). Checked 29 November 2026
# against OpenAI's model pages. Batch API calls cost half.
PRICES = {
    "gpt-5.2-2025-12-11": (1.75, 0.175, 14.00),
    "gpt-5.4-mini-2026-03-17": (0.75, 0.075, 4.50),
    "gpt-5.4-nano-2026-03-17": (0.20, 0.02, 1.25),
}
REFERENCE = "gpt-5.2-2025-12-11"
MINI = "gpt-5.4-mini-2026-03-17"
NANO = "gpt-5.4-nano-2026-03-17"

CAP_USD = float(os.environ.get("PILOT_CAP_USD", "90"))  # Allen approved $40 to $90.


def load_secrets(path=SECRETS):
    """Read KEY=VALUE lines into os.environ. Never prints values."""
    if not path.exists():
        raise SystemExit(f"missing {path}")
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def cost_usd(model, prompt_tokens, cached_tokens, completion_tokens, batch=False):
    p_in, p_cached, p_out = PRICES[model]
    fresh = max(0, prompt_tokens - cached_tokens)
    c = (fresh * p_in + cached_tokens * p_cached + completion_tokens * p_out) / 1e6
    return c * (0.5 if batch else 1.0)


class BudgetExceeded(RuntimeError):
    pass


class Ledger:
    """Append-only record of every paid call. Stops new calls at the cap."""

    def __init__(self, path=DATA / "ledger.jsonl", cap=CAP_USD):
        self.path = pathlib.Path(path)
        self.cap = cap
        self._lock = threading.Lock()
        self._total = 0.0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self._total += json.loads(line)["usd"]

    @property
    def total(self):
        return self._total

    def pending(self):
        """Estimated cost of judge batches submitted but not yet collected (counted against the cap)."""
        f = self.path.parent / "batches.jsonl"
        if not f.exists():
            return 0.0
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        return sum(b.get("estimate_usd", 0.0) for b in rows if b.get("status") == "submitted")

    def check(self, reserve=0.0):
        pend = self.pending()
        if self._total + pend + reserve > self.cap:
            raise BudgetExceeded(f"spent ${self._total:.2f}, pending batches ${pend:.2f}; cap ${self.cap:.2f}")

    def add(self, tag, model, usage, batch=False, extra=None):
        pt = usage.get("prompt_tokens", 0)
        ct = usage.get("cached_tokens", 0)
        out = usage.get("completion_tokens", 0)
        usd = cost_usd(model, pt, ct, out, batch=batch)
        rec = {"t": round(time.time(), 1), "tag": tag, "model": model, "batch": batch,
               "prompt_tokens": pt, "cached_tokens": ct, "completion_tokens": out,
               "reasoning_tokens": usage.get("reasoning_tokens", 0), "usd": round(usd, 6)}
        if extra:
            rec.update(extra)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            self._total += usd
        return usd


def usage_dict(u):
    if u is None:
        return {}
    ptd = getattr(u, "prompt_tokens_details", None)
    ctd = getattr(u, "completion_tokens_details", None)
    return {"prompt_tokens": u.prompt_tokens or 0,
            "cached_tokens": (getattr(ptd, "cached_tokens", 0) or 0) if ptd else 0,
            "completion_tokens": u.completion_tokens or 0,
            "reasoning_tokens": (getattr(ctd, "reasoning_tokens", 0) or 0) if ctd else 0}


class LLM:
    """Thin async wrapper over Chat Completions with retries and the ledger."""

    def __init__(self, ledger, client=None, max_concurrency=6):
        if client is None:
            from openai import AsyncOpenAI
            client = AsyncOpenAI(max_retries=4, timeout=180)
        self.client = client
        self.ledger = ledger
        self.sem = asyncio.Semaphore(max_concurrency)

    async def chat(self, tag, model, messages, reserve=0.05, **kw):
        self.ledger.check(reserve)
        async with self.sem:
            resp = await self.client.chat.completions.create(model=model, messages=messages, **kw)
        u = usage_dict(resp.usage)
        self.ledger.add(tag, model, u)
        return resp, u


def read_jsonl(path):
    path = pathlib.Path(path)
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def append_jsonl(path, rec, lock=threading.Lock()):
    with lock:
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
