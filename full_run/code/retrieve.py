"""Build a pool of 20 candidates per query with a hybrid retriever.

Score = 0.5 x min-max(BM25) + 0.5 x min-max(cosine of BGE-small embeddings),
over each server's title, description and tool names and descriptions.
AgentSearchBench used BM25 + BGE + ToolRet. The pilot uses the first two.

Usage: .venv/bin/python -I retrieve.py
"""
import json
import math
import pathlib
import re
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import DATA, read_jsonl  # noqa: E402

K = 20
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def doc_text(s, limit=2500):
    parts = [s["title"], s["description"]]
    for t in s["tools"]:
        parts.append(f"{t['name']}: {(t.get('description') or '')[:200]}")
    return "\n".join(parts)[:limit]


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], float)
        self.avg = self.len.mean() if len(docs) else 0.0
        df = Counter(w for d in docs for w in set(d))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, q):
        out = np.zeros(len(self.tf))
        for i, tf in enumerate(self.tf):
            s = 0.0
            for w in q:
                f = tf.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            out[i] = s
        return out


def minmax(x):
    lo, hi = float(np.min(x)), float(np.max(x))
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


def embed(texts, query=False):
    from fastembed import TextEmbedding
    m = TextEmbedding(EMBED_MODEL)
    if query:
        texts = ["Represent this sentence for searching relevant passages: " + t for t in texts]
    v = np.array(list(m.embed(texts)))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def pools(corpus, queries, k=K, doc_vecs=None, q_vecs=None):
    docs = [doc_text(s) for s in corpus]
    bm = BM25([tokens(d) for d in docs])
    doc_vecs = embed(docs) if doc_vecs is None else doc_vecs
    q_vecs = embed([q["query"] for q in queries], query=True) if q_vecs is None else q_vecs
    out = []
    for qi, q in enumerate(queries):
        s_bm = minmax(bm.scores(tokens(q["query"])))
        s_de = minmax(doc_vecs @ q_vecs[qi])
        s = 0.5 * s_bm + 0.5 * s_de
        top = np.argsort(-s, kind="stable")[:k]
        out.append({"qid": q["qid"], "candidates": [corpus[i]["sid"] for i in top],
                    "hybrid": [round(float(s[i]), 4) for i in top],
                    "bm25": [round(float(s_bm[i]), 4) for i in top],
                    "dense": [round(float(s_de[i]), 4) for i in top],
                    "seed_in_pool": q.get("seed_sid") in {corpus[i]["sid"] for i in top}})
    return out


def main():
    corpus = read_jsonl(DATA / "corpus.jsonl")
    queries = read_jsonl(DATA / "queries.jsonl")
    res = pools(corpus, queries)
    with (DATA / "pools.jsonl").open("w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    print(f"{len(res)} pools of {K}; seed server in its own pool: {sum(r['seed_in_pool'] for r in res)}/{len(res)}")


if __name__ == "__main__":
    main()
