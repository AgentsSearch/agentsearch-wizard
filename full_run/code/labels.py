"""Make the human-labelling sample and a self-contained local labelling page.

The sample is 150 runs by the reference executor, stratified by the reference
judge's score so all five levels are represented. Labellers see what the judge
saw: the request, the tool calls with outputs and the final answer. They never
see the server's identity or any judge's score.

Usage: .venv/bin/python -I labels.py [--n 150]
Writes data/label_sample.jsonl and data/label_page.html.
Open the page in a browser, label, then press "Download CSV" and save it as
data/human_labels.csv.
"""
import argparse
import collections
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import DATA, REFERENCE, read_jsonl  # noqa: E402
from judge import RUBRIC, transcript_text  # noqa: E402

SEED = 0


def sample(runs, judgments, n, seed=SEED):
    ref = {(j["qid"], j["sid"], j["executor"]): j["score"] for j in judgments
           if j["judge"] == REFERENCE and j["score"] is not None}
    pool = [r for r in runs if r["executor"] == REFERENCE and (r["qid"], r["sid"], r["executor"]) in ref]
    by = collections.defaultdict(list)
    for r in sorted(pool, key=lambda r: (r["qid"], r["sid"])):
        by[ref[(r["qid"], r["sid"], r["executor"])]].append(r)
    rng = random.Random(seed)
    for v in by.values():
        rng.shuffle(v)
    out, levels = [], sorted(by)
    while len(out) < n and any(by.values()):
        for s in levels:
            if by[s] and len(out) < n:
                out.append(by[s].pop())
    rng.shuffle(out)
    return out


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Run labelling</title>
<style>
:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6a65;--card:#fff;--line:#e4e1d8;--accent:#2f5d8a}
@media (prefers-color-scheme:dark){:root{--bg:#171716;--fg:#ecebe6;--muted:#a09e97;--card:#21211f;--line:#383733;--accent:#8db4dc}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}
main{max-width:860px;margin:0 auto;padding:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:16px;margin:12px 0}
pre{white-space:pre-wrap;word-break:break-word;font:13px/1.45 ui-monospace,monospace;max-height:420px;overflow:auto;margin:0}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);margin:0 0 6px}
button{font:inherit;padding:8px 14px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
button.on{background:var(--accent);color:#fff;border-color:var(--accent)}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
textarea{width:100%;box-sizing:border-box;font:inherit;padding:8px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg)}
.muted{color:var(--muted)}
</style></head><body><main>
<p class="muted">Run <b id="pos"></b> of <b id="tot"></b>. Labelled: <b id="done"></b>. Your progress is saved in this browser.</p>
<div class="row"><button id="prev">Previous</button><button id="next">Next</button>
<button id="nextun">Next unlabelled</button><button id="dl">Download CSV</button>
<label class="muted">Labeller initials <input id="who" size="4"></label></div>
<div class="card"><h2>Request</h2><pre id="q"></pre></div>
<div class="card"><h2>Tool calls and outputs</h2><pre id="t"></pre></div>
<div class="card"><h2>Final answer</h2><pre id="f"></pre></div>
<div class="card"><h2>Your score</h2><div class="row" id="btns"></div>
<p><textarea id="note" rows="2" placeholder="Optional note"></textarea></p>
<details><summary>Rubric</summary><pre id="rub"></pre></details></div>
</main><script>
const ITEMS = __ITEMS__; const RUB = __RUBRIC__;
let st = {}; try { st = JSON.parse(localStorage.getItem("labels_v1") || "{}"); } catch (e) {}
let i = 0;
function save(){ try { localStorage.setItem("labels_v1", JSON.stringify(st)); } catch (e) {} }
function show(){
  const it = ITEMS[i], s = st[it.id] || {};
  document.getElementById("pos").textContent = i + 1; document.getElementById("tot").textContent = ITEMS.length;
  document.getElementById("done").textContent = Object.values(st).filter(x => x.score).length;
  document.getElementById("q").textContent = it.query; document.getElementById("t").textContent = it.tools;
  document.getElementById("f").textContent = it.final; document.getElementById("note").value = s.note || "";
  const b = document.getElementById("btns"); b.innerHTML = "";
  for (let k = 1; k <= 5; k++) { const e = document.createElement("button"); e.textContent = k;
    if (s.score === k) e.className = "on";
    e.onclick = () => { st[it.id] = {...(st[it.id] || {}), score: k}; save(); show(); }; b.appendChild(e); }
}
document.getElementById("note").oninput = e => { const id = ITEMS[i].id; st[id] = {...(st[id] || {}), note: e.target.value}; save(); };
document.getElementById("prev").onclick = () => { i = Math.max(0, i - 1); show(); };
document.getElementById("next").onclick = () => { i = Math.min(ITEMS.length - 1, i + 1); show(); };
document.getElementById("nextun").onclick = () => { const j = ITEMS.findIndex(x => !(st[x.id] || {}).score); if (j >= 0) { i = j; show(); } };
document.getElementById("dl").onclick = () => {
  const who = document.getElementById("who").value.replace(/[^A-Za-z]/g, "");
  const esc = v => '"' + String(v ?? "").replace(/"/g, '""') + '"';
  const rows = [["id","labeller","score","note"].join(",")].concat(ITEMS.map(x => [x.id, who, (st[x.id]||{}).score || "", (st[x.id]||{}).note || ""].map(esc).join(",")));
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([rows.join("\\n")], {type: "text/csv"}));
  a.download = "human_labels" + (who ? "_" + who : "") + ".csv"; a.click(); };
document.getElementById("rub").textContent = RUB; show();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    a = ap.parse_args()
    runs = read_jsonl(DATA / "runs.jsonl")
    judgments = read_jsonl(DATA / "judgments.jsonl")
    queries = {q["qid"]: q["query"] for q in read_jsonl(DATA / "queries.jsonl")}
    picked = sample(runs, judgments, a.n)
    items = []
    with (DATA / "label_sample.jsonl").open("w") as f:
        for k, r in enumerate(picked):
            lid = f"L{k:03d}"
            f.write(json.dumps({"id": lid, "qid": r["qid"], "sid": r["sid"], "executor": r["executor"]}) + "\n")
            tr, final = transcript_text(r)
            items.append({"id": lid, "query": queries[r["qid"]], "tools": tr, "final": final})
    page = PAGE.replace("__ITEMS__", json.dumps(items).replace("</", "<\\/")).replace(
        "__RUBRIC__", json.dumps(RUBRIC).replace("</", "<\\/"))
    (DATA / "label_page.html").write_text(page)
    print(f"{len(items)} items -> {DATA / 'label_page.html'}")


if __name__ == "__main__":
    main()
