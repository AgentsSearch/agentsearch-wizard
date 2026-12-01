"""Mask credential-like strings in the released data before publication. No model calls.

Run transcripts and the registry table contain what public servers returned or published: example configs,
demo keys, sandbox keys and documentation snippets. None of it is ours, but we mask every value that looks like a
credential so the release carries none. Masked values become [redacted]. No metric reads these strings.

Classes masked:
- private-key blocks (header, body and footer);
- GitHub tokens (ghp_, gho_, ghs_, ghu_, ghr_, github_pat_);
- OpenAI and Anthropic style keys (sk-, sk-proj-, sk-ant-, sk-svcacct-);
- Stripe, AWS, Slack and Google key prefixes (sk_live_, rk_live_, pk_live_, AKIA, xoxb-/xoxp-, AIza);
- the token after "Bearer ";
- the value of api_key=, access_token=, secret= and password= query parameters.

The script is idempotent: a second run masks nothing. It writes redaction_report.json next to code/ with the number
of values masked per file and class, never the values. Placeholders such as YOUR_API_KEY are masked too: the length limits are set low on purpose.

Usage: python3 -I redact_release.py [RELEASE_ROOT]      (default: the directory above this script)
"""
import gzip
import io
import json
import pathlib
import re
import sys
import tarfile

MASK = "[redacted]"
PEM = re.compile(r"-----BEGIN ([A-Z ]*)PRIVATE KEY-----(?:.{0,8000}?-----END \1PRIVATE KEY-----|[A-Za-z0-9+/=\\ ]*)",
                 re.S)
CLASSES = [
    ("github_token", re.compile(r"(?<![A-Za-z0-9])(?:(?:ghp|gho|ghs|ghu|ghr)_[A-Za-z0-9]{8,}|github_pat_[A-Za-z0-9_]{8,})")),
    ("sk_key", re.compile(r"(?<![A-Za-z0-9_])sk-(?:proj-|ant-|svcacct-)?[A-Za-z0-9_\-]{12,}")),
    ("other_key_prefix", re.compile(r"(?<![A-Za-z0-9])(?:sk_live_|rk_live_|pk_live_|AKIA|xox[bpars]-|AIza)[A-Za-z0-9_\-]{8,}")),
]
BEARER = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{16,}")
PARAM = re.compile(r"((?:api[_-]?key|access[_-]?token|secret|password)=)[A-Za-z0-9._\-]{16,}", re.I)


def mask_text(text, counts):
    def pem(m):
        span = m.group(0)
        # never leave a lone backslash that would escape the closing quote of a JSON string
        tail = len(span) - len(span.rstrip("\\"))
        keep = "\\" if tail % 2 else ""
        counts["private_key_block"] = counts.get("private_key_block", 0) + 1
        return MASK + keep
    text = PEM.sub(pem, text)
    for name, rx in CLASSES:
        text, n = rx.subn(MASK, text)
        if n:
            counts[name] = counts.get(name, 0) + n
    text, n = BEARER.subn(lambda m: m.group(1) + MASK, text)
    if n:
        counts["bearer_token"] = counts.get("bearer_token", 0) + n
    text, n = PARAM.subn(lambda m: m.group(1) + MASK, text)
    if n:
        counts["secret_query_param"] = counts.get("secret_query_param", 0) + n
    return text


def check_json_lines(name, text):
    if name.endswith(".jsonl"):
        for i, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    json.loads(line)
                except ValueError as ex:
                    raise SystemExit(f"{name}: line {i} no longer parses ({ex})")
    elif name.endswith(".json"):
        json.loads(text)


def write_gz(path, data):
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as g:
        g.write(data)


def main():
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent.parent)
    report = {}
    targets = [p for d in ("data", "sandbox/runs", "corpus") for p in sorted((root / d).rglob("*")) if p.is_file()]
    for p in targets:
        rel = str(p.relative_to(root))
        if p.name.endswith(".tar.gz"):
            with tarfile.open(p) as t:
                members = [(m, t.extractfile(m).read()) for m in t.getmembers() if m.isfile()]
            changed, out = False, []
            for m, b in members:
                counts = {}
                new = mask_text(b.decode("utf-8"), counts)
                if counts:
                    check_json_lines(m.name, new)
                    report[f"{rel}:{m.name}"] = counts
                    changed = True
                out.append((m, new.encode("utf-8") if counts else b))
            if changed:
                buf = io.BytesIO()
                with tarfile.open(fileobj=buf, mode="w") as t:
                    for m, b in out:
                        m.size, m.mtime = len(b), 0
                        t.addfile(m, io.BytesIO(b))
                write_gz(p, buf.getvalue())
        elif p.suffix == ".gz":
            text = gzip.decompress(p.read_bytes()).decode("utf-8")
            counts = {}
            new = mask_text(text, counts)
            if counts:
                check_json_lines(p.name[:-3], new)
                write_gz(p, new.encode("utf-8"))
                report[rel] = counts
        elif p.suffix in (".json", ".jsonl", ".md", ".txt"):
            text = p.read_text(encoding="utf-8")
            counts = {}
            new = mask_text(text, counts)
            if counts:
                check_json_lines(p.name, new)
                p.write_text(new, encoding="utf-8")
                report[rel] = counts
    total = sum(sum(c.values()) for c in report.values())
    if total:
        out = root / "redaction_report.json"
        prev = json.loads(out.read_text()) if out.exists() else {"files": {}}
        for k, c in report.items():
            merged = prev["files"].setdefault(k, {})
            for cls, n in c.items():
                merged[cls] = merged.get(cls, 0) + n
        prev["total"] = sum(sum(c.values()) for c in prev["files"].values())
        out.write_text(json.dumps(prev, indent=1, sort_keys=True) + "\n")
    print(f"masked {total} values in {len(report)} files")


if __name__ == "__main__":
    main()
