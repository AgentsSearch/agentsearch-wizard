# Discovery sweep report, 29 November 2026

What this measures: whether a server starts (or answers, for remotes) and lists at least one tool. No tool is called here. Method, hardening and commands are in `README.md`. Tables come from `make_report.py`, which writes `runs/report_tables.md` and `runs/summary.json`.

## Main numbers

| Class | Servers | Usable (1+ tools) | Rate | Wilson 95% CI |
|---|---|---|---|---|
| Registry sample: stdio package, no required secret | 300 | 231 | 77.0% | 71.9% to 81.4% |
| Registry sample: remote, no declared auth | 300 | 175 | 58.3% | 52.7% to 63.8% |
| March GitHub servers, their own remote URL | 63 | 42 | 66.7% | 54.4% to 77.1% |
| March GitHub servers, self-hosted from a published package | 5 | 3 | 60.0% | 23.1% to 88.2% |
| March Smithery servers, vendor's own URL | 2 | 2 | 100.0% | 34.2% to 100.0% |
| March Smithery servers, self-hosted | 6 | 3 | 50.0% | 18.8% to 81.2% |

## Registry

- The official MCP Registry was crawled in full on 29 November 2026 (`../corpus/registry_2026-11-29/`).
- 76,115 live servers from 46,542 namespaces.
- 21,298 have a stdio package with no required secret. 43,280 have only a remote with no declared auth.
- 50 publishers with 50 or more servers each hold 17,126 servers (22.5%). One of them alone is about a fifth of the stdio frame.

## Why servers fail

- **Stdio sample:** needs config 14, exits without a handshake 12, crashes 10, install fails 8, broken package 8, needs a secret 5, others 12.
- **PyPI servers and MCP SDK 2.x:** 16 of 80 broke because they allow any `mcp>=1`. Retrying with `mcp<2` recovered 12.
- **Remote sample:** 97 answered 401 or 403 although the registry declares no auth. Also DNS or connect failures 8, not found 8, server errors 6, others 6.

## Projection to the whole registry

| Frame | Servers in registry | Usable (estimate) | 95% range |
|---|---|---|---|
| Stdio package, no required secret | 21,298 | 16,399 | 15,316 to 17,337 |
| Remote only, no declared auth (Smithery-hosted excluded) | 43,280 | 25,247 | 22,801 to 27,601 |
| Total | 64,578 | 41,646 | 38,118 to 44,938 |

With one server per namespace and mass publishers left out: about 22,700 usable (20,212 to 25,088). A corpus of 1,000 or more is easy to reach.

Mass publishers are more often usable than other servers (stdio 81.1% against 75.2%; remote 89.7% against 50.8%). Their servers are often near-duplicates, so the corpus caps servers per namespace.

## The March servers

- 43 of the 65 March servers with a GitHub link work today, by their own remote URL or a published package.
- Most of those repositories hold only documentation or no longer exist. Only 5 have a package we can self-host.
- The March probes of the 24 Smithery servers went through Smithery's hosted proxy, which no longer exists. 3 were recovered. 2 more need vendor keys.
- 218 registry servers point at Smithery's hosted proxy. They are recorded as `provider_shutdown`, never contacted and left out of the remote rate.

## Deviations from the brief

- Containers get 448 MB, not 1 GB. The Docker VM on this Mac has 970 MB and 2 CPUs. Servers killed for memory were retried at 768 MB.
- `docker rm -f` after reading the exit code, in place of `--rm`, so the OOM flag can be read.
- `cryptography<47` is pinned, because newer versions crash with SIGILL in this VM.

## Limits

- Results depend on the day. Remotes come and go and packages change.
- "Usable" here means the server lists tools. Whether those tools do anything useful is measured by the execution pilot (`../pilot/`).
