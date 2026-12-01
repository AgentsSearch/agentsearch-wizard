# MCP discovery sandbox

Starts MCP servers in locked-down Docker containers or connects to their public remote endpoints. It asks only for `initialize` and `tools/list`. It never calls a tool. No LLM or paid API is used.

## What it measures

For each server it records whether it starts and answers the MCP handshake. It also records the tools it lists. When it fails, it records why. This is the first gate for execution-grounded labels. A server that cannot list its tools cannot be probed or run on a task.

## Files

- `images/node/Dockerfile`, `images/python/Dockerfile`: runner images, pinned by digest (see below).
- `discover.py`: the discovery client (official MCP Python SDK 2.3.0).
- `make_report.py`: turns `runs/results_*.jsonl` into the tables in `REPORT.md`.
- `runs/targets_*.jsonl`: inputs. `runs/results_*.jsonl`: one JSON line per server.
- `../corpus/scripts/registry_build.py`: builds the server table and draws the seeded samples from the registry crawl.
- `../corpus/scripts/map_march_github.py`, `../corpus/scripts/march_repo_contents.py`: map the 65 March servers with GitHub sources to installable packages.

## Base images (pulled 29 November 2026)

| Image | Digest |
|---|---|
| node:22-slim | sha256:be979e5523c76fa4d5ca4ebd3099078f220aa47ec39c48ad5b5df9314debd6eb |
| python:3.12-slim | sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 |
| ghcr.io/astral-sh/uv:0.11.7 | sha256:240fb85ab0f263ef12f492d8476aa3a2e4e1e333f7d67fbdd923d00a506a516a |

The Python image pins `cryptography<47` for every install. Versions 47 to 50 die with SIGILL (exit 132) inside this Docker Desktop VM on Apple silicon. 46.0.3 works.

## Container hardening

Every stdio server runs with:

```
docker run -i --memory 448m --memory-swap 448m --cpus 1 --pids-limit 256 \
  --cap-drop ALL --security-opt no-new-privileges --log-driver none <image> <command>
```

- Non-root: `node` (uid 1000) in the Node image, `runner` (uid 1000) in the Python image, `--user 65534:65534` for OCI images.
- No host mounts. No host environment. The only `-e` values are non-secret defaults declared in the registry entry.
- Network is on, because packages download at start.
- Containers are removed with `docker rm -f` after each run. The run reads the exit code and the OOM flag first. OCI images are removed after use. Images over 1.5 GB are skipped.
- The sweep stops if the Mac has less than 6 GB free.
- Memory is 448 MB rather than 1 GB. The Docker VM on this Mac has 970 MB in total. Three other containers run in it. Servers killed for memory are retried one at a time at 768 MB (`results_*_oomretry.jsonl`).

Commands per runtime: `npx -y <package>@<version>` for npm, `uvx <package>==<version>` for PyPI and the image itself for OCI. Only `packageArguments` with a fixed value or default are passed. Registry `runtimeArguments` are never passed, because for OCI they are docker flags such as mounts.

Two retries, both recorded in the result line:
- uvx: when the package's executable has a different name, retry once with the executable uvx lists (`retried_with_exe`).
- uvx: when a server written for MCP SDK 1.x breaks under SDK 2.x (its `mcp>=1` has no upper bound), retry once with `--with "mcp<2"` (`retried_with_mcp_v1`).

Remotes: one connection per host at a time, 20 s timeout, generic User-Agent `mcp-discovery/0.1`. No credentials are ever sent. A 401 or 403 is recorded as `auth_required`. It is not worked around. Two fallbacks apply. A server declared as SSE that answers plain JSON is retried as streamable HTTP. A redirect to the same site (for example `www.`) is followed once.

Smithery's hosted proxy shut down on 31 October 2026. Remotes on `run.tools` or `server.smithery.ai` are never contacted. They are recorded as `provider_shutdown` and left out of the remote rate.

Concurrency: at most 2 containers and 2 remote connections at once (4 overall).

## Reproduce

```
cd sandbox
docker build -t mcpsandbox/node:1 images/node
docker build -t mcpsandbox/python:1 images/python
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python mcp==2.3.0 httpx
# registry crawl: pages of https://registry.modelcontextprotocol.io/v0/servers?limit=100 saved to corpus/registry_2026-11-29/raw/
cd ../corpus && python3 -I scripts/registry_build.py registry_2026-11-29/raw registry_2026-11-29 ../sandbox/runs && cd ../sandbox
.venv/bin/python -I discover.py runs/targets_a.jsonl runs/results_a.jsonl
.venv/bin/python -I discover.py runs/targets_b.jsonl runs/results_b.jsonl --stdio-par 2 --remote-par 0
.venv/bin/python -I discover.py runs/targets_c.jsonl runs/results_c.jsonl --stdio-par 0 --remote-par 2
.venv/bin/python -I make_report.py
```

Results depend on the day. Remote servers come and go. Packages get new releases. Upstream services change.
