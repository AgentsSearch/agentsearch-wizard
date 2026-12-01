FROM python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
# python:3.12-slim, pulled 2026-11-29, plus uv 0.11.7.
COPY --from=ghcr.io/astral-sh/uv@sha256:240fb85ab0f263ef12f492d8476aa3a2e4e1e333f7d67fbdd923d00a506a516a /uv /uvx /usr/local/bin/
# cryptography 47 and later die with SIGILL (exit 132) inside this Docker Desktop VM on Apple silicon.
# 46.0.3 works. The constraint applies to every uvx install.
RUN printf 'cryptography<47\n' > /etc/uv-constraints.txt && useradd -m -u 1000 runner
ENV UV_NO_PROGRESS=1 UV_PYTHON_DOWNLOADS=never UV_CONSTRAINT=/etc/uv-constraints.txt
USER runner
WORKDIR /home/runner
