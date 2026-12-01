"""Which tools the executor may call.

Self-hosted servers run in a throwaway container, so local writes are harmless.
We still hide tools that send things to the outside world.
Remote servers we don't host are read-only: any tool whose name or annotations
suggest a write is hidden. The MCP spec says annotations from untrusted servers
are only hints, so a tool must pass both the annotation check and the name check.
"""
import re

WRITE_VERBS = (
    "create", "delete", "remove", "update", "edit", "modify", "set", "put", "patch", "post",
    "send", "write", "add", "insert", "upsert", "publish", "upload", "submit", "pay", "transfer",
    "buy", "purchase", "order", "book", "reserve", "cancel", "archive", "move", "rename", "invite",
    "share", "deploy", "execute", "run", "trigger", "start", "stop", "restart", "approve", "reject",
    "assign", "merge", "close", "open", "register", "subscribe", "unsubscribe", "mint", "swap",
    "sign", "tweet", "email", "sms", "notify", "message", "comment", "reply", "like", "follow",
    "save", "store", "commit", "push", "drop", "truncate", "reset", "revoke", "grant", "install",
)
EXTERNAL_SEND = (
    "send", "post", "publish", "tweet", "email", "sms", "notify", "message", "webhook", "pay",
    "transfer", "purchase", "buy", "order", "book", "invite", "share", "upload", "submit", "mint",
    "swap", "sign", "comment", "reply",
)


def _words(name):
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [w for w in re.split(r"[^a-zA-Z0-9]+", s.lower()) if w]


def _ann(tool, key_snake, key_camel):
    a = tool.get("annotations") or {}
    if key_snake in a:
        return a[key_snake]
    return a.get(key_camel)


def allowed(tool, kind):
    """tool: dict with name and optional annotations. kind: 'stdio' or 'remote'."""
    words = _words(tool.get("name", ""))
    if kind == "remote":
        if _ann(tool, "destructive_hint", "destructiveHint") is True:
            return False
        if _ann(tool, "read_only_hint", "readOnlyHint") is False and tool.get("annotations"):
            # an explicit "not read-only" only counts if the server sent annotations at all
            return False
        return not any(w in WRITE_VERBS for w in words)
    return not any(w in EXTERNAL_SEND for w in words)


def visible_tools(tools, kind):
    keep = [t for t in tools if allowed(t, kind)]
    return keep, len(tools) - len(keep)
