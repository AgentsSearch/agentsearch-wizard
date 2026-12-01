import json, sys, time, urllib.request, urllib.parse, os
out = sys.argv[1]
base = "https://registry.modelcontextprotocol.io/v0/servers"
cursor, n, page = None, 0, 0
while True:
    q = {"limit": "100"}
    if cursor: q["cursor"] = cursor
    url = base + "?" + urllib.parse.urlencode(q)
    req = urllib.request.Request(url, headers={"User-Agent": "research-crawler/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.load(r)
    with open(os.path.join(out, f"page{page:04d}.json"), "w") as f:
        json.dump(data, f)
    n += len(data.get("servers", []))
    cursor = data.get("metadata", {}).get("nextCursor")
    page += 1
    if not cursor or not data.get("servers"): break
    time.sleep(0.5)
print("pages", page, "entries", n)
