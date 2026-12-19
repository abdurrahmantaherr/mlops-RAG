"""
Show every log line (all services) for one request ID, from Loki.

    python scripts\\trace_request.py <request-id> [--hours 6]

The gateway returns the ID in the X-Request-ID header and the "request_id"
field of /ask responses; it is forwarded to retrieval, embedding and generation.
"""

import argparse
import json
import time
import urllib.parse
import urllib.request

LOKI = "http://localhost:3100"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("request_id")
    ap.add_argument("--hours", type=float, default=6)
    args = ap.parse_args()

    now = time.time_ns()
    params = {
        "query": f'{{compose_project="rag-ops2"}} |= "{args.request_id}"',
        "start": str(now - int(args.hours * 3600 * 1e9)),
        "end": str(now),
        "limit": "200",
        "direction": "forward",
    }
    url = f"{LOKI}/loki/api/v1/query_range?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=15) as r:
        data = json.load(r)["data"]["result"]

    lines = []
    for stream in data:
        for ts, line in stream["values"]:
            lines.append((int(ts), stream["stream"].get("service", "?"), line))
    for ts, service, line in sorted(lines):
        print(f"{service:13s} {line[:300]}")
    print(f"\n{len(lines)} log lines for request {args.request_id}")


if __name__ == "__main__":
    main()
