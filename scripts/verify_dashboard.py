"""
Check that every Prometheus query used by the Grafana dashboard is valid PromQL
and returns real data (catches blank panels / typos).

    python scripts\\verify_dashboard.py
"""

import json
import sys
import urllib.parse
import urllib.request

PROM = "http://localhost:9090"
DASHBOARD = "monitoring/grafana/dashboards/ragops-overview.json"


def query(expr):
    url = f"{PROM}/api/v1/query?" + urllib.parse.urlencode({"query": expr})
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            body = json.load(r)
        return body["status"], len(body["data"]["result"]), None
    except urllib.error.HTTPError as exc:
        return "error", 0, json.load(exc).get("error")


def main():
    dash = json.load(open(DASHBOARD, encoding="utf-8"))
    bad = empty = 0
    for panel in dash["panels"]:
        for t in panel.get("targets", []):
            if t.get("datasource", {}).get("type") != "prometheus":
                continue
            expr = t["expr"].replace("$__rate_interval", "1m")
            status, n, err = query(expr)
            mark = "OK   " if status == "success" and n else ("EMPTY" if status == "success" else "ERROR")
            bad += mark == "ERROR"
            empty += mark == "EMPTY"
            print(f"{mark} {n:3d} series | {panel['title']} | {t.get('legendFormat', '')} {err or ''}")
    print(f"\n{bad} invalid queries, {empty} queries without data")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
