"""
Comparative graphs from the load-test matrix summary (actual measurements).

Runs inside the locust container (matplotlib is installed there):
    docker compose run --rm --entrypoint python locust plot_results.py results/matrix/mock_summary.csv
Writes PNGs next to the CSV.
"""

import csv
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results/matrix/mock_summary.csv")
rows = list(csv.DictReader(open(path, encoding="utf-8")))
label = path.stem.replace("_summary", "")
replicas = sorted({int(r["replicas"]) for r in rows})


def series(metric, rep):
    pts = sorted((int(r["users"]), float(r[metric])) for r in rows if int(r["replicas"]) == rep)
    return [p[0] for p in pts], [p[1] for p in pts]


charts = [
    ("rps", "Throughput (requests/s)"),
    ("avg_ms", "Average latency (ms)"),
    ("p95_ms", "P95 latency (ms)"),
    ("error_rate_pct", "Error rate (%)"),
    ("cpu_total_pct", "CPU, all stack containers (% of one core)"),
    ("mem_total_mb", "Memory, all stack containers (MB)"),
]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, (metric, title) in zip(axes.flat, charts):
    for rep in replicas:
        x, y = series(metric, rep)
        ax.plot(x, y, marker="o", label=f"{rep} replica(s)")
    ax.set_title(title)
    ax.set_xlabel("Concurrent users")
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 25, 50, 100])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()
fig.suptitle(f"RAGOps load test ({label}) - 1 vs 2 vs 4 replicas", fontsize=14)
fig.tight_layout()
out = path.with_name(f"{label}_comparison.png")
fig.savefig(out, dpi=110)
print("saved", out)

# CPU per service at 100 users
peak = [r for r in rows if int(r["users"]) == max(int(x["users"]) for x in rows)]
if peak:
    fig, ax = plt.subplots(figsize=(10, 5))
    services = sorted({s for r in peak for s in json.loads(r["cpu_by_service"])})
    width = 0.8 / len(peak)
    for i, r in enumerate(sorted(peak, key=lambda r: int(r["replicas"]))):
        cpu = json.loads(r["cpu_by_service"])
        ax.bar([j + i * width for j in range(len(services))], [cpu.get(s, 0) for s in services],
               width=width, label=f"{r['replicas']} replica(s)")
    ax.set_xticks([j + width * (len(peak) - 1) / 2 for j in range(len(services))])
    ax.set_xticklabels(services, rotation=30)
    ax.set_ylabel("CPU % (100 = one core)")
    ax.set_title(f"CPU by service at {peak[0]['users']} users ({label})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = path.with_name(f"{label}_cpu_by_service.png")
    fig.savefig(out, dpi=110)
    print("saved", out)
