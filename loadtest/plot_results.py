"""Builds comparison graphs + summary.csv from Locust CSVs and docker-stats samples (actual measurements only)."""
import argparse
import pathlib
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="mock", help="mock | real (separate result folders)")
ap.add_argument("--results", default=str(pathlib.Path(__file__).parent / "results"))
args = ap.parse_args()
root = pathlib.Path(args.results) / args.mode
plots = root / "plots"
plots.mkdir(parents=True, exist_ok=True)

rows = []
for stats in sorted(p for p in root.glob("replicas_*/users_*_stats.csv") if "docker" not in p.name):
    n = int(re.search(r"replicas_(\d+)", str(stats)).group(1))
    u = int(re.search(r"users_(\d+)_stats", stats.name).group(1))
    df = pd.read_csv(stats)
    agg = df[df["Name"] == "Aggregated"].iloc[0]
    reqs, fails = agg["Request Count"], agg["Failure Count"]
    row = dict(replicas=n, users=u, requests=reqs, rps=agg["Requests/s"], avg_ms=agg["Average Response Time"],
               p50_ms=agg["50%"], p95_ms=agg["95%"], p99_ms=agg["99%"], error_pct=100 * fails / max(reqs, 1))
    ds = stats.with_name(f"users_{u}_docker_stats.csv")
    if ds.exists():
        d = pd.read_csv(ds, header=None, names=["ts", "container", "cpu", "mem"])
        d["cpu"] = d["cpu"].str.rstrip("%").astype(float)
        d["mem_mib"] = d["mem"].str.split("/").str[0].str.strip().map(
            lambda s: float(re.sub(r"[A-Za-z]+", "", s)) * {"GiB": 1024, "MiB": 1, "KiB": 1 / 1024, "B": 1 / 1048576}[re.sub(r"[\d.]+", "", s)])
        for svc in ("gateway", "retrieval", "embedding", "generation", "qdrant"):
            # container names look like <project>-<service>-<index>; the project name may contain dashes
            s = d[d["container"].str.contains(rf"-{svc}-\d+$", regex=True)]
            if len(s):
                per_ts = s.groupby("ts").agg(cpu=("cpu", "sum"), mem=("mem_mib", "sum"))  # all replicas of the tier
                row[f"{svc}_cpu_pct"] = per_ts["cpu"].mean()
                row[f"{svc}_mem_mib"] = per_ts["mem"].mean()
    rows.append(row)

if not rows:
    sys.exit(f"no results under {root}")
summary = pd.DataFrame(rows).sort_values(["replicas", "users"])
summary.to_csv(root / "summary.csv", index=False)
print(summary.round(1).to_string(index=False))


def line(metric, ylabel, fname, title):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for n, g in summary.groupby("replicas"):
        ax.plot(g["users"], g[metric], marker="o", label=f"{n} replica(s)")
    ax.set_xlabel("Concurrent users"); ax.set_ylabel(ylabel); ax.set_title(f"{title} [{args.mode} LLM]")
    ax.set_xscale("symlog", linthresh=10); ax.set_xticks(sorted(summary["users"].unique()))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(plots / fname, dpi=140); plt.close(fig)


line("rps", "Requests / second", "throughput.png", "Throughput")
line("avg_ms", "Average latency (ms)", "latency_avg.png", "Average latency")
line("p95_ms", "P95 latency (ms)", "latency_p95.png", "P95 latency")
line("error_pct", "Error rate (%)", "error_rate.png", "Error rate")

cpu_cols = [c for c in summary.columns if c.endswith("_cpu_pct")]
if cpu_cols:
    peak = summary[summary["users"] == summary["users"].max()].set_index("replicas")
    for kind, suffix, label in (("cpu", "_cpu_pct", "CPU (% of one core, summed over replicas)"), ("mem", "_mem_mib", "Memory (MiB, summed over replicas)")):
        cols = [c for c in summary.columns if c.endswith(suffix)]
        ax = peak[cols].rename(columns=lambda c: c.replace(suffix, "")).plot(kind="bar", figsize=(7, 4.2))
        ax.set_ylabel(label); ax.set_title(f"Resource use at {int(summary['users'].max())} users [{args.mode} LLM]")
        ax.set_xlabel("Replicas per tier"); ax.grid(alpha=.3, axis="y")
        plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(plots / f"{kind}_peak.png", dpi=140); plt.close()
print("plots written to", plots)
