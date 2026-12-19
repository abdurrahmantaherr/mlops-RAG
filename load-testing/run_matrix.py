"""
Load-test matrix: 1, 2 and 4 replicas x 1, 10, 25, 50, 100 concurrent users.

For every replica count the stateless services (gateway, embedding, retrieval,
generation) are scaled with `docker compose up --scale`, the runner waits until
every replica is healthy and visible to Prometheus, then runs Locust (in Docker)
for each user level while sampling `docker stats` for CPU / memory.

Results:
    load-testing/results/matrix/<label>_r<replicas>_u<users>_stats.csv   (raw Locust CSVs)
    load-testing/results/matrix/<label>_summary.csv                      (one row per run)

Usage (PowerShell, project root):
    python load-testing\\run_matrix.py --llm-mode mock                 # infrastructure test (simulated LLM)
    python load-testing\\run_matrix.py --replicas 1 --users 1 --duration 180 --llm-mode groq --label real
Only the Python standard library is used (no compiled packages needed on Windows).
"""

import argparse
import csv
import json
import os
import pathlib
import re
import statistics
import subprocess
import threading
import time
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "load-testing" / "results" / "matrix"
SCALED = ["gateway", "embedding", "retrieval", "generation"]
PROM = "http://localhost:9090"


def sh(cmd, env=None, check=True, capture=True):
    print("  $", " ".join(cmd))
    return subprocess.run(cmd, cwd=ROOT, env=env, check=check, text=True,
                          capture_output=capture, encoding="utf-8", errors="replace")


def prom(expr):
    url = f"{PROM}/api/v1/query?" + urllib.parse.urlencode({"query": expr})
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)["data"]["result"]


def scale(replicas, env):
    args = ["docker", "compose", "up", "-d", "--no-build", "--remove-orphans"]
    for s in SCALED:
        args += ["--scale", f"{s}={replicas}"]
    sh(args, env=env)
    # wait until every replica is healthy and scraped by Prometheus
    deadline = time.time() + 240
    while time.time() < deadline:
        out = sh(["docker", "compose", "ps", "--format", "json"] + SCALED, check=False).stdout
        out = out.strip()
        rows = json.loads(out) if out.startswith("[") else \
            [json.loads(line) for line in out.splitlines() if line.strip().startswith("{")]
        healthy = sum(1 for r in rows if r.get("Health") == "healthy")
        try:
            up = sum(int(float(r["value"][1])) for r in prom(f'up{{job=~"{"|".join(SCALED)}"}}'))
        except Exception:
            up = 0
        if healthy == replicas * len(SCALED) and up == replicas * len(SCALED):
            print(f"  all {healthy} replicas healthy, {up} scraped")
            return
        time.sleep(5)
    raise RuntimeError("replicas did not become healthy in time")


class StatsSampler(threading.Thread):
    """Samples `docker stats` (CPU %, memory) for the project's containers."""

    def __init__(self):
        super().__init__(daemon=True)
        self.samples = []  # list of {container: (cpu_pct, mem_bytes)}
        self._stop = threading.Event()

    def run(self):
        while not self._stop.is_set():
            out = subprocess.run(
                ["docker", "stats", "--no-stream", "--format", "{{json .}}"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            ).stdout
            snap = {}
            for line in out.splitlines():
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                name = d["Name"]
                if not name.startswith("rag-ops2-") or "locust" in name:
                    continue
                cpu = float(d["CPUPerc"].strip("%") or 0)
                snap[name] = (cpu, parse_mem(d["MemUsage"].split("/")[0].strip()))
            if snap:
                self.samples.append(snap)
            self._stop.wait(2)

    def stop(self):
        self._stop.set()
        self.join(timeout=15)

    def summary(self):
        """Average CPU% and memory per service group across samples."""
        groups = {}
        for snap in self.samples:
            per = {}
            for name, (cpu, mem) in snap.items():
                svc = re.sub(r"^rag-ops2-|-\d+$", "", name)
                svc = "qdrant" if svc.startswith("qdrant") else svc
                c, m = per.get(svc, (0.0, 0.0))
                per[svc] = (c + cpu, m + mem)
            for svc, (c, m) in per.items():
                groups.setdefault(svc, []).append((c, m))
        return {svc: (statistics.mean(c for c, _ in v), statistics.mean(m for _, m in v))
                for svc, v in groups.items()}


def parse_mem(text):
    m = re.match(r"([\d.]+)\s*([KMG]i?B|B)", text)
    if not m:
        return 0.0
    mult = {"B": 1, "KiB": 1024, "MiB": 1024 ** 2, "GiB": 1024 ** 3, "KB": 1e3, "MB": 1e6, "GB": 1e9}
    return float(m.group(1)) * mult[m.group(2)]


def replica_distribution(service, endpoint, window_s):
    # Monitoring problems must never lose a load-test result: retry, then record "unavailable".
    for attempt in range(3):
        try:
            res = prom(f'sum by (instance) (increase(ragops_http_requests_total{{service="{service}",endpoint="{endpoint}"}}[{window_s}s]))')
            return {r["metric"]["instance"]: round(float(r["value"][1])) for r in res}
        except Exception as exc:
            print(f"    prometheus query failed ({exc!r}), attempt {attempt + 1}/3")
            time.sleep(5)
    return {"unavailable": True}


def run_locust(label, replicas, users, duration, env):
    prefix = f"results/matrix/{label}_r{replicas}_u{users}"
    spawn = max(1, users // 5)
    sampler = StatsSampler()
    sampler.start()
    t0 = time.time()
    proc = sh(["docker", "compose", "run", "--rm", "-e", f"LOCUST_PACING={env.get('LOCUST_PACING', '')}",
               "locust", "-f", "locustfile.py", "--host", "http://loadbalancer:8000",
               "--headless", "-u", str(users), "-r", str(spawn), "-t", f"{duration}s",
               "--csv", prefix, "--only-summary", "--stop-timeout", "30"], env=env, check=False)
    window = int(time.time() - t0) + 5
    sampler.stop()
    time.sleep(6)  # let Prometheus scrape the final counters
    replicas_seen = proc.stdout.strip().splitlines()[-1] if proc.stdout else ""
    return prefix, sampler.summary(), window, replicas_seen


def read_aggregated(prefix):
    path = ROOT / "load-testing" / f"{prefix}_stats.csv"
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["Name"] == "Aggregated":
                return row
    raise RuntimeError(f"no Aggregated row in {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicas", default="1,2,4")
    ap.add_argument("--users", default="1,10,25,50,100")
    ap.add_argument("--duration", type=int, default=60)
    ap.add_argument("--llm-mode", choices=["mock", "groq"], default="mock")
    ap.add_argument("--label", default=None)
    ap.add_argument("--pacing", default="", help="seconds between a user's requests (constant pacing)")
    ap.add_argument("--cooldown", type=int, default=10)
    args = ap.parse_args()

    label = args.label or args.llm_mode
    RESULTS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, LLM_MODE=args.llm_mode, LOCUST_PACING=args.pacing)
    summary_path = RESULTS / f"{label}_summary.csv"
    fields = ["llm_mode", "replicas", "users", "duration_s", "total_requests", "failed_requests",
              "error_rate_pct", "avg_ms", "median_ms", "p95_ms", "p99_ms", "max_ms", "rps",
              "cpu_total_pct", "mem_total_mb", "cpu_by_service", "mem_mb_by_service",
              "gateway_replica_requests", "embedding_replica_requests", "started_at"]
    new_file = not summary_path.exists()

    with open(summary_path, "a", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        if new_file:
            writer.writeheader()
        for replicas in [int(x) for x in args.replicas.split(",")]:
            print(f"\n=== {replicas} replica(s) per service, LLM_MODE={args.llm_mode}")
            scale(replicas, env)
            time.sleep(10)
            for users in [int(x) for x in args.users.split(",")]:
                started = time.strftime("%Y-%m-%dT%H:%M:%S")
                print(f"--- replicas={replicas} users={users}")
                prefix, res, window, seen = run_locust(label, replicas, users, args.duration, env)
                agg = read_aggregated(prefix)
                total = int(agg["Request Count"])
                failed = int(agg["Failure Count"])
                row = {
                    "llm_mode": args.llm_mode, "replicas": replicas, "users": users,
                    "duration_s": args.duration, "total_requests": total, "failed_requests": failed,
                    "error_rate_pct": round(100 * failed / total, 2) if total else 0,
                    "avg_ms": round(float(agg["Average Response Time"]), 1),
                    "median_ms": agg["Median Response Time"], "p95_ms": agg["95%"],
                    "p99_ms": agg["99%"], "max_ms": round(float(agg["Max Response Time"]), 1),
                    "rps": round(float(agg["Requests/s"]), 2),
                    "cpu_total_pct": round(sum(c for c, _ in res.values()), 1),
                    "mem_total_mb": round(sum(m for _, m in res.values()) / 2 ** 20, 1),
                    "cpu_by_service": json.dumps({k: round(c, 1) for k, (c, _) in sorted(res.items())}),
                    "mem_mb_by_service": json.dumps({k: round(m / 2 ** 20, 1) for k, (_, m) in sorted(res.items())}),
                    "gateway_replica_requests": json.dumps(replica_distribution("gateway", "/ask", window)),
                    "embedding_replica_requests": json.dumps(replica_distribution("embedding", "/embed", window)),
                    "started_at": started,
                }
                writer.writerow(row)
                out.flush()
                print(f"    {total} req, {failed} failed, avg {row['avg_ms']} ms, p95 {row['p95_ms']} ms, "
                      f"{row['rps']} req/s, CPU {row['cpu_total_pct']}%, gateway split {row['gateway_replica_requests']}")
                time.sleep(args.cooldown)
    print(f"\nSummary written to {summary_path}")


if __name__ == "__main__":
    main()

