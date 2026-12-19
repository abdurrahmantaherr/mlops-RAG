"""
Reliability & fault-tolerance tests (assignment section 9). Uses the simulated
LLM (LLM_MODE=mock) except where the real LLM path matters, so it costs no
Groq quota. Results: reliability/results.json and reliability/results.md

    python scripts\\reliability_tests.py              # all scenarios
    python scripts\\reliability_tests.py --only 2 4   # re-run some; merged into the saved results

Scenarios
  1. Embedding replica fails          -> requests routed to the surviving replica
  2. Gateway replica fails            -> load balancer routes around it
  3. Qdrant node fails                -> retrieval continues (replication factor 2)
  4. LLM API unavailable              -> bounded retries, graceful 503 (no crash)
  5. Invalid document uploaded        -> logged 4xx, ingestion keeps running
  6. Duplicate document uploaded      -> skipped, vector count unchanged
  7. High concurrent load             -> backpressure (503 + Retry-After) instead of collapse
  8. Relevant context unavailable     -> abstains without calling the LLM
  9. Online availability during ingestion
 10. Invalid request                  -> 422 validation error
 11. Whole service unavailable        -> fast graceful error + NoHealthyReplicas alert fires
"""

import argparse
import json
import os
import pathlib
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "reliability"
GW = "http://localhost:8000"
BOUNDARY = "----ragops"
results = []


def sh(*cmd, env=None, check=True, both_streams=False):
    print("  $", " ".join(cmd))
    p = subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=True, check=check,
                       encoding="utf-8", errors="replace")
    # container logs: Python logging writes to stderr, so `docker logs` output arrives there
    return (p.stdout + p.stderr).strip() if both_streams else p.stdout.strip()


def http(method, url, payload=None, timeout=60, raw=None, headers=None):
    data = raw if raw is not None else (json.dumps(payload).encode() if payload is not None else None)
    h = {"Content-Type": "application/json"} if raw is None else {}
    h.update(headers or {})
    req = urllib.request.Request(url, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}"), dict(r.headers)
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            body = json.loads(body)
        except ValueError:
            body = {"raw": body[:200].decode(errors="replace")}
        return e.code, body, dict(e.headers)
    except Exception as e:  # connection errors
        return 0, {"error": repr(e)}, {}


def ask(q="What risks are covered under the motor insurance policy?", **kw):
    return http("POST", f"{GW}/ask", {"question": q, "top_k": 5, **kw}, timeout=120)


def burst(n, q=None, workers=8):
    with ThreadPoolExecutor(workers) as pool:
        res = list(pool.map(lambda _: ask(q) if q else ask(), range(n)))
    codes, served = {}, {}
    for code, _, headers in res:
        codes[code] = codes.get(code, 0) + 1
        s = headers.get("X-Upstream-Addr") or headers.get("x-upstream-addr")
        if s:
            served[s] = served.get(s, 0) + 1
    return codes, served


def short(text, n=160):
    """One-line, HTML-free version of an error body for the results table."""
    text = re.sub(r"<[^>]+>", " ", str(text))
    return re.sub(r"\s+", " ", text).strip()[:n]


def record(n, name, expected, passed, evidence):
    evidence = short(evidence, 900)
    print(f"[{'PASS' if passed else 'FAIL'}] {n}. {name}: {evidence}")
    results.append({"n": n, "scenario": name, "expected": expected, "passed": bool(passed),
                    "evidence": evidence, "run_at": time.strftime("%Y-%m-%d %H:%M")})


def compose_env(**extra):
    env = dict(os.environ)
    env.update(extra)
    return env


def scale(env, **counts):
    args = ["docker", "compose", "up", "-d", "--no-build"]
    for svc, n in counts.items():
        args += ["--scale", f"{svc}={n}"]
    sh(*args, env=env)
    wait_healthy()


def wait_healthy(timeout=180):
    end = time.time() + timeout
    while time.time() < end:
        out = sh("docker", "compose", "ps", "--format", "{{.Name}} {{.Status}}")
        if "starting" not in out and "unhealthy" not in out:
            time.sleep(6)  # nginx re-resolves every 5 s
            return
        time.sleep(3)


def container_names(service):
    return sh("docker", "compose", "ps", service, "--format", "{{.Name}}").split()


def points():
    return http("GET", "http://localhost:6333/collections/insurance_documents")[1]["result"]["points_count"]


def multipart(name, content, ctype="application/octet-stream"):
    return (f"--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n"
            f"Content-Type: {ctype}\r\n\r\n").encode() + content + f"\r\n--{BOUNDARY}--\r\n".encode()


def ingest(raw, query="", timeout=300):
    return http("POST", f"http://localhost:8001/ingest{query}", raw=raw, timeout=timeout,
                headers={"Content-Type": f"multipart/form-data; boundary={BOUNDARY}"})


MOCK = compose_env(LLM_MODE="mock")
BASELINE = dict(gateway=2, embedding=2, retrieval=2, generation=2)


# ---------------------------------------------------------------- scenarios
def s1_embedding_replica():
    victim = container_names("embedding")[0]
    sh("docker", "stop", victim)
    time.sleep(2)
    codes, _ = burst(30)
    sh("docker", "start", victim)
    wait_healthy()
    record(1, "Embedding replica fails", "Requests routed to available replicas",
           codes.get(200, 0) == 30, f"stopped {victim}; 30 queries -> status counts {codes}")


def s2_gateway_replica():
    _, served_before = burst(20)
    victim = container_names("gateway")[0]
    sh("docker", "stop", victim)
    time.sleep(2)  # the stopped replica is still in nginx's 5 s DNS cache -> worst case
    codes, served = burst(30)
    sh("docker", "start", victim)
    wait_healthy()
    record(2, "Gateway replica fails", "Load balancer routes around the failed replica",
           codes.get(200, 0) == 30,
           f"before: 20 queries spread over {served_before}; stopped {victim}; 30 queries -> {codes}; "
           f"upstreams tried (X-Upstream-Addr) {served}")


def s3_qdrant_node():
    sh("docker", "stop", "rag-ops2-qdrant-2-1")
    time.sleep(3)
    ok = 0
    for _ in range(20):
        code, body, _ = http("POST", "http://localhost:8003/search",
                             {"question": "Does motor insurance cover flood damage?", "top_k": 5})
        ok += code == 200 and body.get("total_results") == 5
    cluster = http("GET", "http://localhost:6333/collections/insurance_documents/cluster")[1]
    sh("docker", "start", "rag-ops2-qdrant-2-1")
    wait_healthy()
    record(3, "Qdrant node fails", "Retrieval continues where replication permits",
           ok == 20, f"stopped qdrant-2; {ok}/20 searches returned 5 results "
                     f"(shard_number=3, replication_factor=2); shard states seen by the serving node: "
                     f"{[(s['shard_id'], s['state']) for s in cluster.get('result', {}).get('remote_shards', [])]}")


def s4_llm_unavailable():
    # real Groq client pointed at a closed port, via a temporary compose override file
    override = OUT / "llm-down.override.yml"
    override.write_text("services:\n  generation:\n    environment:\n      GROQ_BASE_URL: http://loadbalancer:9\n")
    try:
        sh("docker", "compose", "-f", "docker-compose.yml", "-f", str(override), "up", "-d", "--no-build",
           "--scale", "generation=1", "generation", env=compose_env(LLM_MODE="groq"))
        wait_healthy()
        t0 = time.time()
        code, body, _ = ask()
        elapsed = time.time() - t0
        gen = container_names("generation")[0]
        logs = sh("docker", "logs", "--since", "2m", gen, check=False, both_streams=True)
        attempts = logs.count('"llm call failed"')
        gave_up = '"llm unavailable after retries"' in logs
    finally:
        override.unlink(missing_ok=True)
    record(4, "LLM API unavailable", "Bounded retries and graceful error response",
           code in (502, 503) and attempts == 3 and gave_up,
           f"HTTP {code} after {elapsed:.1f}s, detail={body.get('detail')}; LLM attempts logged={attempts} "
           f"(1 + 2 retries with 0.5 s / 1 s back-off), 'llm unavailable after retries' logged={gave_up}")
    scale(MOCK, **BASELINE)


def s5_invalid_documents():
    before = points()
    bad = []
    for name, content in [("notes.txt", b"hello"), ("fake.pdf", b"not a pdf at all"),
                          ("truncated.pdf", (ROOT / "data/raw/Home-Insurance-Policy-Wording.pdf").read_bytes()[:3000])]:
        code, body, _ = ingest(multipart(name, content), timeout=60)
        bad.append((name, code, body.get("detail")))
    health = http("GET", "http://localhost:8001/health")[0]
    after = points()
    record(5, "Invalid document uploaded", "Log failure without crashing ingestion",
           all(400 <= c < 500 for _, c, _ in bad) and health == 200 and after == before,
           f"{bad}; ingestion health={health}; vectors {before} -> {after}")


def s6_duplicate_document():
    before = points()
    pdf = ROOT / "data/raw/Motor-Insurance-Policy-Wording.pdf"
    code, body, _ = ingest(multipart(pdf.name, pdf.read_bytes(), "application/pdf"))
    after = points()
    record(6, "Duplicate document uploaded", "Prevent duplicate indexing",
           code == 200 and body.get("status") == "duplicate" and after == before,
           f"HTTP {code} status={body.get('status')} document_id={body.get('document_id')}; vectors {before} -> {after}")


def s7_backpressure():
    tight = compose_env(LLM_MODE="mock", GATEWAY_MAX_CONCURRENT="2", MOCK_LLM_LATENCY_SECONDS="3")
    override = OUT / "backpressure.override.yml"
    override.write_text("services:\n  gateway:\n    environment:\n      QUEUE_TIMEOUT_SECONDS: \"1\"\n")
    try:
        sh("docker", "compose", "-f", "docker-compose.yml", "-f", str(override), "up", "-d", "--no-build",
           "--scale", "gateway=1", "--scale", "generation=1", "gateway", "generation", env=tight)
        wait_healthy()
        codes, _ = burst(20, workers=20)
    finally:
        override.unlink(missing_ok=True)
    record(7, "High concurrent load", "Load balancing or controlled backpressure",
           codes.get(503, 0) > 0 and codes.get(200, 0) > 0 and not any(c in codes for c in (0, 500)),
           f"gateway limited to 2 in-flight queries, 1 s queue timeout; 20 simultaneous -> {codes} "
           f"(rejected requests get 503 + Retry-After instead of timeouts)")
    scale(MOCK, **BASELINE)


def s8_no_context():
    out = []
    for q in ["What is the price of Bitcoin today?", "How do I bake a chocolate cake?"]:
        code, body, _ = ask(q)
        out.append((q, code, body.get("abstained"), body.get("usage")))
    record(8, "Relevant context unavailable", "Abstain rather than generate unsupported answers",
           all(c == 200 and a for _, c, a, _ in out), f"{out} (0 tokens = the LLM was not called)")


def s9_ingestion_while_querying():
    stop = threading.Event()
    stats = {"ok": 0, "fail": 0}

    def query_loop():
        while not stop.is_set():
            c, _, _ = ask()
            stats["ok" if c == 200 else "fail"] += 1

    threads = [threading.Thread(target=query_loop) for _ in range(4)]
    for t in threads:
        t.start()
    t0 = time.time()
    pdf = ROOT / "data/raw/Home-Insurance-Policy-Wording.pdf"
    code, body, _ = ingest(multipart(pdf.name, pdf.read_bytes(), "application/pdf"), "?force=true", timeout=600)
    dur = time.time() - t0
    stop.set()
    for t in threads:
        t.join()
    record(9, "Online availability during ingestion", "Queries keep succeeding while a document is (re)indexed",
           code == 200 and stats["fail"] == 0 and stats["ok"] > 0,
           f"re-indexed {body.get('document_name')} ({body.get('total_chunks')} chunks, {dur:.0f}s, OCR) "
           f"while 4 users queried: {stats['ok']} OK, {stats['fail']} failed")


def s10_invalid_request():
    c1, _, _ = http("POST", f"{GW}/ask", {"question": ""})
    c2, _, _ = http("POST", f"{GW}/ask", {"question": "x", "top_k": 500})
    c3, _, _ = http("POST", f"{GW}/ask", raw=b"{not json", headers={"Content-Type": "application/json"})
    record(10, "Invalid request", "Validation error (422), no crash",
           c1 == c2 == c3 == 422, f"empty question -> {c1}; top_k=500 -> {c2}; malformed JSON -> {c3}")


def s11_service_down_alert():
    victims = container_names("generation")
    for v in victims:
        sh("docker", "stop", v)
    t0 = time.time()
    code, body, _ = ask()
    fail_fast = time.time() - t0
    firing, waited = set(), 0
    while waited < 120 and "NoHealthyReplicas" not in firing:
        time.sleep(10)
        waited += 10
        alerts = http("GET", "http://localhost:9090/api/v1/alerts")[1].get("data", {}).get("alerts", [])
        firing = {a["labels"]["alertname"] for a in alerts
                  if a["state"] == "firing" and a["labels"].get("job") == "generation"}
    for v in victims:
        sh("docker", "start", v)
    wait_healthy()
    record(11, "Service unavailable (all generation replicas down)",
           "Graceful 5xx without hanging; NoHealthyReplicas alert fires",
           code in (502, 503) and fail_fast < 10 and "NoHealthyReplicas" in firing,
           f"HTTP {code} in {fail_fast:.1f}s ({short(body.get('detail'), 60)}); firing alerts for "
           f"job=generation after ~{waited}s: {sorted(firing)}")


SCENARIOS = {1: s1_embedding_replica, 2: s2_gateway_replica, 3: s3_qdrant_node, 4: s4_llm_unavailable,
             5: s5_invalid_documents, 6: s6_duplicate_document, 7: s7_backpressure, 8: s8_no_context,
             9: s9_ingestion_while_querying, 10: s10_invalid_request, 11: s11_service_down_alert}


def save():
    path = OUT / "results.json"
    merged = {}
    if path.exists():
        for r in json.loads(path.read_text(encoding="utf-8")):
            if "n" in r:
                merged[r["n"]] = r
    for r in results:
        merged[r["n"]] = r
    rows = [merged[k] for k in sorted(merged)]
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    lines = ["# Reliability test results", "",
             "Produced by `scripts/reliability_tests.py` (simulated LLM except scenario 4, which uses the "
             "real Groq client pointed at an unreachable address).", "",
             "| # | Scenario | Expected behaviour | Result | Evidence | Run at |", "|---|---|---|---|---|---|"]
    for r in rows:
        ev = short(r["evidence"], 900).replace("|", "\\|")
        lines.append(f"| {r['n']} | {r['scenario']} | {r['expected']} | {'PASS' if r['passed'] else 'FAIL'} "
                     f"| {ev} | {r.get('run_at', '')} |")
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{sum(r['passed'] for r in rows)}/{len(rows)} scenarios passing in {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, nargs="+", help="scenario numbers to run (default: all)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    scale(MOCK, **BASELINE)  # baseline: 2 replicas of each stateless service, simulated LLM
    try:
        for n in sorted(args.only or SCENARIOS):
            print(f"\n=== scenario {n}")
            SCENARIOS[n]()
    finally:
        # restore default topology (1 replica, real LLM from .env)
        sh("docker", "compose", "up", "-d", "--no-build", "--scale", "gateway=1", "--scale", "embedding=1",
           "--scale", "retrieval=1", "--scale", "generation=1",
           env=compose_env(LLM_MODE=os.environ.get("LLM_MODE_RESTORE", "groq")))
        save()


if __name__ == "__main__":
    main()
