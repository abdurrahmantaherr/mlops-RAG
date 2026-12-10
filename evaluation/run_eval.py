"""Runs the evaluation question set through the live API and records answers, retrieved contexts,
timings, tokens and cost. Latency is measured by the application's own instrumentation
(`timings` in the response) and, separately, client-side.

  python evaluation/run_eval.py --url http://localhost:8080 --out evaluation/results/baseline

Categories: simple_factual, complex_conditional, cross_document, exclusions (answerable) and
unanswerable, irrelevant (the system must abstain). Abstention is scored separately.
"""
import argparse
import asyncio
import json
import pathlib
import statistics
import time

import httpx

ANSWERABLE = {"simple_factual", "complex_conditional", "cross_document", "exclusions"}
NEGATIVE = {"unanswerable", "irrelevant"}


def pct(values, p):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))]


async def run(url, questions, concurrency=4, top_k=None, collection=None, model=None, api_key=None, timeout=90.0):
    sem = asyncio.Semaphore(concurrency)
    headers = {"X-API-Key": api_key} if api_key else {}
    results = []

    async with httpx.AsyncClient(base_url=url, timeout=timeout, headers=headers) as client:
        async def one(q):
            payload = {"query": q["question"], "include_contexts": True, "use_cache": False}
            for k, v in (("top_k", top_k), ("collection", collection), ("model", model)):
                if v:
                    payload[k] = v
            async with sem:
                t0 = time.perf_counter()
                try:
                    r = await client.post("/query", json=payload)
                    body, status = r.json(), r.status_code
                except Exception as exc:  # network / decode error is recorded, never raised
                    body, status = {"error": type(exc).__name__}, 0
                client_ms = (time.perf_counter() - t0) * 1000
            res = {**q, "status": status, "client_ms": round(client_ms, 1),
                   "answer": body.get("answer"), "abstained": body.get("abstained"), "abstain_reason": body.get("abstain_reason"),
                   "contexts": body.get("contexts", []), "sources": body.get("sources", []), "retrieved": body.get("retrieved", []),
                   "timings": body.get("timings", {}), "usage": body.get("usage", {}), "cost_usd": body.get("cost_usd", 0.0),
                   "error": body.get("error")}
            results.append(res)

        await asyncio.gather(*(one(q) for q in questions))
    order = {q["id"]: i for i, q in enumerate(questions)}
    return sorted(results, key=lambda r: order[r["id"]])


def summarize(results):
    ok = [r for r in results if r["status"] == 200]
    ans = [r for r in ok if r["category"] in ANSWERABLE]
    neg = [r for r in ok if r["category"] in NEGATIVE]
    lat = [r["timings"].get("total_ms", r["client_ms"]) for r in ok]
    gen_lat = [r["timings"]["generation_ms"] for r in ok if r["timings"].get("generation_ms")]
    with_ref = [r for r in ans if r.get("reference_sources")]
    hit = [any(c.get("filename") == s.get("filename") for c in r["retrieved"] for s in r["reference_sources"]) for r in with_ref]
    out = {
        "questions": len(results), "http_errors": len(results) - len(ok),
        "false_abstention_rate_answerable": round(sum(r["abstained"] for r in ans) / len(ans), 3) if ans else None,
        "correct_abstention_rate": {
            cat: round(sum(r["abstained"] for r in neg if r["category"] == cat) / max(1, sum(r["category"] == cat for r in neg)), 3)
            for cat in sorted(NEGATIVE)},
        "source_hit_rate": round(sum(hit) / len(hit), 3) if hit else None,
        "latency_ms": {"mean": round(statistics.mean(lat), 1) if lat else None, "p50": pct(lat, 50), "p95": pct(lat, 95),
                       "generation_mean": round(statistics.mean(gen_lat), 1) if gen_lat else None},
        "tokens": {"input": sum(r["usage"].get("prompt_tokens", 0) for r in ok), "output": sum(r["usage"].get("completion_tokens", 0) for r in ok)},
        "cost_usd": round(sum(r["cost_usd"] or 0 for r in ok), 6),
    }
    return out


def load_questions(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--questions", default=str(pathlib.Path(__file__).parent / "questions.jsonl"))
    ap.add_argument("--out", default=str(pathlib.Path(__file__).parent / "results" / "run"))
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--collection")
    ap.add_argument("--model")
    ap.add_argument("--api-key")
    a = ap.parse_args()
    results = asyncio.run(run(a.url, load_questions(a.questions), a.concurrency, a.top_k, a.collection, a.model, a.api_key))
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    summary = summarize(results)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
