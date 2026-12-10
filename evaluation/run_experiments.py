"""Parameter sweep for section 7.2. Each config = (top_k, collection, model); one eval run per config.

Chunk size / overlap are *index-time* parameters: build one Qdrant collection per setting with the
offline pipeline (e.g. insurance_c256_o10, insurance_c512_o10, insurance_c1024_o20) and list them
in --collections. top_k and the LLM are *query-time* parameters swept here without re-indexing.

  python evaluation/run_experiments.py --url http://localhost:8080 \
      --collections insurance_c256_o10,insurance_c512_o10,insurance_c1024_o10 --top-k 3,5,10 --ragas

Output: evaluation/results/experiments/summary.csv (+ one folder of raw results per config).
"""
import argparse
import asyncio
import itertools
import json
import os
import pathlib

import pandas as pd

import run_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--questions", default=str(pathlib.Path(__file__).parent / "questions.jsonl"))
    ap.add_argument("--collections", default="")
    ap.add_argument("--top-k", default="5")
    ap.add_argument("--models", default="")
    ap.add_argument("--ragas", action="store_true")
    ap.add_argument("--embedding-url", default="http://localhost:8001")
    ap.add_argument("--out", default=str(pathlib.Path(__file__).parent / "results" / "experiments"))
    a = ap.parse_args()

    collections = [c for c in a.collections.split(",")] or [None]
    models = [m for m in a.models.split(",")] or [None]
    topks = [int(k) for k in a.top_k.split(",")]
    questions = run_eval.load_questions(a.questions)
    rows = []
    for i, (col, k, model) in enumerate(itertools.product([c or None for c in collections], topks, [m or None for m in models])):
        name = f"cfg{i + 1:02d}"
        results = asyncio.run(run_eval.run(a.url, questions, concurrency=2, top_k=k, collection=col, model=model))
        folder = pathlib.Path(a.out) / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "results.jsonl").write_text("\n".join(json.dumps(r) for r in results))
        s = run_eval.summarize(results)
        row = {"config": name, "collection": col, "top_k": k, "model": model,
               "avg_latency_ms": s["latency_ms"]["mean"], "p95_latency_ms": s["latency_ms"]["p95"],
               "input_tokens": s["tokens"]["input"], "output_tokens": s["tokens"]["output"], "cost_usd": s["cost_usd"],
               "false_abstain_rate": s["false_abstention_rate_answerable"],
               "abstain_unanswerable": s["correct_abstention_rate"].get("unanswerable"),
               "abstain_irrelevant": s["correct_abstention_rate"].get("irrelevant")}
        if a.ragas:
            import score_ragas
            df = score_ragas.score(results, os.getenv("EVAL_LLM_BASE_URL", "https://api.groq.com/openai/v1"),
                                   os.getenv("EVAL_LLM_MODEL", "llama-3.3-70b-versatile"), os.environ["EVAL_LLM_API_KEY"], a.embedding_url)
            row.update({c: round(df[c].mean(), 3) for c in score_ragas.METRIC_COLUMNS if c in df.columns})
        rows.append(row)
        print(row)
    out = pathlib.Path(a.out) / "summary.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
