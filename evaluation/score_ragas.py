"""Scores a run_eval results.jsonl with Ragas: faithfulness, answer relevancy, context precision,
context recall and answer correctness. Only answerable questions that have a verified
`reference_answer` are scored. The judge LLM and the embeddings are configurable:

  export EVAL_LLM_API_KEY=...            # judge key (any OpenAI-compatible API, e.g. Groq/OpenAI)
  python evaluation/score_ragas.py --results evaluation/results/baseline/results.jsonl \
      --judge-base-url https://api.groq.com/openai/v1 --judge-model llama-3.3-70b-versatile

Embeddings for answer relevancy / correctness come from the project's own embedding service.
Judge-model choice affects absolute scores; keep it fixed across experiments.
"""
import argparse
import json
import os
import pathlib
import warnings

import httpx

warnings.filterwarnings("ignore", category=DeprecationWarning)

ANSWERABLE = {"simple_factual", "complex_conditional", "cross_document", "exclusions"}
METRIC_COLUMNS = ["faithfulness", "answer_relevancy", "llm_context_precision_with_reference", "context_recall", "answer_correctness"]


def build_samples(results):
    samples, meta = [], []
    for r in results:
        if r["category"] not in ANSWERABLE or not r.get("reference_answer") or r["status"] != 200:
            continue
        samples.append(dict(user_input=r["question"], response=r["answer"] or "",
                            retrieved_contexts=r["contexts"] or ["(no context retrieved)"], reference=r["reference_answer"]))
        meta.append({"id": r["id"], "category": r["category"], "latency_ms": r["timings"].get("total_ms", r["client_ms"])})
    return samples, meta


def score(results, judge_base_url, judge_model, judge_key, embedding_url, max_workers=4):
    from langchain_core.embeddings import Embeddings
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import AnswerCorrectness, Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy
    from ragas.run_config import RunConfig

    class ServiceEmbeddings(Embeddings):
        def _embed(self, texts):
            return httpx.post(f"{embedding_url}/embed", json={"texts": texts, "is_query": False}, timeout=60).json()["embeddings"]
        def embed_documents(self, texts):
            return self._embed(texts)
        def embed_query(self, text):
            return self._embed([text])[0]

    samples, meta = build_samples(results)
    if not samples:
        raise SystemExit("no answerable questions with a reference_answer to score; fill evaluation/questions.jsonl first")
    llm = LangchainLLMWrapper(ChatOpenAI(model=judge_model, base_url=judge_base_url, api_key=judge_key, temperature=0))
    emb = LangchainEmbeddingsWrapper(ServiceEmbeddings())
    res = evaluate(EvaluationDataset.from_list(samples),
                   metrics=[Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall(), AnswerCorrectness()],
                   llm=llm, embeddings=emb, run_config=RunConfig(max_workers=max_workers, timeout=120, max_retries=6))
    df = res.to_pandas()
    for k in ("id", "category", "latency_ms"):
        df[k] = [m[k] for m in meta]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--judge-base-url", default=os.getenv("EVAL_LLM_BASE_URL", "https://api.groq.com/openai/v1"))
    ap.add_argument("--judge-model", default=os.getenv("EVAL_LLM_MODEL", "llama-3.3-70b-versatile"))
    ap.add_argument("--embedding-url", default=os.getenv("EMBEDDING_URL", "http://localhost:8001"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="only check that the dataset can be built")
    a = ap.parse_args()
    results = [json.loads(l) for l in open(a.results)]
    if a.dry_run:
        samples, _ = build_samples(results)
        print(f"{len(samples)} scoreable samples")
        return
    df = score(results, a.judge_base_url, a.judge_model, os.environ["EVAL_LLM_API_KEY"], a.embedding_url, a.workers)
    out = pathlib.Path(a.results).with_name("ragas_scores.csv")
    df.to_csv(out, index=False)
    cols = [c for c in METRIC_COLUMNS if c in df.columns]
    print(df[cols].mean().round(3).to_string())
    print(df.groupby("category")[cols].mean().round(3).to_string())
    print("avg latency ms:", round(df["latency_ms"].mean(), 1), "->", out)


if __name__ == "__main__":
    main()
