# Insurance Policy RAG - RAGOps (Assignment 03)

Scalable Retrieval-Augmented Generation for insurance policy Q&A. Two independently deployable pipelines share one Qdrant collection:

- **Online pipeline (this repo section):** `gateway` -> `retrieval` -> `embedding` -> Qdrant -> `generation` -> LLM, behind an nginx load balancer.
- **Offline pipeline (ingestion):** owned by the ingestion teammate; must follow [`docs/INTERFACE_CONTRACT.md`](docs/INTERFACE_CONTRACT.md).

Architecture diagram and design decisions: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Quick start

```bash
cp .env.example .env                 # add LLM_API_KEY (Groq/OpenAI/any OpenAI-compatible API)
docker compose up --build -d         # online pipeline + Redis + Qdrant + Prometheus/Grafana/Loki
docker compose --profile seed run --rm seed   # ONLY until real ingestion exists: 7 synthetic chunks
curl -s localhost:8080/query -H 'content-type: application/json' \
  -d '{"query":"Does motor insurance cover damage caused by flooding?"}' | jq
```

| URL | What |
|---|---|
| http://localhost:8080/docs | Swagger UI of the API gateway |
| http://localhost:3000 | Grafana (dashboard **RAG / RAG Online Pipeline**, read-only anonymous; admin password from `.env`) |
| http://localhost:9090 | Prometheus (targets, alert rules) |

Without a real LLM key use the simulated LLM (infrastructure testing only):
`LLM_BASE_URL=http://mock-llm:8000/v1 LLM_MODEL=mock-model docker compose --profile mock up --build -d`.

## API

`POST /query`

```json
{ "query": "Does home insurance cover theft?", "top_k": 5 }
```
Optional: `collection`, `model` (allow-listed via `LLM_ALLOWED_MODELS`), `include_contexts`, `use_cache`. Header `X-API-Key` if `GATEWAY_API_KEY` is set.

Response (200):
```json
{
  "request_id": "b1c7...", "query": "...", "answer": "Theft is covered only with evidence of forcible entry [1].",
  "abstained": false, "abstain_reason": null,
  "sources": [{"index": 1, "chunk_id": "...", "doc_id": "...", "filename": "home_policy.pdf", "page": 2, "section": "Section 1"}],
  "retrieved": [{"chunk_id": "...", "filename": "...", "page": 2, "score": 0.71}],
  "timings": {"embedding_ms": 14, "vector_search_ms": 3, "retrieval_ms": 22, "generation_ms": 910, "llm_ms": 905, "total_ms": 940},
  "usage": {"prompt_tokens": 812, "completion_tokens": 61}, "cost_usd": 0.0006, "cached": false
}
```
Errors are JSON with `error`, `message`, `request_id`: `401 unauthorized`, `429 overloaded` (+`Retry-After`), `404 collection_not_found`, `503 retrieval_unavailable`, `503 generation_unavailable` (includes the retrieved `sources`).
Abstentions return 200 with `abstained: true`; they never call the LLM when nothing relevant is retrieved.
Other endpoints: `GET /health`, `GET /ready` (dependency status), `GET /metrics`.

## Scaling

```bash
docker compose up -d --scale embedding=4 --scale retrieval=2 --scale generation=2 --scale gateway=4
```
nginx re-resolves service DNS every 5 s, Prometheus discovers new replicas through DNS, so nothing needs reloading. Replica counts default to 2 and can be set in `.env`.

## Observability

- **Metrics** (Prometheus, every replica scraped separately): throughput, p50/p95/p99 end-to-end and per stage (embedding, vector search, retrieval, generation, LLM), error rate, in-flight, tokens, estimated cost (`LLM_PRICE_*`), cache hit ratio, abstentions, Qdrant points/latency (also native Qdrant metrics), CPU/memory per container (cAdvisor).
- **Logs** (Loki via Promtail): one JSON line per event with `ts, service, level, request_id, event`, durations, retrieved doc/chunk ids, LLM failures. Credentials are scrubbed. Follow one request across services in Grafana Explore: `{service=~".+"} | json | request_id="<id>"`.
- **Alerts** (`monitoring/alerts.yml`): `HighQueryLatencyP95`, `HighErrorRate`, `ServiceTargetDown`/`ServiceUnavailable`, plus `LLMApiFailures`, `HighAbstentionRate`. They are visible in Prometheus and on the dashboard; no notification receiver is configured.
- Regenerate the dashboard JSON with `python monitoring/grafana/gen_dashboard.py`.

## Tests, load tests, evaluation, fault injection

```bash
pip install -r requirements-dev.txt && pytest -q          # 18 in-process end-to-end tests (no Docker needed)

pip install -r loadtest/requirements.txt
MODE=mock loadtest/run_scaling.sh                         # 1/2/4 replicas x 1/10/25/50/100 users, graphs in loadtest/results/mock/plots
MODE=real DURATION=60s loadtest/run_scaling.sh            # real LLM: check its rate limits first, results kept separate

pip install -r evaluation/requirements-eval.txt
python evaluation/run_eval.py --url http://localhost:8080 --out evaluation/results/baseline
EVAL_LLM_API_KEY=... python evaluation/score_ragas.py --results evaluation/results/baseline/results.jsonl
python evaluation/tune_threshold.py evaluation/results/baseline/results.jsonl   # choose MIN_RETRIEVAL_SCORE
python evaluation/run_experiments.py --collections insurance_c256_o10,insurance_c512_o10 --top-k 3,5,10 --ragas

scripts/chaos.sh all                                      # replica kill, Qdrant stop, LLM outage, overload, abstention
```

### LLM rate limits
Free tiers of hosted LLM APIs cap requests/minute and tokens/minute, usually far below 100 concurrent users. The generation service retries 429s using `Retry-After` (max 3 attempts), then returns `503 generation_unavailable`. Look up your provider's current limits for the model you use, write them in the report, and run the high-concurrency scenarios against `mock-llm`. Set `LLM_MAX_CONCURRENCY` to stay below the provider limit.

## Configuration (environment)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` | Groq / `llama-3.3-70b-versatile` / - | any OpenAI-compatible chat API. Key can come from `LLM_API_KEY_FILE` (Docker secret) |
| `LLM_PRICE_IN_PER_M`, `LLM_PRICE_OUT_PER_M` | 0 | USD per 1M tokens for the cost metric |
| `MIN_RETRIEVAL_SCORE` | 0.45 | abstain gate on cosine score. **Must be tuned** on the real index (`tune_threshold.py`) |
| `DEFAULT_TOP_K` | 5 | chunks retrieved |
| `MAX_INFLIGHT_QUERIES` | 64 | per gateway replica; above this: 429 |
| `LLM_MAX_CONCURRENCY` | 8 | per generation replica |
| `CACHE_ENABLED`, `ANSWER_CACHE_TTL` | true, 600 | Redis caches (query embeddings and final answers) |
| `GATEWAY_API_KEY` | empty | require `X-API-Key` on `/query` |

## Status and known gaps

Verified here: the 18 pytest end-to-end tests (real service code wired in-process with Qdrant in-memory mode, a deterministic stand-in embedder and the mock LLM), the Compose file schema (`docker compose config`), YAML validity of all monitoring configs, the evaluation runner and the plotting script (on throw-away data).

**Not yet run (no Docker daemon or model download in the authoring sandbox): do these before submitting.**
1. `docker compose up --build -d` end to end, including the first image build (downloads the embedding model into the image).
2. Real numbers: the 50-question set, Ragas scores, the 7.2 experiment grid, and the load-test graphs. The repo ships the tooling, not measurements.
3. `evaluation/questions.jsonl` holds the 10 sample queries from the brief with `reference_answer: null`. The remaining 40 questions and all reference answers must be written and verified against the instructor-approved PDFs.
4. Tune `MIN_RETRIEVAL_SCORE`. Topically close unanswerable questions (the spacecraft one) score high on retrieval; only the prompt's `INSUFFICIENT_CONTEXT` rule catches them, so measure that separately.
5. Qdrant sharding + replication (3-node cluster, `shard_number`/`replication_factor` on collection creation, nginx or client-side failover) and the offline pipeline are not part of this section.
6. Not implemented from the bonus list: reranking, hybrid search, RabbitMQ/Kafka, Kubernetes/HPA, OpenTelemetry/Tempo, CI regression gate. Redis embedding + answer caching is implemented.
