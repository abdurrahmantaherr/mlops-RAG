# Submission checklist — requirement → implementation → evidence

Status legend: ✅ completed and verified · 🟡 partially completed · ❌ not completed

## 2. Technology requirements

| Component | Required | Used | Status |
|---|---|---|---|
| Vector database | Qdrant | Qdrant v1.20.3, 3-node cluster | ✅ |
| Embedding model | open-source | `sentence-transformers/all-MiniLM-L6-v2` via FastEmbed (384-d) | ✅ |
| LLM inference | any LLM API | Groq `openai/gpt-oss-120b` (also `gpt-oss-20b`, `qwen3.8-27b` in experiments) | ✅ |
| REST API | FastAPI | FastAPI in all 5 services | ✅ |
| Containerization | Docker / Compose | 5 Dockerfiles + `docker-compose.yml` | ✅ |
| Monitoring | Prometheus + Grafana | provisioned | ✅ |
| Centralized logging | Loki | Loki 3.7 + Grafana Alloy | ✅ |
| Load testing | Locust or k6 | Locust 2.48 (Dockerized) | ✅ |
| RAG evaluation | Ragas or equivalent | `evaluation/run_eval.py` (Ragas-equivalent metrics, see report §6) | ✅ |
| Caching | Redis (optional) | not implemented (optional) | — |

## 3. Architecture

| Requirement | Implementation | Evidence | Status |
|---|---|---|---|
| Two independently deployable pipelines sharing Qdrant | `ingestion` (offline) vs `gateway/retrieval/generation` (online); both use the `embedding` service + Qdrant | `docker-compose.yml`, README §1 | ✅ |
| Same embedding model and preprocessing for indexing and querying | single `embedding` service serves `/embed-and-store` and `/embed` | `services/embedding/app.py` | ✅ |
| Parsing and chunking | pypdf + Tesseract OCR fallback, cleaning, token-sized sliding window with overlap | `services/ingestion/app.py`; 154 chunks from 4 PDFs (17 OCR pages) | ✅ |
| Metadata (document ID, page, section) | `document_id` (SHA-256), `document_name`, `page_number`, `section`, `chunk_number` | Qdrant payload; `/ask` sources | ✅ |
| Index new documents without interrupting online pipeline | separate service, async parsing in thread pool | reliability scenario 9 | ✅ |
| Prevent duplicate indexing; log failures | SHA-256 dedup, stable point IDs, versioning by file name | reliability scenarios 5, 6 | ✅ |
| Query → embedding → Qdrant → prompt → LLM → answer with citations | gateway orchestration | example response in README §4 | ✅ |
| Abstain when information is insufficient | score threshold (no LLM call) + prompt rule | eval: unanswerable/irrelevant abstention accuracy | ✅ |
| Record query time, errors, retrieval statistics | Prometheus metrics + JSON logs | dashboard, `scripts/verify_dashboard.py` | ✅ |

## 4. Dataset

| Requirement | Evidence | Status |
|---|---|---|
| Insurance policy QA on UBL Insurers policy wordings | `data/README.md` (4 PDFs, 59 pages) | ✅ |
| 10 sample queries handled | all included in `evaluation/eval_dataset.json` | ✅ |

## 5. Containerization and scalability

| Service | Required strategy | Implementation | Status |
|---|---|---|---|
| Ingestion | multiple workers | replicas behind nginx + concurrent embedding batches + `scripts/ingest_all.py --workers` | ✅ |
| Embedding | multiple replicas | `--scale embedding=N` | ✅ |
| Qdrant | sharding and replication | 3 nodes, 3 shards, replication factor 2 | ✅ |
| Retrieval | multiple replicas | `--scale retrieval=N` | ✅ |
| Generation | multiple replicas | `--scale generation=N` | ✅ |
| API gateway | load balancing and replicas | nginx + `--scale gateway=N` | ✅ |
| Monitoring stack | independent deployment | no app→monitoring dependencies; `docker compose up -d prometheus grafana loki alloy` | ✅ |
| Evaluation | parallel workers | `run_eval.py --workers N` | ✅ |

### 5.1 Required demonstrations

| Demonstration | Evidence | Status |
|---|---|---|
| Horizontal scaling + load balancing across replicas | per-replica request split at 100 users within ±4 % of even (report §3); Grafana per-replica panel | ✅ |
| Persistent Qdrant storage + sharding/replication | named volumes `qdrant_node1..3`; collection cluster info; node-failure test | ✅ |
| REST communication between services | all inter-service calls are REST through nginx | ✅ |
| Offline/online separation; availability during ingestion | reliability scenario 9 | ✅ |
| Health checks, timeouts, bounded retries, graceful failure | Docker HEALTHCHECKs, nginx passive checks, httpx/Groq timeouts, retry loops; reliability scenarios 1–4, 7 | ✅ |
| Secure API key management | `.env` (git-ignored) → env var of generation only; never logged | ✅ |
| Deploy with Docker Compose | `docker compose up --build -d` | ✅ |

## 6. Monitoring and logging

| Metric | Prometheus metric / panel | Status |
|---|---|---|
| Request throughput | `ragops_http_requests_total` | ✅ |
| End-to-end latency | `ragops_query_duration_seconds` | ✅ |
| P50/P95/P99 | histogram_quantile panels | ✅ |
| Embedding / retrieval / LLM latency | `ragops_retrieval_query_embedding_duration_seconds`, `ragops_qdrant_search_duration_seconds`, `ragops_llm_duration_seconds` | ✅ |
| Error rate | 5xx share per service | ✅ |
| CPU and memory | `process_cpu_seconds_total`, `process_resident_memory_bytes` per replica; Qdrant `cpu_cores_used`, `memory_resident_bytes` | ✅ |
| Token consumption | `ragops_llm_tokens_total` | ✅ |
| Ingestion throughput | `ragops_ingestion_chunks_indexed_total`, documents by status | ✅ |
| Qdrant statistics | `collection_points`, REST latency, replica health; storage used: `ragops_qdrant_storage_bytes` (own exporter) | ✅ |
| LLM API cost | `ragops_llm_cost_usd_total` | ✅ |
| Structured logs with request IDs, timings, errors, doc IDs, LLM failures | JSON logs → Alloy → Loki; `scripts/trace_request.py` | ✅ |
| ≥ 3 alerts (latency, error rate, unavailability) | 6 rules in `monitoring/prometheus/alerts.yml`; `NoHealthyReplicas` + `ServiceDown` observed firing (reliability scenario 11) | ✅ |

## 7–9. Evaluation, load testing, reliability

See [REPORT.md](REPORT.md) for measured numbers.

| Requirement | Evidence | Status |
|---|---|---|
| Automated evaluation pipeline | `evaluation/run_eval.py` | ✅ |
| ≥ 50 questions in required categories with references and sources | `evaluation/eval_dataset.json` (15/10/10/5/5/5) | 🟡 all 50 checked against the PDF pages by an AI assistant, 11 corrected; **the student must still verify them by hand** and set `verified: true` |
| Separate abstention evaluation | `unanswerable_abstention_acc`, `irrelevant_abstention_acc` | ✅ |
| Deployed configuration evaluated | 30 of 50 questions re-tested after the fixes (report §6.5) | 🟡 full run needs a fresh daily Groq quota |
| ≥ 3 parameters investigated | chunk size (256/512/1024), overlap (0/10/20 %), top-k (3/5/10), LLM (gpt-oss-120b vs 20b); answer correctness reported — `evaluation/results/`, report §6 | ✅ |
| Load test 1/2/4 replicas × 1/10/25/50/100 users | `load-testing/results/matrix/mock_final_summary.csv` + `mock_final_comparison.png`: 10 100 requests, 0 failures; throughput, avg/median/P95/P99, CPU, memory, bottleneck analysis (report §4) | ✅ (simulated LLM, as allowed) |
| Real end-to-end results reported separately; LLM rate limits documented | `load-testing/results/matrix/real_summary.csv`, report §4.5 (Groq: 10 req/min, 100 req/day, 8 K tokens/min) | ✅ |
| Reliability scenarios | `reliability/results.md`: 11 / 11 pass | ✅ |

## 10. Submission

| Item | Status |
|---|---|
| GitHub repository with source, diagram, Dockerfiles, Compose | ✅ <https://github.com/abdurrahmantaherr/mlops-RAG> (branch `main`) |
| README: install, deploy, API, dataset, evaluation questions with reference answers | ✅ |
| Grafana / logging **Live URL** | 🟡 `docker compose --profile public up -d tunnel` gives a public read-only Grafana link (README section 6), tested from the public URL. **The URL changes on every start**: the current link is at the top of the README; update it there after a restart |
| Load-testing scripts and results; evaluation scripts and results | ✅ |
| Technical report | ✅ `docs/REPORT.md` |
| Live demonstration | manual |
