# RAGOps — Scalable RAG System for Insurance Policy Q&A

MLOps Assignment 03. A production-style Retrieval-Augmented Generation system that answers
questions about UBL Insurers policy wordings (motor, home, domestic and international travel),
with independent scaling, load balancing, a replicated vector database, monitoring,
centralized logging, load testing and automated evaluation.

* **Technical report with all measured results:** [docs/REPORT.md](docs/REPORT.md)
* **Requirement → evidence checklist:** [docs/SUBMISSION_CHECKLIST.md](docs/SUBMISSION_CHECKLIST.md)
* Dataset: [data/README.md](data/README.md) · Evaluation set: [evaluation/eval_dataset.json](evaluation/eval_dataset.json)

---

## 1. Architecture

```mermaid
flowchart LR
    U[User / Locust] -->|POST /ask :8000| LB

    subgraph LBX[Load balancer]
      LB[nginx<br/>:8000-8004, :6333]
    end

    subgraph Online[Online pipeline - query processing]
      GW[Gateway x N]
      RT[Retrieval x N]
      GEN[Generation x N]
    end

    subgraph Shared[Shared services]
      EMB[Embedding x N<br/>all-MiniLM-L6-v2]
      subgraph QC[Qdrant cluster - 3 shards x 2 replicas]
        Q1[(qdrant-1)]
        Q2[(qdrant-2)]
        Q3[(qdrant-3)]
      end
    end

    subgraph Offline[Offline pipeline - ingestion]
      ING[Ingestion x N<br/>PDF -> OCR -> chunks]
    end

    LLM[(Groq LLM API<br/>openai/gpt-oss-120b)]

    LB --> GW
    GW -->|/search| LB
    LB --> RT
    RT -->|/embed| LB
    LB --> EMB
    RT -->|vector search| LB
    LB --> QC
    GW -->|/generate| LB
    LB --> GEN
    GEN --> LLM
    PDF[PDF documents] -->|POST /ingest :8001| LB
    LB --> ING
    ING -->|/embed-and-store| LB
    EMB -->|upsert| LB

    subgraph Mon[Monitoring stack - independent]
      P[Prometheus :9090]
      G[Grafana :3000]
      L[Loki :3100]
      A[Alloy]
    end
    P -. scrapes every replica .-> GW & RT & GEN & EMB & ING & QC
    A -. docker logs .-> L
    G --> P & L
```

**Request flow (online):** User → nginx → Gateway → (nginx) → Retrieval → (nginx) → Embedding
(query vector) → (nginx) → Qdrant cluster (top-k search) → Gateway → (nginx) → Generation →
Groq LLM → answer with `[Source n]` citations → User.

**Ingestion flow (offline):** PDF → Ingestion (pypdf text, Tesseract OCR fallback, cleaning,
section detection, token-sized chunks with overlap) → Embedding service (batches, in parallel
across replicas) → Qdrant (vectors + metadata: document id, name, page, section, chunk).

| Service | Port (via nginx) | Role | Scaling |
|---|---|---|---|
| `loadbalancer` (nginx 1.28) | 8000-8004, 6333 | Round-robin over all replicas, passive health checks, retries on a different replica | single entry point |
| `gateway` | 8000 | Public REST API, orchestration, timeouts, retries, backpressure | replicas |
| `retrieval` | 8003 | Query embedding (via embedding service) + Qdrant top-k search | replicas |
| `embedding` | 8002 | FastEmbed `sentence-transformers/all-MiniLM-L6-v2` (384-d), indexing + query embeddings | replicas |
| `generation` | 8004 | Prompt construction, Groq call, abstention, token/cost accounting | replicas |
| `ingestion` | 8001 | PDF parsing / OCR / chunking, dedup, versioning | replicas + parallel batches |
| `qdrant-1..3` | 6333 | Vector DB cluster, collection `insurance_documents`: 3 shards, replication factor 2 | sharding + replication |
| `prometheus`, `grafana`, `loki`, `alloy` | 9090, 3000, 3100, 12345 | Metrics, dashboards, logs, log shipping | independent |

Why nginx? `docker compose --scale` only creates more containers; it does **not** balance
traffic. nginx resolves each service name through Docker's DNS every 5 s (`resolve`), so every
replica is discovered automatically and receives traffic. Each response carries an
`X-Upstream-Addr` header (which replica served it) and `X-Served-By` (container hostname).

---

## 2. Prerequisites

* Windows 11 / macOS / Linux with **Docker Desktop** (Compose v2). Tested: Docker 29.9, 8 CPUs, 4 GB RAM for the Docker VM.
* A **Groq API key** (free tier works): <https://console.groq.com/keys>
* Python 3.11+ only for the helper scripts (they use the standard library only).

## 3. Setup and deployment

```powershell
# 1. configure secrets (never commit .env)
Copy-Item .env.example .env
notepad .env          # set GROQ_API_KEY (and optionally GROQ_MODEL)

# 2. download the 4 policy PDFs into data\raw (see data\README.md)

# 3. build and start everything
docker compose up --build -d

# 4. check health (all containers should be "healthy")
docker compose ps

# 5. index the documents (offline pipeline, 3 parallel workers)
python scripts\ingest_all.py

# 6. ask a question
Invoke-RestMethod -Method Post -Uri http://localhost:8000/ask -ContentType 'application/json' `
  -Body '{"question":"Does motor insurance cover damage caused by flooding?","top_k":5}'
```

Stop / start without losing data (Qdrant, Prometheus, Grafana and Loki use named volumes):

```powershell
docker compose stop          # stop containers
docker compose start         # start again
docker compose down          # remove containers (volumes are kept)
docker compose down -v       # DANGER: also deletes the vector database and dashboards data
```

### Environment variables (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | — (required) | Groq key; injected only into the generation service |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Must be a model id returned by Groq's `/models` API (verified 2026-12-19; `llama-3.3-70b-versatile` is no longer listed) |
| `LLM_MODE` | `groq` | `mock` = simulated LLM for infrastructure load tests only |
| `MIN_RELEVANCE_SCORE` | `0.30` | Abstain without calling the LLM when the best chunk is below this cosine similarity |
| `CHUNK_TOKENS` / `CHUNK_OVERLAP` | `256` / `0.10` | Ingestion chunking |
| `GATEWAY_MAX_CONCURRENT` | `64` | In-flight queries per gateway replica before backpressure |
| `LLM_PRICE_INPUT_PER_M` / `LLM_PRICE_OUTPUT_PER_M` | `0.33` / `0.71` | USD per 1M tokens for the cost metric |
| `GRAFANA_ADMIN_PASSWORD` | `admin` | Used only when the Grafana volume is first created |

Secrets are read from environment variables only, are never logged, and `.env` is git-ignored.

---

## 4. API documentation

Interactive OpenAPI docs: <http://localhost:8000/docs> (gateway), and `:8001/docs` … `:8004/docs`.

### `POST /ask` (gateway, port 8000)

Request:
```json
{ "question": "Does home insurance cover theft?", "top_k": 5 }
```
| Field | Type | Rules |
|---|---|---|
| `question` | string | 1–2000 chars, required |
| `top_k` | int | 1–20, default 5 |
| `collection` | string | optional, experiment collections |
| `model` | string | optional, must be allow-listed (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) |

Response `200`:
```json
{
  "request_id": "56d3a498-…",
  "question": "…",
  "answer": "… [Source 2] …",
  "abstained": false,
  "sources": [{"source": "Source 1", "document_id": "3b97…", "document_name": "Motor-Insurance-Policy-Wording.pdf",
               "page_number": 1, "chunk_number": 4, "section": "SECTION II - LIABILITY TO THIRD PARTIES", "score": 0.66}],
  "retrieved_chunks": 5,
  "model": "openai/gpt-oss-120b",
  "usage": {"prompt_tokens": 1523, "completion_tokens": 323, "cost_usd": 0.00073},
  "timings": {"total_seconds": 1.84, "llm_seconds": 1.42}
}
```
Errors: `422` invalid request · `429` LLM rate-limited after retries · `502` downstream error ·
`503` downstream unavailable or gateway overloaded (with `Retry-After`) · `504` timeout.

### `POST /ingest` (ingestion, port 8001)

`multipart/form-data` with `file=<pdf>`; query parameters `chunk_tokens` (64–2048, default 256),
`overlap` (0–0.5, default 0.1), `collection`, `force`.

```powershell
curl.exe -X POST http://localhost:8001/ingest -F "file=@data/raw/Motor-Insurance-Policy-Wording.pdf"
```
Returns `status: "indexed"` (with pages, chunks, OCR/text page counts, chunks/s) or
`status: "duplicate"` (same SHA-256 already indexed → skipped). Uploading a changed file with the same
name replaces the old version's chunks. Invalid files → `400`/`413`/`422`, logged, service keeps running.

### Internal endpoints
| Service | Endpoint | Purpose |
|---|---|---|
| retrieval | `POST /search {question, top_k}` | top-k chunks with scores |
| embedding | `POST /embed {texts}` | query vectors |
| embedding | `POST /embed-and-store {chunks}` | index chunks |
| embedding | `GET /documents/{document_id}` | duplicate check |
| generation | `POST /generate {question, contexts}` | grounded answer |
| all | `GET /health`, `GET /metrics` | health check, Prometheus metrics |

---

## 5. Scaling and load balancing

```powershell
# 2 replicas of every stateless service
docker compose up -d --scale gateway=2 --scale embedding=2 --scale retrieval=2 --scale generation=2

# scale one service independently (e.g. only embedding, the CPU-heavy one)
docker compose up -d --scale embedding=4

# verify that traffic reaches several replicas (see X-Upstream-Addr changing)
1..6 | % { (Invoke-WebRequest -Method Post http://localhost:8000/ask -ContentType 'application/json' `
  -Body '{"question":"What is the price of Bitcoin?"}').Headers['X-Upstream-Addr'] }
```

Prometheus discovers every replica via DNS service discovery (`dns_sd_configs`), so the Grafana
panel *Gateway throughput per replica* shows one line per replica.

Qdrant runs as a 3-node cluster; the collection is created with `shard_number=3`,
`replication_factor=2`, so any single node can fail without losing data or availability.

---

## 6. Monitoring and logging

| Tool | URL | Notes |
|---|---|---|
| Grafana | <http://localhost:3000> | Dashboard **RAGOps → RAGOps Overview** (provisioned from `monitoring/grafana/dashboards`). Anonymous read-only access is enabled for sharing; admin login uses `GRAFANA_ADMIN_PASSWORD`. |
| Prometheus | <http://localhost:9090> | Targets: `/targets`; alert rules: `/alerts` |
| Loki (via Grafana Explore) | <http://localhost:3000/explore> | e.g. `{service="gateway"} \|= "query processed" \| json` |
| Qdrant dashboard | <http://localhost:6333/dashboard> | |

Dashboard panels: throughput, P50/P95/P99 end-to-end latency, embedding / Qdrant / LLM stage
latency, error rate, query outcomes (answered / abstained / error / rejected), CPU and memory per
replica, token consumption, estimated LLM cost, LLM errors & retries, retrieval statistics,
ingestion throughput, Qdrant points / latency / replica health, error logs and query logs.

Alerts (`monitoring/prometheus/alerts.yml`): `ServiceDown`, `NoHealthyReplicas`,
`HighQueryLatency` (P95 > 10 s), `HighErrorRate` (> 5 % 5xx), `LLMApiFailures`, `QdrantDeadReplicas`.

Structured JSON logs (every service): timestamp, service, instance, level, request ID, endpoint,
status, duration; plus retrieved document IDs, top score, LLM latency, tokens, cost, abstentions
and LLM failures. Credentials are never logged. Trace one request across all services:

```powershell
python scripts\trace_request.py <request_id>
python scripts\verify_dashboard.py     # every dashboard query is valid and returns data
```

---

## 7. Load testing (Locust)

Locust runs **inside Docker** (`load-testing/Dockerfile`) because Windows App Control blocks
Locust's compiled dependency (`geventhttpclient`) in the local virtual environment.

```powershell
# one headless run against the load balancer
docker compose run --rm locust -f locustfile.py --host http://loadbalancer:8000 --headless -u 10 -r 5 -t 60s --csv results/example

# web UI at http://localhost:8089
docker compose --profile loadtest up locust-ui

# full matrix: replicas 1,2,4 x users 1,10,25,50,100 (simulated LLM), CSV + graphs
python load-testing\run_matrix.py --llm-mode mock
docker compose run --rm --entrypoint python locust plot_results.py results/matrix/mock_summary.csv

# real end-to-end run (Groq; keep it small because of free-tier limits)
python load-testing\run_matrix.py --llm-mode groq --label real --replicas 1 --users 1,3 --duration 180 --pacing 20
```

A request only counts as successful if it returns HTTP 200 **and** a non-empty answer (with sources
unless it abstained). Results: `load-testing/results/matrix/`. Analysis: [docs/REPORT.md](docs/REPORT.md).

## 8. Evaluation

```powershell
# retrieval experiments (chunk size x overlap x top-k), no LLM calls
python evaluation\run_eval.py retrieval --collections insurance_documents exp_c512_o10 --top-k 3 5 10 --name retrieval_experiment

# end-to-end evaluation of a configuration through the gateway
python evaluation\run_eval.py e2e --name A_gptoss120b_k5 --model openai/gpt-oss-120b --top-k 5 --pacing 12
```

## 9. Reliability tests

```powershell
python scripts\reliability_tests.py     # writes reliability\results.md
```

## 10. Repository layout

```
services/{gateway,retrieval,embedding,generation,ingestion}/   FastAPI apps + Dockerfiles
nginx/nginx.conf                         load balancer
monitoring/prometheus/                   scrape config + alert rules
monitoring/grafana/                      provisioned datasources + dashboard (+ generator script)
monitoring/loki/, monitoring/alloy/      log storage + log shipping
load-testing/                            locustfile, matrix runner, plots, results
evaluation/                              50-question dataset, evaluation runner, results
scripts/                                 ingestion, reliability tests, dashboard check, request tracing
docs/                                    technical report, submission checklist
```
