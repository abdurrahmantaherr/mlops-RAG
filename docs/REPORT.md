# Technical Report — Scalable RAG System with RAGOps

MLOps Assignment 03 · Insurance policy question answering over UBL Insurers policy wordings.

All numbers in this report were measured on the test machine described in §1.1 and come from the
files referenced next to them. Nothing is estimated unless explicitly labelled.

---

## 1. System overview

The system answers natural-language questions about four UBL Insurers policy wordings (motor, home,
domestic air travel, international travel) and cites the page and section it used. It is split into
two independently deployable pipelines that share one embedding service and one Qdrant cluster:

* **Offline ingestion** — `ingestion` → `embedding` → Qdrant. PDFs are parsed with pypdf; pages with
  no text layer (the scanned motor and home wordings) fall back to Tesseract OCR. Text is cleaned,
  section headings are detected, and pages are split into ~256-token chunks with 10 % overlap.
  Each chunk stores `document_id` (SHA-256 of the file), `document_name`, `page_number`, `section`,
  `chunk_number`, extraction method and chunking parameters.
* **Online query** — `gateway` → `retrieval` → (`embedding` + Qdrant) → `generation` (Groq LLM) →
  answer with `[Source n]` citations, or an explicit abstention.

The architecture diagram is in the [README](../README.md#1-architecture).

### 1.1 Test environment

| Item | Value |
|---|---|
| Host | Windows 11 Pro, Docker Desktop (WSL 2 backend), Docker Engine 29.9 |
| Docker VM | 8 vCPU, 3.7 GiB RAM (shared by **all** containers, including Locust) |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` via FastEmbed (ONNX, CPU), 384-d |
| LLM | Groq `openai/gpt-oss-120b` (free tier) |
| Vector DB | Qdrant v1.20.3, 3 nodes, collection: 3 shards × replication factor 2 |
| Corpus | 4 PDFs, 59 pages, 154 chunks (17 pages via OCR) |

## 2. Design decisions

| Decision | Why |
|---|---|
| One process per container, scale with replicas | Prometheus client metrics are per-process; one process per container keeps every replica's metrics correct and makes scaling a pure `--scale` operation. |
| **nginx** in front of every service (not only the gateway) | `docker compose --scale` creates containers but does not balance traffic: Docker DNS returns all IPs and most HTTP clients stick to one. nginx re-resolves service names every 5 s (`resolve`), round-robins across all replicas, ejects failed replicas for 10 s (passive health check) and retries the request on another replica. |
| Separate embedding service used by both pipelines | Guarantees identical model and preprocessing for indexing and querying, and lets the most CPU-heavy component scale on its own. |
| Model baked into the embedding image | New replicas start in seconds without downloading the model, and work offline. |
| Qdrant 3-node cluster, 3 shards × RF 2 | Shards spread data and search work across nodes; every shard has 2 copies, so any single node can fail without data loss or downtime. |
| Content-hash document IDs + deterministic point IDs | Re-uploading the same file is detected and skipped; re-indexing overwrites instead of duplicating. A new version of a file with the same name replaces the old version's chunks. |
| Two-level abstention | (1) If the best chunk's cosine similarity is below 0.30, the generation service abstains **without calling the LLM** (saves cost and quota); (2) otherwise the prompt instructs the LLM to answer only from context and to reply with a fixed abstention sentence when it cannot. |
| Bounded retries, timeouts and backpressure | Every inter-service call has a timeout and at most 2 retries with exponential backoff. The gateway caps in-flight queries per replica (64) and returns `503` + `Retry-After` instead of queueing forever. Generation is **not** retried by the gateway on HTTP errors, to avoid multiplying LLM calls (retry amplification); it retries the LLM itself. |
| Simulated LLM mode (`LLM_MODE=mock`) | The Groq free tier allows 10 requests/min and 100 requests/day per model, far below the load matrix (≈ 9 000 requests). The assignment allows a simulated LLM for infrastructure tests if reported separately (§5.3 shows the real-LLM run). |
| Locust in Docker | Windows App Control blocks Locust's compiled dependency (`geventhttpclient`) in the local venv. Running Locust as a compose service also lets it reach the load balancer on the internal network. |
| Ragas-equivalent evaluation without an LLM judge | Ragas needs several judge-LLM calls per question; the free tier cannot support 50 questions × several configurations. Metrics are computed deterministically with the system's own embedding model (§6.1). |

<!-- RESULTS SECTIONS BELOW ARE FILLED IN FROM MEASURED DATA -->
