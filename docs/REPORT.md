# Technical Report — Scalable RAG System with RAGOps

MLOps Assignment 03 · Insurance policy question answering over UBL Insurers policy wordings.

All numbers in this report were measured on the test machine described in §1.1 and come from the
files referenced next to them. Nothing is estimated unless explicitly labelled.

**Summary of results**

| Area | Result |
|---|---|
| Load test (simulated LLM, 1/2/4 replicas × 1–100 users) | 10 100 requests, **0 failures**. At 100 users 2 replicas give 30.6 req/s with P95 1.7 s vs 27.4 req/s / P95 3.9 s for 1 replica; 4 replicas add nothing on one 8-vCPU host. Bottleneck: CPU-bound embedding service. (§4) |
| Load test (real Groq LLM) | 1 user: 0 failures, 1.05 s average. 3 users exceed the free tier's 8 K tokens/min → 3/18 clean `429`s. Bottleneck: provider rate limit. (§4.5) |
| Load balancing | traffic split within ±4 % of even across replicas (§3) |
| Reliability | **11 / 11** failure scenarios pass, including replica, Qdrant-node and LLM outages and alert firing (§5) |
| RAG quality (50 questions) | best fully evaluated configuration gpt-oss-20b + top-k 10: faithfulness 0.935, answer correctness 0.564, context recall 0.889; unanswerable and irrelevant questions refused 100 %. **Reading the answers by hand found wrong ones that the metrics hid** (10 of 40 with gpt-oss-120b + top-k 5). After adding policy routing, top-k 10 and stricter prompt rules, 4 of the 24 hardest questions are still wrong, down from 10 (§6.3–6.5) |
| Bugs found by testing and fixed | keep-alive 502 race, failover not retrying POSTs, alert blind to fully stopped services, faithfulness metric too strict (§4.4, §6.1) |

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
| LLM | Groq `openai/gpt-oss-120b` (default) and `openai/gpt-oss-20b` (evaluation), free tier |
| Vector DB | Qdrant v1.20.3, 3 nodes, collection: 3 shards × replication factor 2 |
| Corpus | 4 PDFs, 59 pages, 154 chunks (17 pages via OCR) |

## 2. Design decisions

| Decision | Why |
|---|---|
| One process per container, scale with replicas | Prometheus client metrics are per-process; one process per container keeps every replica's metrics correct and makes scaling a pure `--scale` operation. |
| **nginx** in front of every service (not only the gateway) | `docker compose --scale` creates containers but does not balance traffic: Docker DNS returns all IPs and most HTTP clients stick to one. nginx re-resolves service names every 1 s (`resolve`), round-robins across all replicas, ejects failed replicas for 10 s (passive health check) and retries the request on another replica. |
| Separate embedding service used by both pipelines | Guarantees identical model and preprocessing for indexing and querying, and lets the most CPU-heavy component scale on its own. |
| Model baked into the embedding image | New replicas start in seconds without downloading the model, and work offline. |
| Qdrant 3-node cluster, 3 shards × RF 2 | Shards spread data and search work across nodes; every shard has 2 copies, so any single node can fail without data loss or downtime. |
| Content-hash document IDs + deterministic point IDs | Re-uploading the same file is detected and skipped; re-indexing overwrites instead of duplicating. A new version of a file with the same name replaces the old version's chunks. |
| Policy routing in retrieval | A question that names a policy ("motor", "abroad", "home insurance") is searched only in that policy's document; a question about several policies gives each one an equal share of the top-k slots. Rules are regular expressions in `services/retrieval/app.py`, replaceable with `DOCUMENT_ROUTES` and switched off with `ROUTE_DOCUMENTS=false` (§6.2). |
| Two-level abstention | (1) If the best chunk's cosine similarity is below 0.30, the generation service abstains **without calling the LLM** (saves cost and quota); (2) otherwise the prompt instructs the LLM to answer only from context and to reply with a fixed abstention sentence when it cannot. |
| Bounded retries, timeouts and backpressure | Every inter-service call has a timeout and at most 2 retries with exponential backoff. The gateway caps in-flight queries per replica (64) and returns `503` + `Retry-After` instead of queueing forever. Generation is **not** retried by the gateway on HTTP errors, to avoid multiplying LLM calls (retry amplification); it retries the LLM itself. |
| Simulated LLM mode (`LLM_MODE=mock`) | The Groq free tier allows 10 requests/min and 100 requests/day per model, far below the load matrix (≈ 10 000 requests). The assignment allows a simulated LLM for infrastructure tests if reported separately (§4.5 shows the real-LLM run). |
| Locust in Docker | Windows App Control blocks Locust's compiled dependency (`geventhttpclient`) in the local venv. Running Locust as a compose service also lets it reach the load balancer on the internal network. |
| Ragas-equivalent evaluation without an LLM judge | Ragas needs several judge-LLM calls per question; the free tier cannot support 50 questions × several configurations. Metrics are computed deterministically with the system's own embedding model (§6.1). |

## 3. Horizontal scaling and load balancing — verification

* `docker compose up -d --scale gateway=N --scale embedding=N --scale retrieval=N --scale generation=N`
  creates the replicas; nginx discovers them through Docker DNS within 1 s and Prometheus discovers
  them through `dns_sd_configs` within 10 s (`run_matrix.py` waits until every replica is healthy
  **and** scraped before each test).
* Traffic really reaches every replica. Per-replica request counts measured by Prometheus during the
  100-user runs (`load-testing/results/matrix/mock_final_summary.csv`, columns
  `gateway_replica_requests` / `embedding_replica_requests`):

| Replicas | Gateway requests per replica | Embedding requests per replica |
|---:|---|---|
| 1 | 1749 | 1782 |
| 2 | 1027 / 959 | 960 / 948 |
| 4 | 441 / 417 / 421 / 429 | 407 / 420 / 422 / 417 |

The split is within ±4 % of perfectly even (nginx round-robin).

## 4. Load testing

### 4.1 Method

* Tool: Locust 2.48 in a container on the same Docker network (`load-testing/locustfile.py`).
* Each virtual user sends `POST /ask` with one of 15 realistic policy questions (`top_k=5`) and then
  waits 1–3 s (think time). A request counts as **successful only if** it returns HTTP 200 with a
  non-empty answer and (unless it abstained) at least one source.
* Matrix: replicas **1, 2, 4** (gateway, embedding, retrieval and generation each scaled to N) ×
  concurrent users **1, 10, 25, 50, 100**; 60 s per run, spawn rate users/5 per second, 10 s cool-down.
  Driver: `load-testing/run_matrix.py`. CPU and memory come from `docker stats`, sampled every ~2 s
  during each run and averaged.
* **LLM: simulated** (`LLM_MODE=mock`, 1.0 s ± 20 % latency, no network call). The Groq free tier
  allows 10 requests/min and 100 requests/day per model, while the matrix sends ≈ 10 000 requests, so a
  real-LLM matrix is impossible on the free tier. The assignment permits a simulated LLM for
  infrastructure testing if reported separately — the real-LLM run is in §4.4.
* Upper bound of the workload: with ~1 s response time and 2 s average think time each user can send
  at most ~1 request every 3 s, i.e. **~0.33 × users req/s** (100 users → ~33 req/s).

### 4.2 Results (final build, simulated LLM)

Source: `load-testing/results/matrix/mock_final_summary.csv` (raw Locust CSVs alongside).
Graphs: `mock_final_comparison.png`, `mock_final_cpu_by_service.png`.

| Replicas | Users | Requests | Failed | Error % | Avg ms | Median ms | P95 ms | P99 ms | Req/s | CPU %¹ | Memory MB¹ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 19 | 0 | 0 | 1185 | 1200 | 1659 | 1659 | 0.32 | 77 | 1964 |
| 1 | 10 | 190 | 0 | 0 | 1074 | 1100 | 1300 | 1300 | 3.16 | 167 | 1999 |
| 1 | 25 | 473 | 0 | 0 | 1109 | 1100 | 1400 | 2500 | 7.81 | 238 | 1999 |
| 1 | 50 | 910 | 0 | 0 | 1231 | 1200 | 2700 | 3700 | 15.08 | 356 | 1993 |
| 1 | 100 | 1651 | 0 | 0 | 1526 | 1200 | 3900 | 6100 | 27.37 | 431 | 1988 |
| 2 | 1 | 22 | 0 | 0 | 995 | 1100 | 1200 | 1200 | 0.37 | 48 | 2320 |
| 2 | 10 | 202 | 0 | 0 | 976 | 1000 | 1200 | 1277 | 3.36 | 84 | 2244 |
| 2 | 25 | 490 | 0 | 0 | 1005 | 1000 | 1200 | 1300 | 8.12 | 176 | 2248 |
| 2 | 50 | 976 | 0 | 0 | 1038 | 1100 | 1300 | 1600 | 16.10 | 306 | 2270 |
| 2 | 100 | 1875 | 0 | 0 | 1168 | 1200 | 1700 | 2200 | **30.60** | 525 | 2248 |
| 4 | 1 | 15 | 0 | 0 | 2105 | 1300 | 9600² | 9600 | 0.25 | 153 | 2582 |
| 4 | 10 | 193 | 0 | 0 | 1058 | 1100 | 1500 | 2191 | 3.23 | 171 | 2546 |
| 4 | 25 | 476 | 0 | 0 | 1082 | 1100 | 1500 | 2000 | 7.96 | 282 | 2435 |
| 4 | 50 | 971 | 0 | 0 | 1048 | 1100 | 1300 | 1500 | 16.09 | 359 | 2406 |
| 4 | 100 | 1637 | 0 | 0 | 1634 | 1300 | 3900 | 8200 | 26.03 | 508 | 2443 |

**Total: 10 100 requests, 0 failures.**
¹ Sum over all containers of the stack (RAG services, Qdrant, nginx and the monitoring stack, not
Locust); 100 % = one CPU core, the Docker VM has 8 cores (800 %).
² Cold start: the first query on each freshly started embedding replica loads the ONNX session; with
only 15 requests in the run, these few slow first requests dominate the P95.

### 4.3 Analysis

* **Up to 50 users the system is not saturated** with any replica count: throughput equals the offered
  load (~0.32 × users) and the median stays at ~1.1 s, which is the simulated LLM time. Adding
  replicas changes nothing because nothing is queueing.
* **At 100 users one replica starts to queue:** P95 rises to 3.9 s and P99 to 6.1 s, and throughput is
  27.4 req/s (82 % of the ~33 req/s offered). **Two replicas remove the queueing:** 30.6 req/s (92 % of
  offered load), P95 1.7 s (−56 %), P99 2.2 s (−64 %).
* **Four replicas are not better than two on this machine.** 4 replicas × 4 services = 16 application
  processes plus 3 Qdrant nodes, nginx, the monitoring stack and Locust all share **8 vCPUs**. CPU use
  at 100 users is already 430–525 % (+ Locust), and the embedding service alone uses 257–353 %
  (`mock_final_cpu_by_service.png`). Adding processes beyond the number of free cores adds
  context-switching and ONNX thread contention instead of capacity, so P95 goes back to 3.9 s.
* **Bottleneck: the embedding service (CPU-bound ONNX inference)** — it consumes ~60–70 % of all CPU
  at 100 users; gateway (~60 %), retrieval (~35–45 %) and Qdrant (~25 %) follow. With a real LLM the
  bottleneck moves to the LLM API rate limit (§4.4).
* **Run-to-run variance near saturation is large.** The 100-user cells were measured several times
  (files `mock_summary.csv`, `mock_repeat_summary.csv`, `mock_final_summary.csv`): 2 replicas
  27.98 / 23.70 / 30.60 req/s, 4 replicas 19.87 / 25.45 / 26.03 req/s. Below 100 users results agree
  within a few percent. Conclusions about 2 vs 4 replicas at 100 users are therefore limited to "no
  improvement beyond 2 replicas on one 8-vCPU host"; real gains from 4 replicas need more hosts
  (e.g. Docker Swarm / Kubernetes nodes), or one ONNX thread per replica.
* **Memory** grows by ~150–200 MB per added embedding replica (model in memory) and ~40–60 MB per
  other replica; it does not grow with load.

### 4.4 Bugs found by load testing (and fixed)

| Symptom | Root cause | Fix | Evidence |
|---|---|---|---|
| 1 request per 100-user run failed with HTTP 502 (4-replica runs) | nginx kept idle upstream keep-alive connections for 60 s, uvicorn closes them after 5 s; nginx sometimes reused a connection the service had just closed ("upstream prematurely closed connection" in the nginx log) | nginx `keepalive_timeout 4s` per upstream **and** uvicorn `--timeout-keep-alive 65` | before: 1 failure in each of two 4-replica/100-user runs (`mock_summary.csv`, `mock_repeat_summary.csv`); after: 0 failures in 10 100 requests (`mock_final_summary.csv`). The 1-replica/100-user cell also improved (19.0 → 27.4 req/s, P95 8.4 → 3.9 s), but given the variance in §4.3 that cannot be attributed to the fix alone. |
| Stopping one of two gateway replicas made 6 of 30 queries fail with `504` instead of failing over | (1) nginx cached the stopped container's IP for up to 5 s, and connects to a vanished IP hang until the 2 s connect timeout; (2) nginx never retries a `POST` on another replica unless told it is safe | `resolver valid=1s`; `proxy_next_upstream ... non_idempotent` for `/ask` (read-only), `/generate` (connect failures only) and `/ingest` (de-duplicated), still bounded to failures within 15 s | reliability scenario 2: 30/30 after the fix (§5) |
| A completely stopped service would never raise `NoHealthyReplicas` | Prometheus discovers replicas through Docker DNS; stopped containers disappear from DNS, so there is no `up == 0` series | rule also uses `absent(up{job="..."})` | reliability scenario 11 (§5) |

When the host is overloaded the system degrades gracefully instead of hanging: in an intermediate run
with 4 replicas at 100 users (only the nginx half of the keep-alive fix applied,
`mock_after_keepalive_fix_summary.csv`) 20 of 1 073 requests ran into the gateway's 15 s retrieval
timeout during a burst of CPU contention and received a clean `504` response.

The load-test matrix was measured before the nginx failover change (`non_idempotent`, `resolver
valid=1s`) in the table above. That change only alters behaviour when a request fails; the final matrix
had no failed requests, so its numbers are unaffected.

### 4.5 Real LLM (Groq) — reported separately

Groq free-tier limits for `openai/gpt-oss-120b` (read from the API's `x-ratelimit-*` response headers
on 2026-12-19, and listed in Groq's rate-limit documentation): **10 requests/min, 100 requests/day,
8 000 tokens/min**, per model. One RAG query uses ~1 300–1 600 prompt tokens + ~200 completion tokens,
so the **token** limit allows only ~4 queries/minute — about 0.07 req/s for the whole system, regardless
of replicas.

Run: 1 replica, real LLM, each Locust user sends one query every 20 s (`constant_pacing(20)`), 120 s per
level (`run_matrix.py --llm-mode groq --label real`, results `load-testing/results/matrix/real_summary.csv`).

| Users | Requests | Failed | Error % | Avg ms | Median ms | P95 ms | Max ms | Req/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 0 | 0 | 1 055 | 1 100 | 1 400 | 1 418 | 0.06 |
| 3 | 18 | 3 | 16.7 | 2 379 | 1 300 | 9 399 | 9 400 | 0.17 |

* With 1 user the real end-to-end latency is ~1.1 s (LLM ~0.7–0.9 s + retrieval ~50 ms + overhead),
  close to the simulated 1.0 s used in the matrix.
* With 3 users (9 queries/min × ~1 600 tokens ≈ 15 K tokens/min) the **8 K tokens/min limit** is exceeded. Prometheus
  recorded 10 `rate_limit` LLM errors and 6 retries (`ragops_llm_errors_total`,
  `ragops_llm_retries_total`): the generation service honours short `Retry-After` values and retries
  (this produces the 9.4 s P95), and when the wait would be too long it returns a clean **429 "LLM API
  unavailable, please retry later"** — 3 of 18 requests — instead of hanging or crashing.
* Conclusion: with a real LLM the bottleneck is the **provider rate limit**, not CPU; horizontal scaling
  of our services cannot raise it. Production options: a paid tier, several API keys / providers behind
  the generation service, a response cache for repeated questions, or a smaller prompt (top-k 3).

## 5. Reliability and fault tolerance

`scripts/reliability_tests.py` injects each failure and records the observed behaviour
(full evidence: [`reliability/results.md`](../reliability/results.md)). Baseline: 2 replicas of every
stateless service, simulated LLM (except scenario 4). **Result: 11 / 11 scenarios pass.**

| # | Scenario (assignment §9) | Expected | Observed |
|---|---|---|---|
| 1 | Embedding replica fails | Requests routed to available replicas | 1 of 2 embedding replicas stopped → 30/30 queries `200` |
| 2 | Gateway replica fails | Load balancer routes around it | 1 of 2 gateway replicas stopped → 30/30 queries `200`, all served by the surviving replica |
| 3 | Qdrant node fails | Retrieval continues where replication permits | `qdrant-2` stopped → 20/20 searches returned 5 results (3 shards × RF 2 keep a live copy of every shard) |
| 4 | LLM API unavailable | Bounded retries, graceful error | real Groq client pointed at an unreachable address → exactly 3 attempts (0.5 s / 1 s back-off), then `503 "LLM API unavailable, please retry later"` after 1.8 s; service stays healthy |
| 5 | Invalid document | Log failure, keep running | `.txt` → 400, fake PDF → 400, truncated PDF → 422; ingestion healthy, 154 vectors unchanged |
| 6 | Duplicate document | Prevent duplicate indexing | re-upload → `status: duplicate`, 154 → 154 vectors |
| 7 | High concurrent load | Load balancing or backpressure | gateway limited to 2 in-flight queries: 20 simultaneous → 2 × `200`, 18 × `503` + `Retry-After` (no timeouts, no 500s). The load matrix (§4) shows load balancing. |
| 8 | Relevant context unavailable | Abstain | "price of Bitcoin", "bake a cake" → abstained, 0 LLM tokens |
| 9 | Ingestion while serving | Online pipeline unaffected | Home policy (14 OCR pages) re-indexed in 31 s while 4 users queried: 121 OK, 0 failed |
| 10 | Invalid request | 422, no crash | empty question / `top_k=500` / malformed JSON → 422 |
| 11 | Whole service down + alerting | Fast graceful error, alert fires | all generation replicas stopped → `502` in 4.1 s; `NoHealthyReplicas` and `ServiceDown` firing in Prometheus after ~40 s |

The first run of this suite (before the failover fix) passed 9/11: scenario 2 exposed the nginx
failover gap described in §4.4, and scenario 4 failed only because the test read container logs from
stdout while Python logs to stderr (test bug, fixed).

## 6. RAG evaluation

### 6.1 Method

* **Dataset:** [`evaluation/eval_dataset.json`](../evaluation/eval_dataset.json) — 50 questions:
  15 simple factual, 10 complex/conditional, 10 cross-document, 5 exclusion, 5 unanswerable
  (insurance questions the documents do not answer) and 5 irrelevant. Each answerable question has a
  reference answer and its (document, page) sources; all 10 sample queries from the assignment are
  included. All 50 answers were compared claim by claim with the PDF pages by an AI assistant
  (`ai_checked`; scanned pages were read as images): 39 were right and 11 were corrected (8 answers,
  3 source lists only), and every saved result was re-scored (`run_eval.py rescore`). They stay
  `verified: false` until the student has also checked them by hand.
* **Duplicate pages:** pages 9–10 of the home wording are a second scan of pages 7–8. The dataset lists
  them in `duplicate_pages`, so retrieving the copy counts as retrieving the original.
* **Runner:** [`evaluation/run_eval.py`](../evaluation/run_eval.py), Ragas-equivalent metrics computed
  without an LLM judge (the Groq free tier cannot afford several judge calls per question), using the
  system's own embedding model:

| Metric | Definition (answerable questions) |
|---|---|
| Faithfulness | share of answer sentences supported by the retrieved context: ≥ 70 % of stemmed content words present, or cosine ≥ 0.60 with a context sentence (calibrated: supported paraphrases 0.67–0.73, unsupported 0.19) |
| Answer relevancy | cosine(question, answer) |
| Context precision | Ragas average precision over the ranked chunks; a chunk is relevant if its (document, page) is a reference source |
| Context recall | share of reference (document, page) sources that were retrieved |
| Answer correctness | 0.5 × token-F1(answer, reference) + 0.5 × cosine(answer, reference) |
| Abstention | unanswerable and irrelevant questions must abstain (accuracy); answerable ones should not (false-abstention rate) |
| Latency | end-to-end `/ask` time measured by the gateway |

  Limitations: lexical/embedding metrics reward wording close to the reference and cannot detect
  negation ("is covered" vs "is not covered"); absolute values are therefore lower than an LLM judge
  would give and are mainly useful for **comparing configurations**. A sanity check with the simulated
  LLM (a fixed meaningless answer) scored faithfulness 0.00 and answer correctness 0.10, i.e. the
  metrics are not trivially satisfied.

### 6.2 Retrieval experiments: chunk size × overlap × top-k

The corpus was indexed into five collections (`scripts/ingest_all.py --chunk-tokens --overlap
--collection`) and the 40 answerable questions were run against each with top-k 3, 5 and 10
(`run_eval.py retrieval`, no LLM calls). Source: `evaluation/results/retrieval_experiment.csv`.

| Chunk tokens | Overlap | Chunks | top-k | Context precision | Context recall | Context words sent to LLM |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 10 % (default) | 154 | 3 | 0.715 | 0.686 | 520 |
| 256 | 10 % (default) | 154 | 5 | 0.711 | 0.801 | 855 |
| 256 | 10 % (default) | 154 | 10 | 0.636 | 0.889 | 1 722 |
| 256 | 0 % | 150 | 3 | 0.729 | 0.729 | 537 |
| 256 | 0 % | 150 | 5 | 0.713 | 0.805 | 880 |
| 256 | 0 % | 150 | 10 | 0.659 | 0.883 | 1 713 |
| 256 | 20 % | 164 | 3 | 0.742 | 0.682 | 501 |
| 256 | 20 % | 164 | 5 | 0.720 | 0.742 | 824 |
| 256 | 20 % | 164 | 10 | 0.636 | 0.830 | 1 657 |
| 512 | 10 % | 93 | 3 | 0.752 | 0.640 | 865 |
| 512 | 10 % | 93 | 5 | 0.717 | 0.717 | 1 387 |
| 512 | 10 % | 93 | 10 | 0.663 | 0.818 | 2 662 |
| 1024 | 10 % | 61 | 3 | 0.596 | 0.558 | 1 301 |
| 1024 | 10 % | 61 | 5 | 0.594 | 0.593 | 2 027 |
| 1024 | 10 % | 61 | 10 | 0.569 | 0.752 | 4 021 |

Findings:

* **top-k** is the strongest lever: going from 3 to 10 raises recall from ~0.70 to ~0.90 but lowers
  precision and triples the prompt size (more tokens, more cost, slower LLM, closer to the 8 K
  tokens/min free-tier limit).
* **Chunk size: smaller is better here.** 1024-token chunks are clearly worst (recall 0.61 at k=5):
  one vector has to represent several clauses, so similarity to a specific question is diluted. Because
  chunks never cross a page boundary, 1024-token chunks are often a whole page (61 chunks, not ~40).
* **Overlap** (0 / 10 / 20 %) changes recall by at most ±0.06 at k=5 with no consistent direction —
  within the noise of a 40-question set.
* **Chosen chunking: 256 tokens, 10 % overlap.** On retrieval metrics alone top-k 5 looked like the best
  balance (recall 0.80, precision 0.71, ~855 words), but the end-to-end results (§6.3–6.5) showed that
  it misses clauses, so the deployed default is now **top-k 10**.
* Average retrieval latency is 40–80 ms for every configuration (P95 ≤ 171 ms), negligible next to the LLM.

**Policy routing (added after the error analysis in §6.5).** The table above was measured without it.
Same collection (256 / 10 %), same questions, routing off and on
(`evaluation/results/routing_experiment.csv`):

| top-k | Precision off → on | Recall off → on |
|---:|---:|---:|
| 3 | 0.715 → 0.821 | 0.686 → 0.770 |
| 5 | 0.711 → 0.794 | 0.801 → 0.861 |
| 10 | 0.636 → 0.729 | 0.889 → 0.905 |

The routing rules were written while looking at these questions, so part of this gain may not carry over
to new questions. They also chose sensible policies for 13 questions outside the dataset.

### 6.3 End-to-end evaluation: LLM × top-k

All 50 questions were sent through the real system (`POST /ask` via the load balancer, real Groq LLM,
1 replica, paced to stay under the free-tier token limit). The LLM is selected per request with the
allow-listed `model` field. Sources: `evaluation/results/e2e_summary.csv` and
`evaluation/results/<config>_answers.jsonl` (every question, answer and score). These three runs were made
**before** policy routing and the stricter prompt rules; the current configuration is covered in §6.5.

| Metric | A: gpt-oss-120b, top-k 5 | B: gpt-oss-20b, top-k 5 | C: gpt-oss-20b, top-k 10 |
|---|---:|---:|---:|
| Faithfulness | 0.868 | 0.850 | **0.935** |
| Answer relevancy | 0.769 | 0.769 | 0.768 |
| Context precision | 0.711 | 0.711 | 0.636 |
| Context recall | 0.801 | 0.801 | **0.889** |
| **Answer correctness** | 0.488 | 0.469 | **0.564** |
| False abstention (answerable questions) | 12.5 % (5/40) | 15.0 % (6/40) | **2.5 % (1/40)** |
| Abstention accuracy — unanswerable | 100 % (5/5) | 100 % (5/5) | 100 % (5/5) |
| Abstention accuracy — irrelevant | 100 % (5/5) | 100 % (5/5) | 100 % (5/5) |
| Latency avg / P50 / P95 (s) | 0.93 / 0.86 / 1.99 | 0.81 / 0.73 / 1.57 | 0.84 / 0.87 / 1.24 |
| Prompt / completion tokens (50 q) | 63 982 / 9 287 | 63 982 / 9 496 | 115 433 / 10 377 |
| LLM cost for 50 questions | $0.0277 | $0.0143 | $0.0234 |
| Errors | 0 | 0 | 0 |

Answer correctness by category:

| Category | A | B | C |
|---|---:|---:|---:|
| Simple factual (15) | 0.544 | 0.552 | 0.653 |
| Complex / conditional (10) | 0.430 | 0.389 | 0.487 |
| Cross-document (10) | 0.486 | 0.444 | 0.541 |
| Exclusions (5) | 0.440 | 0.425 | 0.496 |

Findings:

* **Retrieving more context helps the answer more than a bigger model does.** Going from top-k 5 to 10
  with the same small model (B → C) raises answer correctness by +0.096, faithfulness by +0.085 and cuts
  false abstentions from 6 to 1, while unanswerable and irrelevant questions are still always refused.
  Switching the 20 B model for the 120 B model at top-k 5 (B → A) gains only +0.019 correctness at
  twice the price per token.
* This reverses the conclusion one would draw from retrieval metrics alone (§6.2 favoured top-k 5 for
  its higher precision): the LLM copes well with extra, partly irrelevant chunks, and the extra recall
  matters more. End-to-end evaluation was necessary to see this.
* **Cost of top-k 10:** ~1.8× prompt tokens (2 565 vs 1 422 per LLM call; 45 of the 50 questions
  reach the LLM, the 5 irrelevant ones are refused before it). Latency did not increase
  (Groq generation time dominates and the answer length is similar), but under the 8 K tokens/min free
  tier only ~2–3 queries/min fit instead of ~4. Quality matters more here, so **top-k 10 is the deployed
  default** (`DEFAULT_TOP_K`). The load tests in §4 sent `top_k=5` explicitly.
* **Cross-document questions** have low context recall (0.51 at k=5, 0.69 at k=10): with a single top-k
  list, one document often crowds out the other. Policy routing (§6.2) addresses this.
* Not run on all 50 questions (quota): gpt-oss-120b at top-k 10, so model size and top-k are not fully crossed.

### 6.4 Abstention analysis

* **No unanswerable or irrelevant question was answered.** 0 of 10 unanswerable/irrelevant questions received an answer
  in any configuration. Irrelevant questions (e.g. "price of Bitcoin", "World Cup") have a best-chunk
  similarity of 0.07–0.14, far below the 0.30 threshold, so they are refused **without an LLM call**
  (0 tokens). Unanswerable insurance questions (e.g. "Can I insure my spacecraft?", top similarity
  0.55) pass the threshold and are correctly refused by the LLM following the prompt rule.
* **False abstentions are an OCR problem.** In A and B, all wrongly refused questions (S09, S11, C04,
  C05, E01, plus X09 in B) concern the **motor and home wordings — the two scanned PDFs**. The relevant
  page was retrieved for 4 of the 5 (context recall 1.0), and the LLM *was* called (1 200–1 500 prompt
  tokens) but judged the OCR-garbled or implicit clause insufficient and followed the "answer only from
  context" rule. With top-k 10 the model sees more of the surrounding text and answers all but C04
  (claim documents: the motor wording describes the claim procedure but never lists required
  documents explicitly, so refusing is defensible).
* Refusing is the safer failure for an insurance assistant, but it is **not the only one**: some answered
  questions were answered wrongly (§6.5).

### 6.5 Error analysis: wrong answers the metrics did not show

The live system told a user that motor insurance does **not** cover flood damage. Section I(f) of the motor
policy covers it. That answer had scored 0.45 for correctness, like many right ones, because the metrics
compare wording and cannot see a contradiction. All saved answers were therefore graded against the
corrected references. "Wrong" means that the answer contradicts the policy, or presents an incomplete
answer as complete. The grading was done by an AI assistant and is a judgement; every verdict and reason
is in `evaluation/results/manual_grading.csv`.

| 40 answerable questions | A: 120b, k5 | B: 20b, k5 | C: 20b, k10 |
|---|---:|---:|---:|
| Acceptable | 25 | 24 | 33 |
| **Wrong** | **10** | **10** | **6** |
| Refused although answerable | 5 | 6 | 1 |

Causes and fixes:

| Cause | Example | Fix |
|---|---|---|
| A chunk starts in the middle of a list, and the LLM treats "not in this excerpt" as "not covered" | flood (S15): the chunk with "(f) flood" ranked 7th, outside top-k 5 | prompt rule 6: never conclude from absence; default top-k 10 |
| Clauses of another policy fill the top-k or are attributed to the wrong policy | international trip limit answered from the domestic policy (S04) | policy routing; prompt rule 7: use a clause only for its own policy |

**Re-test of the fixed system (D: gpt-oss-120b, top-k 10, routing, new prompt).** The daily Groq quota allowed
30 questions, not 50: all questions that A got wrong or refused, plus others chosen to look for
regressions. On the 24 answerable ones:

| Same 24 questions | A | B | C | **D (deployed)** |
|---|---:|---:|---:|---:|
| Acceptable | 9 | 8 | 17 | **19** |
| Wrong | 10 | 10 | 6 | **4** |
| Refused although answerable | 5 | 6 | 1 | 1 |
| Answer correctness (metric) | 0.389 | 0.347 | 0.510 | **0.547** |

All 5 unanswerable questions and the 1 irrelevant question tested were still refused. Flood is now answered
correctly. These are deliberately the hard questions, and the fixes were designed with them in view, so the
numbers show improvement on known failures, **not** the error rate of the whole system. A full 50-question
run of D is still to be done:
`python evaluation\run_eval.py e2e --name D_gptoss120b_k10 --model openai/gpt-oss-120b --top-k 10 --pacing 24`.

Still wrong in D: C07 (omits illness and death as trip-cancellation reasons), C09 (omits the Rs 500 limit on
self-authorised repairs), X04 (names two of the four policies that exclude terrorism) and E04 (omits war and
intoxication). C04 is still refused. **Answers must be checked against the policy before anyone relies on them.**

## 7. Known limitations

* **Single host.** All replicas share one 8-vCPU Docker VM, so scaling beyond 2 replicas does not add
  capacity (§4.3); a real deployment would spread replicas across nodes (Swarm / Kubernetes).
* **Simulated LLM for the load matrix.** The free Groq tier (10 req/min, 100 req/day, 8 K tokens/min
  per model) cannot sustain load tests; real-LLM numbers are reported separately (§4.5).
* **OCR quality.** The motor and home wordings are scanned; OCR errors ("Ifthe", "vamishes") reduce
  retrieval quality for those documents. Two Urdu pages of the domestic air travel wording have no
  usable text layer.
* **Section labels** carry over from the last detected heading, so a chunk at the top of a page can be
  labelled with the previous page's section.
* **Wrong answers are still possible** (§6.5), mostly incomplete lists. The deployed configuration has been
  tested on 30 of the 50 questions.
* **Evaluation metrics** are lexical/embedding-based (no LLM judge) and cannot detect a contradiction. The
  reference answers were checked against the PDFs by an AI assistant; the student's own check is pending.
* **Policy routing** uses keyword rules for these four documents. A new document is still searched by
  questions that name no policy, but needs its own rule to be found by questions that do.
* **Load and reliability results** (§4, §5) were measured before routing was added. Searching with one Qdrant
  node stopped was repeated afterwards (30/30 searches returned 5 results); the other tests were not.
* **Qdrant storage size** is not in Qdrant's own Prometheus endpoint, so a small exporter
  (`monitoring/qdrant-storage/exporter.py`) measures the three data volumes for the dashboard.
* **Live URL.** Grafana is published through an optional Cloudflare quick tunnel (README section 6). The URL is temporary: it changes on every start and works only while the host is running. A permanent URL needs a VM or a named tunnel.
* Monitoring images use the `latest` tag that was pulled during development; pin versions for production.
