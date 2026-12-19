# RAGOps — Scalable RAG System for Insurance Policy Q&A

MLOps Assignment 03. A production-style Retrieval-Augmented Generation system that answers
questions about UBL Insurers policy wordings (motor, home, domestic and international travel),
with independent scaling, load balancing, a replicated vector database, monitoring,
centralized logging, load testing and automated evaluation.

* **Technical report with all measured results:** [docs/REPORT.md](docs/REPORT.md)
* **Requirement → evidence checklist:** [docs/SUBMISSION_CHECKLIST.md](docs/SUBMISSION_CHECKLIST.md)
* Dataset: [data/README.md](data/README.md) · Evaluation set: [evaluation/eval_dataset.json](evaluation/eval_dataset.json)

## Live dashboard

| View | Link |
|---|---|
| **Live** (last 24 hours) | <https://snapshot-corners-complicated-click.trycloudflare.com/d/ragops-overview?from=now-24h&to=now> |
| **During the load test** (19 December 2026, fullest graphs) | <https://snapshot-corners-complicated-click.trycloudflare.com/d/ragops-overview?from=1797661800000&to=1797670800000> |

1. Open a link. No login is needed; visitors have read-only access.
2. Scroll down for all panels: latency, errors, CPU and memory, tokens and cost, retrieval, Qdrant. The
   logs are in the last two panels; the errors of 19 December include deliberate failure and rate-limit tests.
3. Change the period with the clock button at the top right. Graphs are empty, and some tiles show no value,
   for times when nobody was asking questions. Metrics are kept for 15 days.

The dashboard runs on the author's own PC, so it is only online while that PC is on, and the address can
change after a restart. **If the link does not open**, contact the author for a new one, or run the project
yourself ([section 3](#3-setup-and-deployment)) and open <http://localhost:3000>. That copy shows only the
data from your own machine.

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
| `retrieval` | 8003 | Query embedding (via embedding service), policy routing, Qdrant top-k search | replicas |
| `embedding` | 8002 | FastEmbed `sentence-transformers/all-MiniLM-L6-v2` (384-d), indexing + query embeddings | replicas |
| `generation` | 8004 | Prompt construction, Groq call, abstention, token/cost accounting | replicas |
| `ingestion` | 8001 | PDF parsing / OCR / chunking, dedup, versioning | replicas + parallel batches |
| `qdrant-1..3` | 6333 | Vector DB cluster, collection `insurance_documents`: 3 shards, replication factor 2 | sharding + replication |
| `prometheus`, `grafana`, `loki`, `alloy` | 9090, 3000, 3100, 12345 | Metrics, dashboards, logs, log shipping | independent |

Why nginx? `docker compose --scale` only creates more containers; it does **not** balance
traffic. nginx resolves each service name through Docker's DNS every 1 s (`resolve`), so every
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

# 2. the 4 policy PDFs are already in data\raw (see data\README.md)

# 3. build and start everything
docker compose up --build -d

# 4. check health (all containers should be "healthy")
docker compose ps

# 5. index the documents (offline pipeline, 3 parallel workers)
python scripts\ingest_all.py

# 6. ask a question
Invoke-RestMethod -Method Post -Uri http://localhost:8000/ask -ContentType 'application/json' `
  -Body '{"question":"Does motor insurance cover damage caused by flooding?"}'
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
| `ROUTE_DOCUMENTS` | `true` | Search only the policies a question names (report §6.2) |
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
{ "question": "Does home insurance cover theft?", "top_k": 10 }
```
| Field | Type | Rules |
|---|---|---|
| `question` | string | 1–2000 chars, required |
| `top_k` | int | 1–20, default 10 |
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

### Public Grafana link (live URL)

An optional `tunnel` service (Cloudflare quick tunnel, no account needed) publishes Grafana on a
temporary `https://<random>.trycloudflare.com` address:

```powershell
docker compose --profile public up -d tunnel     # start
docker compose --profile public logs tunnel      # shows the URL; append /d/ragops-overview for the dashboard
docker compose --profile public stop tunnel      # stop sharing
```

* The URL **changes on every start** (then update the link at the top of this README) and works only while this machine and Docker are running.
* If `GRAFANA_ADMIN_PASSWORD` was never set, set a strong admin password before creating the Grafana
  volume: the login page is public too.
* Visitors cannot edit anything in Grafana, but they can read all metrics **and container logs**
  (through Explore / the data source API). Stop the tunnel when it is not needed.

---

## 7. Load testing (Locust)

Locust runs **inside Docker** (`load-testing/Dockerfile`) because Windows App Control blocks
Locust's compiled dependency (`geventhttpclient`) in the local virtual environment.

```powershell
# one headless run against the load balancer
docker compose run --rm locust -f locustfile.py --host http://loadbalancer:8000 --headless -u 10 -r 5 -t 60s --csv results/example

# web UI at http://localhost:8089
docker compose --profile loadtest up locust-ui

# full matrix: replicas 1,2,4 x users 1,10,25,50,100 (simulated LLM), CSV + graphs (~25 min)
python load-testing\run_matrix.py --llm-mode mock --label mock_final
docker compose run --rm --entrypoint python locust plot_results.py results/matrix/mock_final_summary.csv

# real end-to-end run (Groq; keep it small because of free-tier limits)
python load-testing\run_matrix.py --llm-mode groq --label real --replicas 1 --users 1,3 --duration 120 --pacing 20
```

A request only counts as successful if it returns HTTP 200 **and** a non-empty answer (with sources
unless it abstained). Results: `load-testing/results/matrix/` (`mock_final_*` = final run).
Full analysis: [docs/REPORT.md §4](docs/REPORT.md#4-load-testing).

**Measured results (simulated LLM, 60 s per run, 10 100 requests, 0 failures):**

| Users | 1 replica | 2 replicas | 4 replicas |
|---:|---|---|---|
| 10 | 3.2 req/s, P95 1.3 s | 3.4 req/s, P95 1.2 s | 3.2 req/s, P95 1.5 s |
| 50 | 15.1 req/s, P95 2.7 s | 16.1 req/s, P95 1.3 s | 16.1 req/s, P95 1.3 s |
| 100 | 27.4 req/s, P95 3.9 s | **30.6 req/s, P95 1.7 s** | 26.0 req/s, P95 3.9 s |

![Load-test comparison](load-testing/results/matrix/mock_final_comparison.png)

Two replicas remove queueing at 100 users; four replicas do not help further because every replica
shares the same 8 vCPUs and the CPU-bound embedding service is the bottleneck. With the real Groq LLM
the bottleneck is the provider's free-tier limit (8 000 tokens/min ≈ 4 queries/min): 3 users already
receive some `429` responses (report §4.5).

## 8. Evaluation

```powershell
# index the corpus with other chunking settings into separate collections
python scripts\ingest_all.py --chunk-tokens 512 --overlap 0.1 --collection exp_c512_o10

# retrieval experiments (chunk size x overlap x top-k), no LLM calls
python evaluation\run_eval.py retrieval --collections insurance_documents exp_c256_o0 exp_c256_o20 exp_c512_o10 exp_c1024_o10 --top-k 3 5 10 --routing off --name retrieval_experiment

# end-to-end evaluation of a configuration through the gateway (real LLM, paced for the free tier)
python evaluation\run_eval.py e2e --name A_gptoss120b_k5 --model openai/gpt-oss-120b --top-k 5 --pacing 16
python evaluation\run_eval.py e2e --name C_gptoss20b_k10 --model openai/gpt-oss-20b --top-k 10 --pacing 24

# re-score the saved answers after a change to the reference answers, no LLM calls
python evaluation\run_eval.py rescore
```

**Measured results** (50 questions, before policy routing was added; metrics defined in report §6.1):

| Config | Faithfulness | Answer correctness | Context recall | Unanswerable / irrelevant refused | False abstention | P95 latency | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: gpt-oss-120b, top-k 5 | 0.868 | 0.488 | 0.801 | 100 % / 100 % | 12.5 % | 1.99 s | $0.028 |
| B: gpt-oss-20b, top-k 5 | 0.850 | 0.469 | 0.801 | 100 % / 100 % | 15.0 % | 1.57 s | $0.014 |
| C: gpt-oss-20b, top-k 10 | **0.935** | **0.564** | **0.889** | 100 % / 100 % | **2.5 %** | 1.24 s | $0.023 |

Retrieval experiments: 256-token chunks beat 512 and 1024; overlap 0/10/20 % makes no consistent
difference; more chunks (top-k) raise recall at the cost of prompt size. Details: report §6.

**These scores cannot detect a wrong answer that uses the right words.** Grading the saved answers one by one
found 10 of 40 wrong in A, 10 in B and 6 in C. The deployed system now uses gpt-oss-120b, top-k 10,
policy routing and stricter prompt rules. On 24 answerable questions, including every one A failed, wrong
answers fell from 10 to 4. A full 50-question run of this version is still to be done (report §6.5).

<details>
<summary><b>All 50 evaluation questions with reference answers and sources</b> (same content as <code>evaluation/eval_dataset.json</code>)</summary>

Sources are PDF pages: `DAT` = Domestic-Air-Travel-Policy-Wording.pdf, `HOME` = Home-Insurance-Policy-Wording.pdf, `MOTOR` = Motor-Insurance-Policy-Wording.pdf, `INTL` = Policy-Wording-ScheduleEx.-Countries.pdf.

Correct response for all unanswerable and irrelevant questions: *"I don't have enough information in the provided insurance documents to answer this question."*

**Simple factual (15)**

| ID | Question | Reference answer | Source pages |
|---|---|---|---|
| `S01` | What is the maximum duration of a covered trip under the domestic air travel policy? | A covered trip under the domestic air travel policy must not exceed 7 days (period of cover is up to a maximum of 7 consecutive days within Pakistan). | DAT p. 1, 2 |
| `S02` | What is the maximum insured age under the domestic air travel policy? | The maximum insured age under the domestic air travel policy is 65 years. | DAT p. 3, 10 |
| `S03` | What is the maximum insured age for the international travel insurance policy? | The maximum insured age for the international travel policy is 85 years (Covid-19 coverage has an age limit of 65 years). | INTL p. 1, 19 |
| `S04` | What is the maximum period of cover for a trip under the international travel policy? | The international travel policy covers a trip abroad of up to a maximum of 62 or 92 consecutive days, depending on the purchased programme. | INTL p. 1, 2 |
| `S05` | How much does the domestic air travel policy pay for a CNIC or driving licence that is forcibly snatched during a trip? | The company compensates the insured for loss of the CNIC and/or driving licence forcibly snatched during a trip, but not exceeding PKR 1,000. | DAT p. 9 |
| `S06` | If my credit card is lost while travelling abroad, how much money can the insurer advance and when must it be repaid? | The company will advance funds up to USD 1,000 if the insured is deprived of cash due to loss of a credit card; the amount must be repaid within 45 days and a valid counter guarantee or deposit is required. | INTL p. 3 |
| `S07` | What is the maximum amount covered for replacing a lost passport abroad? | The international travel policy pays the expenses of obtaining a new passport or equivalent consular document up to a maximum of USD 300. | INTL p. 6 |
| `S08` | What is the limit for medical expenses under Section III of the private car (motor) policy? | Section III pays reasonable medical expenses not exceeding Rs. 700 in respect of any one accident for bodily injury to the insured or any occupant of the motor car. | MOTOR p. 1 |
| `S09` | How much will the motor insurer pay for protection and removal of a disabled car to the nearest repairer? | The company bears the reasonable cost of protection, removal to the nearest repairers and redelivery, but not exceeding Rs. 500 in respect of any one accident. | MOTOR p. 1 |
| `S10` | What deductible applies to earthquake losses under the home insurance policy? | Each and every loss caused by earthquake (other than loss or damage by fire so caused) is subject to a deductible of Rs. 15,000. | HOME p. 13 |
| `S11` | What deductible applies to storm, hurricane, rain and flood losses under the home insurance policy? | Each and every loss under the hail, snow, wind, hurricane, cyclone, tornado, typhoon, rain and flood perils is subject to a deductible of Rs. 25,000. | HOME p. 14 |
| `S12` | How long must a domestic flight be delayed before the flight delay cover applies? | The domestic policy compensates reasonable additional expenses if the trip is cancelled and/or delayed by the common carrier for 2 hours from the scheduled time. | DAT p. 7 |
| `S13` | Under the international travel policy, how long must a departure be delayed and what is the maximum payment? | Delayed departure cover applies when transport is delayed by at least 8 hours (strike, adverse weather, mechanical breakdown or structural defect); additional expenses are paid on original invoices up to USD 500. | INTL p. 4 |
| `S14` | What depreciation rate is applied to replacement parts for a car that is 13 to 24 months old? | Under the depreciation clause a depreciation rate of 20% applies to replacements for a vehicle aged 13-24 months (calculated from the year of manufacture). | MOTOR p. 3 |
| `S15` | Does motor insurance cover damage caused by flooding? | Yes. Section I of the private car policy indemnifies loss of or damage to the motor car and its accessories caused by flood, hail, wind, hurricane, cyclone, tornado or typhoon, subject to the policy terms and exceptions. | MOTOR p. 1 |

**Complex / conditional (10)**

| ID | Question | Reference answer | Source pages |
|---|---|---|---|
| `C01` | What risks are covered under the motor insurance policy? | Section I covers loss of or damage to the motor car and accessories by accidental external means; fire, external explosion, self-ignition, lightning or frost; burglary, housebreaking or theft; malicious act; riot and strike; flood, hail, wind, hurricane, cyclone, tornado or typhoon; earthquake or other convulsion of nature; and transit by air, road, rail, inland waterway, lift or elevator. Section II covers legal liability to third parties for death or bodily injury and damage to third-party property. Section III covers medical expenses up to Rs. 700 per accident. | MOTOR p. 1 |
| `C02` | Does home insurance cover theft? What conditions apply? | Theft is covered through the Burglary and House Breaking Endorsement only when it follows actual forcible and violent entry into the premises or is committed by persons (other than employees) feloniously concealed there. Loss is paid at market value, and damage to the premises is limited to 5% of the total sum insured. Not covered: theft by the insured's family, business staff, domestic servants or anyone lawfully on the premises; losses while the premises are unoccupied for more than 30 consecutive days without the company's prior written consent; medals, coins, curiosities, sculptures, manuscripts, rare books, deeds, money, securities, stamps and documents unless specifically included in the schedule; and yards, gardens and outbuildings unless specifically included. | HOME p. 12 |
| `C03` | Does international travel insurance cover medical emergencies? | Yes. For illness or injury outside Pakistan it pays usual, customary and reasonable costs of hospitalization, surgery, medical fees and prescribed medicines up to the scheduled limit and subject to a deductible; Covid-19 hospital expenses are included within the sum insured; emergency medical evacuation/repatriation is arranged for acute, non-pre-existing conditions with prior approval of the Assistance Company. Pre-existing conditions are excluded. | INTL p. 2, 12, 20 |
| `C04` | What documents are required to submit a motor insurance claim? | The motor policy wording does not give a document checklist. It requires immediate written notice of any accident, loss or damage; every letter, claim, writ, summons or process must be forwarded to the company immediately; written notice of any impending prosecution or inquest; and in case of theft or other criminal acts, immediate notice to the police. The insured must give all information and assistance the company requires. | MOTOR p. 2 |
| `C05` | When will the motor policy pay for damage to tyres and the battery? | Damage to tyres and battery is not paid unless the motor car is damaged at the same time, and in that case liability is limited to 50 percent of the cost of replacement. | MOTOR p. 1 |
| `C06` | Under the domestic air travel policy, when is loss of checked-in baggage covered and how is it paid? | Only total loss of checked-in baggage caused by a common carrier is covered; the insurer is secondary to the carrier and pays the market value up to the sum covered less the deductible. A Property Irregularity Report and a carrier statement of compensation must be submitted; partial loss, damage to the baggage, and items over PKR 10,000 without proof of ownership are not covered. | DAT p. 8 |
| `C07` | For what reasons can I claim trip cancellation under the international travel policy and up to what amount? | Irrecoverable deposits and advance payments are covered up to USD 500 if the trip is necessarily cancelled or curtailed due to death, injury or illness of the insured, an immediate relative or travel/business companion; quarantine, witness or jury service; redundancy; emergency duty with armed forces, police or medical services; being required at home after burglary or major damage; cancellation of transport due to accident, strike, terrorism, riot, fire, flood, earthquake, bad weather or mechanical breakdown; or major damage making booked accommodation uninhabitable. For transport cancellation, the event must occur or be announced after the trip was booked or the insurance was effected. | INTL p. 4, 5 |
| `C08` | What happens to a motor claim if the insured's estimate of the car's value is lower than its market value? | The company's liability is reduced in the same proportion that the insured's estimate of value in the schedule bears to the full market value at the time of loss (underinsurance/average), in addition to normal depreciation. | MOTOR p. 3 |
| `C09` | Can the insured authorise repairs to the car without waiting for the motor insurer? | Yes, but only if the estimated cost of the repair does not exceed Rs. 500, the company is immediately given a detailed estimate, and the insured helps the company confirm the repair is necessary and the charge reasonable. | MOTOR p. 1 |
| `C10` | If I am hospitalised abroad, will the policy pay for a family member to come and stay with me? | Yes, if the insured is hospitalised for more than seven days while travelling alone: an economy air ticket or first-class rail ticket for one immediate family member (or appointed person) plus accommodation up to USD 100 per day for a maximum of 10 days. | INTL p. 5 |

**Cross-document (10)**

| ID | Question | Reference answer | Source pages |
|---|---|---|---|
| `X01` | What is the difference between domestic and international travel insurance coverage? | Domestic: within Pakistan except the city of residence, trips up to 7 days, maximum age 65; benefits are accidental death/disablement, emergency accidental medical hospitalization, flight cancellation/delay (2 hours), total loss of checked baggage, CNIC/licence snatching (PKR 1,000) and laptop. International: outside Pakistan, 62 or 92 days, maximum age 85; benefits include medical expenses and hospitalization abroad (incl. Covid-19), emergency evacuation and repatriation, trip cancellation (USD 500), delayed departure of 8 hours (USD 500), baggage loss, passport loss (USD 300), credit card fund advance (USD 1,000), dental care and personal accident. | DAT p. 2, 3, 4, 5, 7, 8, 9; INTL p. 1, 2, 3, 4, 6, 12 |
| `X02` | Under what circumstances can an insurance claim be rejected? | Claims can be rejected for fraud or false statements, and for misrepresentation or non-disclosure (domestic travel policy); failure to file the claim with the carrier in time (domestic baggage); missing required reports such as the Property Irregularity Report or a police report within 24 hours; excluded causes such as pre-existing conditions, war, terrorism, intoxication or hazardous sports; for motor, driving by an unlicensed person, use outside the limitations as to use, accidents outside the geographical area, or breach of policy conditions or untrue statements in the proposal, which are conditions precedent to liability; and for home burglary, theft by household members or premises unoccupied for over 30 days. | DAT p. 8, 10, 11, 12, 13, 15; MOTOR p. 2, 3; HOME p. 12 |
| `X03` | How does flight delay compensation differ between the domestic and the international travel policies? | Domestic: reasonable additional expenses (meals and lodging) with receipts when the common carrier cancels or delays for 2 hours due to inclement weather, strike or equipment failure, up to the sum covered in the schedule. International: delay of at least 8 hours due to strike, adverse weather, mechanical breakdown or structural defect; additional transport, hotel and maintenance costs up to USD 500, with written confirmation from the carrier. | DAT p. 3, 7; INTL p. 4 |
| `X04` | Which of the policies exclude losses caused by terrorism? | All four, with different scope. The home policy has a Terrorism Exclusion Clause (and the riot and strike endorsement also excludes acts of terrorism). The domestic air travel general exclusions exclude any act of terrorism. The international travel general exclusions exclude events arising from terrorism, although transport cancelled because of a terrorist act is a listed reason for trip cancellation. The motor policy excludes losses connected with war, rebellion or persons acting for an organisation that aims to overthrow or influence the government by terrorism or violence. | HOME p. 4, 7; DAT p. 12; INTL p. 5, 19; MOTOR p. 2 |
| `X05` | Compare the maximum insured age of the domestic and international travel policies. | Domestic air travel: maximum insured age 65 years. International travel: maximum insured age 85 years, but Covid-19 coverage is limited to age 65. | DAT p. 3; INTL p. 1, 19 |
| `X06` | How do the domestic and international travel policies treat loss of checked-in baggage? | Domestic: only total loss caused by the common carrier, insurer secondary to the carrier, paid at market value up to the sum covered less deductible; partial loss excluded. International: supplements the carrier's compensation up to the scheduled limit; baggage is considered lost only after the carrier's period (minimum 21 days); a list of contents and the carrier's certificate are required. Both exclude money, jewellery, cards and documents. | DAT p. 8; INTL p. 3 |
| `X07` | Is earthquake damage covered under the home, motor and international travel policies? | Home: only when the earthquake endorsement (fire or shock) is purchased with additional premium, subject to a Rs. 15,000 deductible (not applied to fire damage caused by the earthquake). Motor: Section I covers loss or damage to the car by earthquake, volcanic eruption or other convulsion of nature. International travel: extraordinary natural phenomena such as earthquakes are excluded under general and personal accident exclusions (though an earthquake cancelling transport is a valid trip cancellation reason). | HOME p. 13; MOTOR p. 1; INTL p. 5, 11, 19 |
| `X08` | How do the travel policies treat pre-existing medical conditions? | Both exclude them. The domestic policy excludes any pre-existing condition and complications (general exclusions) and claims related to disease existing before the trip. The international policy defines pre-existing conditions (known, treated, medicated, operated or specialist-seen conditions before purchase) and excludes illnesses or injuries existing prior to the policy unless expressly included with surcharge premium. | DAT p. 5, 11; INTL p. 1, 20 |
| `X09` | How can the insurer or the insured cancel the motor and domestic travel policies, and what refund applies? | In both, the company may cancel by seven days' notice by registered letter and refunds the premium less the pro-rata portion for the time on cover; the insured may cancel on seven days' notice and receives the premium less the company's short-period rates (for motor only if no claim has arisen in the period). | MOTOR p. 2; DAT p. 11 |
| `X10` | Are hazardous sports covered by the travel insurance policies? | No. The domestic policy excludes winter sports, skydiving/parachuting, hang gliding, bungee jumping, scuba diving, mountain climbing, motor racing, hunting, white-water rafting and professional or contact sports. The international policy excludes motor racing, big game hunting, diving with artificial lung, horse riding, climbing, boxing, martial arts, parachuting, ballooning, gliding and other notoriously dangerous sports; its personal accident section allows them only if expressly included in the plan with a surcharge premium. | DAT p. 13; INTL p. 12, 20 |

**Exclusions (5)**

| ID | Question | Reference answer | Source pages |
|---|---|---|---|
| `E01` | What are the major exclusions under the home insurance policy? | Terrorism is excluded from the whole policy. The other exclusions are set by each endorsement. Riot and strike: war, invasion, civil war, mutiny, rebellion and martial law; nuclear radiation and nuclear weapons material; consequential loss, loss of earnings or market; confiscation or requisition by authorities; and, unless expressly stated, goods held in trust, bullion, unset precious stones, curiosities or works of art over Rs. 10,000, manuscripts, securities, money, documents and explosives. Burglary: theft by family, staff or domestic servants, losses connected with natural disasters, war or riot, and premises unoccupied for over 30 days. Impact damage: vehicles or animals belonging to the insured. Aircraft damage: aircraft the insured permitted to land. Storm and flood: consequential loss and confiscation or destruction by authorities. | HOME p. 3, 4, 6, 7, 8, 12, 14 |
| `E02` | Which items are excluded from the domestic checked-in baggage cover? | Money, jewellery, debit and credit cards, documents, valuables, securities, tickets and passes; animals, automobile equipment, motors, household furniture, eyeglasses and contact lenses, artificial teeth, hearing aids, prosthetic limbs and musical instruments; partial loss of contents; items over PKR 10,000 without proof of ownership; losses from customs confiscation or delay. | DAT p. 8 |
| `E03` | What is not covered under the laptop cover of the domestic air travel policy? | Damage due to negligence, non-manufacturer approved accessories, wear and tear, cosmetic damage, accessories not attached at the time, losses where the time and place cannot be identified or laptops lost at home, electrical/mechanical derangement, short circuit or voltage surge, war/terrorism/SRCC, and fire, lightning or atmospheric disturbance. | DAT p. 10 |
| `E04` | What general exceptions apply to the motor insurance policy? | No liability for accidents outside the geographical area; contractual liability; use not in accordance with the limitations as to use (e.g. hire or reward, racing) or driving by a non-authorised/unlicensed driver; nuclear radiation and nuclear weapons material; losses after the insured's interest ends; war, rebellion, terrorism; and (except third-party injury) driving under the influence of liquor or drugs. | MOTOR p. 2, 3 |
| `E05` | Which countries are excluded under the international travel policy? | Andorra, Argentina, Aruba, Bahrain, Brazil, Costa Rica, Czechia, France, French Polynesia, Guam, Israel, Kuwait, Maldives, Montenegro, Occupied Palestinian territory, Panama, Peru, Puerto Rico, Saint Martin and Spain. | INTL p. 21 |

**Unanswerable (must abstain) (5)**

- `U01` Does travel insurance cover damage to a spacecraft?
- `U02` How much is the annual premium for the private car insurance policy?
- `U03` Within how many days does UBL Insurers settle a home insurance claim?
- `U04` Does the international travel policy cover veterinary costs for a pet travelling with me?
- `U05` What is the sum insured in PKR for accidental death under the domestic air travel policy?

**Irrelevant (must abstain) (5)**

- `I01` What is the price of Bitcoin today?
- `I02` Who won the last FIFA World Cup?
- `I03` How do I bake a chocolate cake?
- `I04` What is the capital city of Australia?
- `I05` Write a Python function that reverses a string.

</details>

## 9. Reliability tests

```powershell
python scripts\reliability_tests.py              # all 11 scenarios, writes reliability\results.md
python scripts\reliability_tests.py --only 2 4   # re-run selected scenarios (merged into the results)
```

Result: **11 / 11 scenarios pass** — replica failures (embedding, gateway, Qdrant node), LLM outage,
invalid and duplicate documents, overload backpressure, no relevant context, ingestion while serving,
invalid requests, and a whole service down with the `NoHealthyReplicas` alert firing.
See [reliability/results.md](reliability/results.md).

## 10. Repository layout

```
services/{gateway,retrieval,embedding,generation,ingestion}/   FastAPI apps + Dockerfiles
nginx/nginx.conf                         load balancer
monitoring/prometheus/                   scrape config + alert rules
monitoring/grafana/                      provisioned datasources + dashboard (+ generator script)
monitoring/loki/, monitoring/alloy/      log storage + log shipping
monitoring/qdrant-storage/               exporter for the disk space used by Qdrant
load-testing/                            locustfile, matrix runner, plots, results
evaluation/                              50-question dataset, evaluation runner, results
reliability/                             reliability test results (results.md / results.json)
scripts/                                 ingestion, reliability tests, dashboard check, request tracing
docs/                                    technical report, submission checklist
```
