# Online pipeline architecture

```mermaid
flowchart LR
  C[Client / Locust] -->|:8080| LB[nginx LB]
  LB --> GW1[gateway x N]
  GW1 -->|:8002 via LB| RT[retrieval x N]
  RT -->|:8001 via LB| EM[embedding x N]
  RT --> QD[(Qdrant)]
  RT -. query-embedding cache .-> RD[(Redis)]
  GW1 -. answer cache .-> RD
  GW1 -->|:8003 via LB| GN[generation x N]
  GN --> LLM[(LLM API / mock-llm)]
  ING[ingestion workers - offline] -->|:8001 /embed| EM
  ING -->|upsert| QD
  subgraph Observability
    P[Prometheus] --- G[Grafana]
    PT[Promtail] --> L[Loki] --- G
    CA[cAdvisor] --> P
  end
  GW1 & RT & EM & GN & QD -.metrics.-> P
  GW1 & RT & EM & GN & LB -.JSON logs.-> PT
```

## Request flow
1. Gateway validates the request, applies backpressure (`MAX_INFLIGHT_QUERIES` per replica, else `429 + Retry-After`) and checks the Redis answer cache.
2. Retrieval embeds the query through the embedding tier (Redis-cached), searches Qdrant top-k and returns chunks with cosine scores.
3. **Abstain gate**: chunks below `MIN_RETRIEVAL_SCORE` are dropped. If none remain, the gateway answers "not found" without calling the LLM (no cost, no hallucination).
4. Generation builds a numbered-context prompt and calls the LLM. The prompt forces `[n]` citations and the token `INSUFFICIENT_CONTEXT` when the context does not answer the question. That token is reported as `abstained: true, abstain_reason: model_declined`.
5. The response carries `sources` (filename, page, section, chunk id), per-stage timings, tokens and estimated cost.

## Design decisions
| Decision | Reason |
|---|---|
| 4 separate stateless services + nginx | each tier scales independently (`--scale embedding=4`); the embedding tier is CPU-bound while generation is I/O-bound |
| nginx with runtime DNS re-resolution | picks up new/dead replicas without reloads; retries the next replica on connect errors/502-504, which gives the "replica fails -> traffic re-routed" behaviour |
| One uvicorn worker per container | scale with replicas, per-replica metrics stay accurate, CPU limits are meaningful |
| Retries live in exactly one layer per dependency | retrieval -> embedding 3 attempts; retrieval -> Qdrant 2; generation -> LLM 3 (inside the generation service only). The gateway never retries generation HTTP errors, otherwise one LLM outage multiplies into 6+ billed calls |
| Per-replica concurrency caps (gateway in-flight, LLM semaphore) | overload turns into fast 429s instead of unbounded queues and timeouts |
| Redis is optional | every cache error degrades to a miss; the system works without Redis |
| Answer cache TTL 10 min | cached answers can lag behind newly indexed documents; keep short, or disable with `CACHE_ENABLED=false` |
| Prometheus `dns_sd_configs` | every replica is scraped individually and replicas appear/disappear automatically |
| `absent(up == 1)` alert in addition to `up == 0` | dead replicas vanish from DNS service discovery, so `up == 0` alone never fires for them |
