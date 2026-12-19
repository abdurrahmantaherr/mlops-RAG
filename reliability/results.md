# Reliability test results

Produced by `scripts/reliability_tests.py` (simulated LLM except scenario 4, which uses the real Groq client pointed at an unreachable address).

| # | Scenario | Expected behaviour | Result | Evidence | Run at |
|---|---|---|---|---|---|
| 1 | Embedding replica fails | Requests routed to available replicas | PASS | stopped rag-ops2-embedding-1; 30 queries -> status counts {200: 30} | 2026-12-19 13:09 |
| 2 | Gateway replica fails | Load balancer routes around the failed replica | PASS | before: 20 queries spread over {'172.19.0.12:8000': 10, '172.19.0.6:8000': 10}; stopped rag-ops2-gateway-1; 30 queries -> {200: 30}; upstreams tried (X-Upstream-Addr) {'172.19.0.12:8000': 30} | 2026-12-19 13:10 |
| 3 | Qdrant node fails | Retrieval continues where replication permits | PASS | stopped qdrant-2; 20/20 searches returned 5 results (shard_number=3, replication_factor=2); shard states seen by the serving node: [(0, 'Active'), (0, 'Active'), (1, 'Active'), (2, 'Active')] | 2026-12-19 13:01 |
| 4 | LLM API unavailable | Bounded retries and graceful error response | PASS | HTTP 503 after 1.8s, detail=generation service error: LLM API unavailable, please retry later; LLM attempts logged=3 (1 + 2 retries with 0.5 s / 1 s back-off), 'llm unavailable after retries' logged=True | 2026-12-19 13:01 |
| 5 | Invalid document uploaded | Log failure without crashing ingestion | PASS | [('notes.txt', 400, 'Only PDF files are supported'), ('fake.pdf', 400, 'File is not a valid PDF (missing %PDF header)'), ('truncated.pdf', 422, 'Could not parse PDF: Stream has ended unexpectedly')]; ingestion health=200; vectors 154 -> 154 | 2026-12-19 13:01 |
| 6 | Duplicate document uploaded | Prevent duplicate indexing | PASS | HTTP 200 status=duplicate document_id=3b9719692ad6295ce6b69f67fcb2b630; vectors 154 -> 154 | 2026-12-19 13:01 |
| 7 | High concurrent load | Load balancing or controlled backpressure | PASS | gateway limited to 2 in-flight queries, 1 s queue timeout; 20 simultaneous -> {200: 2, 503: 18} (rejected requests get 503 + Retry-After instead of timeouts) | 2026-12-19 13:02 |
| 8 | Relevant context unavailable | Abstain rather than generate unsupported answers | PASS | [('What is the price of Bitcoin today?', 200, True, {'prompt_tokens': 0, 'completion_tokens': 0}), ('How do I bake a chocolate cake?', 200, True, {'prompt_tokens': 0, 'completion_tokens': 0})] (0 tokens = the LLM was not called) | 2026-12-19 13:02 |
| 9 | Online availability during ingestion | Queries keep succeeding while a document is (re)indexed | PASS | re-indexed Home-Insurance-Policy-Wording.pdf (34 chunks, 31s, OCR) while 4 users queried: 121 OK, 0 failed | 2026-12-19 13:02 |
| 10 | Invalid request | Validation error (422), no crash | PASS | empty question -> 422; top_k=500 -> 422; malformed JSON -> 422 | 2026-12-19 13:02 |
| 11 | Service unavailable (all generation replicas down) | Graceful 5xx without hanging; NoHealthyReplicas alert fires | PASS | HTTP 502 in 4.1s (generation service error: 502 Bad Gateway 502 Bad Gateway ng); firing alerts for job=generation after ~40s: ['NoHealthyReplicas', 'ServiceDown'] | 2026-12-19 13:11 |
