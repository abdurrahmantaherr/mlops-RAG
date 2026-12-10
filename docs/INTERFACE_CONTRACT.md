# Offline <-> online contract

Both pipelines share one Qdrant collection. If any item below differs, retrieval silently returns garbage,
so the ingestion workers must follow it exactly.

| Item | Value |
|---|---|
| Collection | `insurance_policies` (env `QDRANT_COLLECTION`). Experiment collections must start with `insurance` (e.g. `insurance_c256_o10`) |
| Vector | size **384**, distance **Cosine**, single unnamed vector |
| Embedding model | `BAAI/bge-small-en-v1.5` (open source), L2-normalised |
| Passage embedding | text **without** any prefix. Query side adds `Represent this sentence for searching relevant passages: ` automatically (`is_query=true`) |
| How to embed | call `POST http://lb:8001/embed` with `{"texts": [...], "is_query": false}` (max 128 texts per call). Using the service guarantees the same model and preprocessing as queries. Do not embed passages with a different library or precision (e.g. sentence-transformers vs. the ONNX build used here): vectors differ slightly and recall drops |
| Point id | deterministic UUID, e.g. `uuid5(NAMESPACE, f"{doc_id}:{chunk_index}")`. Upserting twice overwrites instead of duplicating (this is also the duplicate-prevention mechanism). Also keep a content hash of the whole file to skip unchanged documents |
| Payload | `doc_id` (str, stable per document), `filename` (str), `page` (int, 1-based), `section` (str or null), `chunk_index` (int), `text` (str, the chunk) |

Extra payload keys are fine and are ignored by the online pipeline. Index new documents with plain `upsert`
while the stack is running: Qdrant serves queries during writes, so the online pipeline stays available.

## Metrics the dashboard expects from ingestion workers
Expose `/metrics` (Prometheus) on port 8000 and name the Compose service `ingestion`
(Prometheus discovers replicas via DNS):

- `ingestion_documents_processed_total{outcome="ok|failed|duplicate"}`
- `ingestion_chunks_indexed_total`
- `ingestion_duration_seconds` (histogram per document)

Logs: one JSON object per line to stdout with at least `ts`, `level`, `service`, `event`, `doc_id`, `error`.
`common/obs.py` provides a ready-made formatter and metrics endpoint (`setup_service(app, "ingestion")`).

## Online pipeline output (for the report and the evaluation)
`POST /query` returns `answer`, `abstained`, `abstain_reason`, `sources[]` (cited chunks with filename/page/section),
`retrieved[]` (everything retrieved with scores), `timings`, `usage`, `cost_usd`.
`scripts/seed_sample.py` shows a complete, working writer that satisfies this contract.
