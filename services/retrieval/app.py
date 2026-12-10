"""Retrieval service: query -> embedding (via embedding service) -> Qdrant top-k.

Stateless; scale with replicas. Reads the shared Qdrant collection written by the offline pipeline.
Payload fields expected per point (see docs/INTERFACE_CONTRACT.md):
  doc_id, filename, page, section, chunk_index, text
"""
import asyncio
import hashlib
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Gauge, Histogram
from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient

from common.cache import JsonCache
from common.clients import DownstreamError, ServiceClient
from common.config import env_bool, env_float, env_int, env_str, get_secret
from common.obs import LATENCY_BUCKETS, log_event, setup_service

QDRANT_URL = env_str("QDRANT_URL", "http://qdrant:6333")
QDRANT_API_KEY = get_secret("QDRANT_API_KEY") or None
DEFAULT_COLLECTION = env_str("QDRANT_COLLECTION", "insurance_policies")
COLLECTION_PREFIX = env_str("COLLECTION_PREFIX", "insurance")  # allowlist for per-request overrides
EMBEDDING_URL = env_str("EMBEDDING_URL", "http://lb:8001")
EMBEDDING_MODEL = env_str("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
QDRANT_TIMEOUT = env_float("QDRANT_TIMEOUT", 5.0)
QDRANT_ATTEMPTS = env_int("QDRANT_ATTEMPTS", 2)

SEARCH_LATENCY = Histogram("qdrant_search_duration_seconds", "Qdrant query latency", buckets=LATENCY_BUCKETS)
EMBED_CALL_LATENCY = Histogram("retrieval_embedding_duration_seconds", "Embedding stage as seen by retrieval", buckets=LATENCY_BUCKETS)
RETRIEVED = Histogram("retrieval_chunks_returned", "Chunks returned per query", buckets=(0, 1, 2, 3, 5, 8, 10, 15, 20))
TOP_SCORE = Histogram("retrieval_top_score", "Best cosine score per query", buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
RETRIEVAL_ERRORS = Counter("retrieval_errors_total", "Retrieval failures", ["reason"])
POINTS = Gauge("qdrant_collection_points", "Points in collection", ["collection"])
INDEXED = Gauge("qdrant_collection_indexed_vectors", "Indexed vectors in collection", ["collection"])

state: dict = {}


async def _poll_collection_stats():
    while True:
        try:
            info = await state["qdrant"].get_collection(DEFAULT_COLLECTION)
            POINTS.labels(DEFAULT_COLLECTION).set(info.points_count or 0)
            INDEXED.labels(DEFAULT_COLLECTION).set(info.indexed_vectors_count or 0)
        except Exception:
            pass  # collection may not exist yet
        await asyncio.sleep(15)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["qdrant"] = AsyncQdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=int(QDRANT_TIMEOUT), prefer_grpc=False)
    state["embedding"] = ServiceClient("embedding", EMBEDDING_URL, timeout=env_float("EMBEDDING_TIMEOUT", 8.0),
                                       max_attempts=env_int("EMBEDDING_ATTEMPTS", 3), logger=logger)
    state["cache"] = JsonCache("query_embedding", env_str("REDIS_URL"), env_int("EMBED_CACHE_TTL", 86400),
                               env_bool("CACHE_ENABLED", True), logger)
    task = asyncio.create_task(_poll_collection_stats())
    yield
    task.cancel()
    await state["embedding"].aclose()
    await state["cache"].aclose()
    await state["qdrant"].close()


app = FastAPI(title="Retrieval service", lifespan=lifespan)
logger = setup_service(app, "retrieval")


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    collection: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
async def ready():
    try:
        await state["qdrant"].get_collections()
    except Exception as exc:
        return JSONResponse(status_code=503, content={"status": "qdrant_unreachable", "error": type(exc).__name__})
    return {"status": "ready"}


def _error(status: int, code: str, message: str) -> JSONResponse:
    RETRIEVAL_ERRORS.labels(code).inc()
    return JSONResponse(status_code=status, content={"error": code, "message": message})


@app.post("/retrieve")
async def retrieve(req: RetrieveRequest):
    collection = req.collection or DEFAULT_COLLECTION
    if not collection.startswith(COLLECTION_PREFIX):
        return _error(400, "invalid_collection", f"collection must start with '{COLLECTION_PREFIX}'")

    # 1) query embedding (Redis-cached; embedding service is the fallback)
    t0 = time.perf_counter()
    cache_key = "qemb:%s:%s" % (EMBEDDING_MODEL, hashlib.sha256(req.query.strip().lower().encode()).hexdigest())
    vector = await state["cache"].get(cache_key)
    embedding_cached = vector is not None
    if vector is None:
        try:
            result = await state["embedding"].post_json("/embed", {"texts": [req.query], "is_query": True})
        except DownstreamError as exc:
            log_event(logger, "embedding_unavailable", logging.ERROR, detail=exc.detail, status=exc.status)
            return _error(503, "embedding_unavailable", "Embedding service unavailable")
        vector = result["embeddings"][0]
        await state["cache"].set(cache_key, vector)
    embedding_ms = (time.perf_counter() - t0) * 1000
    EMBED_CALL_LATENCY.observe(embedding_ms / 1000)

    # 2) vector search, bounded retries on connection problems
    t1 = time.perf_counter()
    points = None
    for attempt in range(1, QDRANT_ATTEMPTS + 1):
        try:
            resp = await state["qdrant"].query_points(
                collection_name=collection, query=vector, limit=req.top_k, with_payload=True
            )
            points = resp.points
            break
        except Exception as exc:
            text = str(exc)
            if "not found" in text.lower() or "doesn't exist" in text.lower() or getattr(exc, "status_code", None) == 404:
                return _error(404, "collection_not_found", f"collection '{collection}' not found")
            log_event(logger, "qdrant_error", logging.WARNING, attempt=attempt, error=type(exc).__name__, detail=text[:200])
            if attempt == QDRANT_ATTEMPTS:
                return _error(503, "vector_db_unavailable", "Vector database unavailable")
            await asyncio.sleep(0.2 * attempt)
    search_ms = (time.perf_counter() - t1) * 1000
    SEARCH_LATENCY.observe(search_ms / 1000)

    chunks = []
    for p in points:
        payload = p.payload or {}
        chunks.append({
            "chunk_id": str(p.id),
            "score": round(float(p.score), 4),
            "doc_id": payload.get("doc_id"),
            "filename": payload.get("filename"),
            "page": payload.get("page"),
            "section": payload.get("section"),
            "text": payload.get("text", ""),
        })
    RETRIEVED.observe(len(chunks))
    if chunks:
        TOP_SCORE.observe(max(c["score"] for c in chunks))
    log_event(logger, "retrieval_done", collection=collection, top_k=req.top_k, returned=len(chunks),
              top_score=chunks[0]["score"] if chunks else None,
              retrieved_chunk_ids=[c["chunk_id"] for c in chunks],
              retrieved_doc_ids=sorted({str(c["doc_id"]) for c in chunks}),
              embedding_ms=round(embedding_ms, 1), search_ms=round(search_ms, 1), embedding_cached=embedding_cached)
    return {
        "chunks": chunks,
        "collection": collection,
        "embedding_ms": round(embedding_ms, 2),
        "search_ms": round(search_ms, 2),
        "embedding_cached": embedding_cached,
    }
