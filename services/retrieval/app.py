"""
RAGOps Retrieval Service
------------------------
POST /search : question -> query embedding (Embedding service) -> Qdrant top-k search.

The query is embedded by the *Embedding service* (through the load balancer), so the
same model and preprocessing are used for indexing and querying, and embedding
replicas can fail without breaking retrieval (the load balancer / retries route
around them).
"""

import os
import time
import json
import logging
import socket
import uuid

from datetime import datetime, timezone

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

SERVICE = "retrieval"
INSTANCE = socket.gethostname()

app = FastAPI(title="RAGOps Retrieval Service")


# ---------------------------------------------------------------- logging
class JsonFormatter(logging.Formatter):
    def format(self, record):
        base = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname.lower(),
            "service": SERVICE,
            "instance": INSTANCE,
            "message": record.getMessage(),
        }
        base.update(getattr(record, "extra_fields", {}))
        return json.dumps(base)


handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
logger = logging.getLogger("ragops")
logger.handlers = [handler]
logger.setLevel(logging.INFO)
logger.propagate = False


def log(level, message, **fields):
    logger.log(level, message, extra={"extra_fields": fields})


# ---------------------------------------------------------------- metrics
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)

REQUEST_COUNT = Counter(
    "ragops_http_requests_total", "Total HTTP requests",
    ["service", "method", "endpoint", "status"],
)
REQUEST_DURATION = Histogram(
    "ragops_http_request_duration_seconds", "HTTP request duration in seconds",
    ["service", "method", "endpoint"], buckets=LATENCY_BUCKETS,
)
IN_PROGRESS = Gauge("ragops_http_requests_in_progress", "Requests in progress", ["service"])

QUERY_EMBED_DURATION = Histogram(
    "ragops_retrieval_query_embedding_duration_seconds",
    "Time to obtain the query embedding from the Embedding service",
    buckets=LATENCY_BUCKETS,
)
QDRANT_SEARCH_DURATION = Histogram(
    "ragops_qdrant_search_duration_seconds",
    "Time spent searching Qdrant",
    buckets=LATENCY_BUCKETS,
)
RETRIEVED_CHUNKS = Histogram(
    "ragops_retrieved_chunks",
    "Number of chunks returned per search",
    buckets=(0, 1, 2, 3, 5, 10, 20),
)
TOP_SCORE = Histogram(
    "ragops_retrieval_top_score",
    "Cosine similarity of the best chunk per search",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
RETRIEVAL_ERRORS = Counter(
    "ragops_retrieval_errors_total", "Retrieval failures", ["stage"],
)


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    if request.url.path == "/metrics":
        return await call_next(request)

    start = time.perf_counter()
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    IN_PROGRESS.labels(SERVICE).inc()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Served-By"] = INSTANCE
        return response
    finally:
        duration = time.perf_counter() - start
        route = request.scope.get("route")
        endpoint = route.path if route is not None else "unmatched"
        REQUEST_COUNT.labels(SERVICE, request.method, endpoint, str(status_code)).inc()
        REQUEST_DURATION.labels(SERVICE, request.method, endpoint).observe(duration)
        IN_PROGRESS.labels(SERVICE).dec()
        if endpoint != "/health":
            log(
                logging.INFO if status_code < 500 else logging.ERROR,
                "request completed",
                request_id=request_id, method=request.method, endpoint=endpoint,
                status_code=status_code, duration_seconds=round(duration, 6),
            )


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ---------------------------------------------------------------- config
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "insurance_documents")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
EMBEDDING_URL = os.getenv("EMBEDDING_URL", "http://localhost:8002")
EMBEDDING_TIMEOUT = float(os.getenv("EMBEDDING_TIMEOUT_SECONDS", "10"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))  # retries AFTER the first attempt

qdrant = QdrantClient(url=QDRANT_URL, timeout=10)
http_client = httpx.Client(timeout=EMBEDDING_TIMEOUT)


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    collection: str | None = None


def get_query_vector(question: str, request_id: str) -> list[float]:
    """Call the Embedding service with bounded retries + exponential backoff."""
    last_error = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            start = time.perf_counter()
            r = http_client.post(
                f"{EMBEDDING_URL}/embed",
                json={"texts": [question]},
                headers={"X-Request-ID": request_id},
            )
            r.raise_for_status()
            QUERY_EMBED_DURATION.observe(time.perf_counter() - start)
            return r.json()["vectors"][0]
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            last_error = exc
            log(logging.WARNING, "embedding call failed, retrying",
                request_id=request_id, attempt=attempt + 1, error=str(exc))
            time.sleep(0.2 * (2 ** attempt))
    RETRIEVAL_ERRORS.labels("embedding").inc()
    raise HTTPException(status_code=503, detail=f"Embedding service unavailable: {last_error}")


@app.get("/health")
def health():
    return {"status": "healthy", "service": SERVICE, "instance": INSTANCE}


@app.post("/search")
def search(request: SearchRequest, http_request: Request):
    request_id = http_request.state.request_id
    collection = request.collection or COLLECTION_NAME

    query_vector = get_query_vector(request.question, request_id)

    try:
        start = time.perf_counter()
        results = qdrant.query_points(
            collection_name=collection,
            query=query_vector,
            limit=request.top_k,
            with_payload=True,
        ).points
        QDRANT_SEARCH_DURATION.observe(time.perf_counter() - start)
    except Exception as exc:
        RETRIEVAL_ERRORS.labels("qdrant").inc()
        log(logging.ERROR, "qdrant search failed", request_id=request_id, error=str(exc))
        raise HTTPException(status_code=503, detail=f"Vector database unavailable: {exc}")

    chunks = []
    for point in results:
        p = point.payload or {}
        chunks.append({
            "text": p.get("text", ""),
            "document_id": p.get("document_id", ""),
            "document_name": p.get("document_name", ""),
            "page_number": p.get("page_number", 0),
            "chunk_number": p.get("chunk_number", 0),
            "section": p.get("section", ""),
            "score": point.score,
        })

    RETRIEVED_CHUNKS.observe(len(chunks))
    if chunks:
        TOP_SCORE.observe(chunks[0]["score"])

    log(
        logging.INFO, "search completed",
        request_id=request_id,
        top_k=request.top_k,
        results=len(chunks),
        top_score=round(chunks[0]["score"], 4) if chunks else None,
        retrieved=[f"{c['document_name']}#p{c['page_number']}c{c['chunk_number']}" for c in chunks],
    )

    return {
        "question": request.question,
        "total_results": len(chunks),
        "results": chunks,
    }
