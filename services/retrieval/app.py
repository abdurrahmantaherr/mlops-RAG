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
import re
import time
import json
import logging
import socket
import uuid

from datetime import datetime, timezone

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models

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

# Policy routing: a question that names a policy ("home insurance", "abroad", ...) is searched only in
# that policy's document. Without it, similar clauses of other policies crowd out the right ones and
# the LLM may attribute them to the wrong policy. Question pattern -> document names (JSON, optional).
ROUTE_DOCUMENTS = os.getenv("ROUTE_DOCUMENTS", "true").lower() == "true"
MOTOR = "Motor-Insurance-Policy-Wording.pdf"
HOME = "Home-Insurance-Policy-Wording.pdf"
DOMESTIC = "Domestic-Air-Travel-Policy-Wording.pdf"
INTERNATIONAL = "Policy-Wording-ScheduleEx.-Countries.pdf"
DOCUMENT_ROUTES = json.loads(os.getenv("DOCUMENT_ROUTES", "null")) or {
    r"\b(motor|cars?|vehicles?)\b": [MOTOR],
    # "home" only as a product name, not "return home" / "home country"
    r"(?<!return )(?<!back )\bhome\b(?! country)(?=[^.?!]{0,60}\b(insurance|polic(y|ies)|cover(age)?)\b)": [HOME],
    r"\bdomestic\b(?! servant)": [DOMESTIC],
    r"\b(international|abroad|overseas)\b": [INTERNATIONAL],
    r"\b(which|all|each)( of the)?( \w+)? policies\b": [MOTOR, HOME, DOMESTIC, INTERNATIONAL],
}
# "travel insurance" without domestic / international means both travel policies
TRAVEL = re.compile(r"\btravel", re.I)

qdrant = QdrantClient(url=QDRANT_URL, timeout=10)
http_client = httpx.Client(timeout=EMBEDDING_TIMEOUT)


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    collection: str | None = None
    route_documents: bool | None = Field(default=None, description="Override policy routing (experiments)")


def route_question(question: str) -> list[str]:
    """Documents of the policies the question names; empty list = search everything."""
    docs = []
    for pattern, names in DOCUMENT_ROUTES.items():
        if re.search(pattern, question, re.I):
            docs += [n for n in names if n not in docs]
    if TRAVEL.search(question) and not {DOMESTIC, INTERNATIONAL} & set(docs):
        docs += [DOMESTIC, INTERNATIONAL]
    return docs


def search_documents(collection: str, vector: list[float], top_k: int, docs: list[str]):
    """Top-k search; with several documents each one gets an equal share of the k slots."""
    if not docs:
        return qdrant.query_points(collection_name=collection, query=vector, limit=top_k, with_payload=True).points
    responses = qdrant.query_batch_points(collection_name=collection, requests=[
        models.QueryRequest(query=vector, limit=top_k, with_payload=True, filter=models.Filter(must=[
            models.FieldCondition(key="document_name", match=models.MatchValue(value=d))]))
        for d in docs])
    per_doc = [r.points for r in responses]
    share = max(1, top_k // len(docs))
    chosen = [p for points in per_doc for p in points[:share]]
    rest = sorted((p for points in per_doc for p in points[share:]), key=lambda p: p.score, reverse=True)
    chosen += rest[:max(0, top_k - len(chosen))]
    return sorted(chosen, key=lambda p: p.score, reverse=True)[:top_k]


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

    routing = ROUTE_DOCUMENTS if request.route_documents is None else request.route_documents
    docs = route_question(request.question) if routing else []

    query_vector = get_query_vector(request.question, request_id)

    try:
        start = time.perf_counter()
        results = search_documents(collection, query_vector, request.top_k, docs)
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
        routed_documents=docs,
        top_score=round(chunks[0]["score"], 4) if chunks else None,
        retrieved=[f"{c['document_name']}#p{c['page_number']}c{c['chunk_number']}" for c in chunks],
    )

    return {
        "question": request.question,
        "total_results": len(chunks),
        "routed_documents": docs,
        "results": chunks,
    }
