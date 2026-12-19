"""
RAGOps API Gateway
------------------
POST /ask : user question -> Retrieval service -> Generation service -> answer + sources

Reliability features
* one shared HTTP client with connect / read timeouts
* bounded retries (with backoff) for idempotent downstream calls
* controlled backpressure: at most MAX_CONCURRENT_QUERIES in flight per replica;
  extra requests wait up to QUEUE_TIMEOUT_SECONDS, then get HTTP 503 + Retry-After
"""

import os
import time
import json
import asyncio
import logging
import socket
import uuid

from contextlib import asynccontextmanager
from datetime import datetime, timezone

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST,
)
from pydantic import BaseModel, Field

SERVICE = "gateway"
INSTANCE = socket.gethostname()

# ---------------------------------------------------------------- config
RETRIEVAL_URL = os.getenv("RETRIEVAL_URL", "http://localhost:8003")
GENERATION_URL = os.getenv("GENERATION_URL", "http://localhost:8004")
RETRIEVAL_TIMEOUT = float(os.getenv("RETRIEVAL_TIMEOUT_SECONDS", "15"))
GENERATION_TIMEOUT = float(os.getenv("GENERATION_TIMEOUT_SECONDS", "120"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT_QUERIES", "64"))
QUEUE_TIMEOUT = float(os.getenv("QUEUE_TIMEOUT_SECONDS", "30"))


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
LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 5, 7.5, 10, 15, 20, 30, 60, 120)

REQUEST_COUNT = Counter(
    "ragops_http_requests_total", "Total HTTP requests",
    ["service", "method", "endpoint", "status"],
)
REQUEST_DURATION = Histogram(
    "ragops_http_request_duration_seconds", "HTTP request duration in seconds",
    ["service", "method", "endpoint"], buckets=LATENCY_BUCKETS,
)
IN_PROGRESS = Gauge("ragops_http_requests_in_progress", "Requests in progress", ["service"])

QUERY_DURATION = Histogram(
    "ragops_query_duration_seconds", "End-to-end RAG query processing time",
    ["outcome"], buckets=LATENCY_BUCKETS,
)
QUERIES = Counter(
    "ragops_queries_total", "RAG queries by outcome",
    ["outcome"],  # answered | abstained | error | rejected
)
STAGE_DURATION = Histogram(
    "ragops_stage_duration_seconds", "Downstream stage latency seen by the gateway",
    ["stage"], buckets=LATENCY_BUCKETS,  # retrieval | generation
)
DOWNSTREAM_ERRORS = Counter(
    "ragops_downstream_errors_total", "Downstream call failures",
    ["stage", "reason"],
)
QUEUE_WAIT = Histogram(
    "ragops_gateway_queue_wait_seconds", "Time waiting for a concurrency slot",
    buckets=(0.001, 0.01, 0.1, 0.5, 1, 2, 5, 10, 30),
)


# ---------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.client = httpx.AsyncClient(
        timeout=httpx.Timeout(GENERATION_TIMEOUT, connect=3.0),
        limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
    )
    app.state.slots = asyncio.Semaphore(MAX_CONCURRENT)
    yield
    await app.state.client.aclose()


app = FastAPI(title="RAGOps API Gateway", lifespan=lifespan)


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


DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "10"))  # chosen by the evaluation (report section 6)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=20)
    collection: str | None = Field(default=None, description="Optional Qdrant collection (experiments)")
    model: str | None = Field(default=None, description="Optional LLM override (allow-listed by the generation service)")


@app.get("/")
def home():
    return {"message": "RAGOps API Gateway is running", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "healthy", "service": SERVICE, "instance": INSTANCE}


async def call_downstream(stage, url, payload, headers, timeout, retries, retry_on_status=True):
    """POST with bounded retries on connection errors (and 502/503/504 if retry_on_status)."""
    client: httpx.AsyncClient = app.state.client
    last_exc = None
    for attempt in range(retries + 1):
        start = time.perf_counter()
        try:
            r = await client.post(url, json=payload, headers=headers, timeout=timeout)
            if retry_on_status and r.status_code in (502, 503, 504) and attempt < retries:
                DOWNSTREAM_ERRORS.labels(stage, f"http_{r.status_code}").inc()
                await asyncio.sleep(0.2 * (2 ** attempt))
                continue
            r.raise_for_status()
            STAGE_DURATION.labels(stage).observe(time.perf_counter() - start)
            return r.json()
        except httpx.TimeoutException as exc:
            DOWNSTREAM_ERRORS.labels(stage, "timeout").inc()
            raise HTTPException(504, f"{stage} service timed out") from exc
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            DOWNSTREAM_ERRORS.labels(stage, f"http_{code}").inc()
            try:
                detail = exc.response.json().get("detail", exc.response.text)
            except Exception:
                detail = exc.response.text
            # pass through client errors / rate limits, map the rest to 502
            raise HTTPException(code if code in (400, 422, 429, 503) else 502,
                                f"{stage} service error: {detail}") from exc
        except httpx.RequestError as exc:
            last_exc = exc
            DOWNSTREAM_ERRORS.labels(stage, "connection").inc()
            await asyncio.sleep(0.2 * (2 ** attempt))
    raise HTTPException(503, f"{stage} service unavailable: {last_exc}")


@app.post("/ask")
async def ask_question(request: AskRequest, http_request: Request):
    request_id = http_request.state.request_id
    headers = {"X-Request-ID": request_id}
    start = time.perf_counter()

    # ---- backpressure
    slots: asyncio.Semaphore = app.state.slots
    wait_start = time.perf_counter()
    try:
        await asyncio.wait_for(slots.acquire(), timeout=QUEUE_TIMEOUT)
    except asyncio.TimeoutError:
        QUERIES.labels("rejected").inc()
        log(logging.WARNING, "request rejected (overloaded)", request_id=request_id)
        raise HTTPException(503, "Gateway overloaded, retry later", headers={"Retry-After": "5"})
    QUEUE_WAIT.observe(time.perf_counter() - wait_start)

    outcome = "error"
    try:
        retrieval = await call_downstream(
            "retrieval", f"{RETRIEVAL_URL}/search",
            {"question": request.question, "top_k": request.top_k, "collection": request.collection},
            headers, RETRIEVAL_TIMEOUT, MAX_RETRIES,
        )
        contexts = retrieval["results"]

        # generation is not blindly retried (LLM calls are expensive and the
        # generation service already retries the LLM API itself); only
        # connection-level failures are retried.
        generation = await call_downstream(
            "generation", f"{GENERATION_URL}/generate",
            {"question": request.question, "contexts": contexts, "model": request.model},
            headers, GENERATION_TIMEOUT, MAX_RETRIES, retry_on_status=False,
        )

        outcome = "abstained" if generation.get("abstained") else "answered"
        total = time.perf_counter() - start
        log(
            logging.INFO, "query processed",
            request_id=request_id, outcome=outcome,
            processing_seconds=round(total, 4),
            retrieved_chunks=len(contexts),
            retrieved_document_ids=sorted({c.get("document_id", "") for c in contexts}),
            top_score=round(contexts[0]["score"], 4) if contexts else None,
            model=generation.get("model"),
        )
        return {
            "request_id": request_id,
            "question": request.question,
            "answer": generation["answer"],
            "abstained": generation.get("abstained", False),
            "sources": generation["sources"],
            "retrieved_chunks": retrieval["total_results"],
            "model": generation.get("model"),
            "usage": generation.get("usage"),
            "timings": {
                "total_seconds": round(total, 4),
                "llm_seconds": generation.get("llm_seconds"),
            },
        }
    except HTTPException as exc:
        log(logging.ERROR, "query failed", request_id=request_id,
            status_code=exc.status_code, error=str(exc.detail)[:300])
        raise
    finally:
        slots.release()
        QUERIES.labels(outcome).inc()
        QUERY_DURATION.labels(outcome).observe(time.perf_counter() - start)
