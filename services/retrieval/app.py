
import os
import time
import json
import logging
import uuid


from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field
from fastembed import TextEmbedding
from qdrant_client import QdrantClient

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

app = FastAPI(title="RAGOps Retrieval Service")

# Configure structured logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ragops.retrieval")

# Prometheus metrics
RETRIEVAL_REQUEST_COUNT = Counter(
    "retrieval_http_requests_total",
    "Total HTTP requests received by Retrieval",
    ["method", "endpoint", "status"]
)

RETRIEVAL_REQUEST_DURATION = Histogram(
    "retrieval_http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "endpoint"]
)

RETRIEVAL_REQUESTS_IN_PROGRESS = Gauge(
    "retrieval_http_requests_in_progress",
    "Number of requests currently being processed"
)


# Request monitoring and structured logging
@app.middleware("http")
async def monitor_requests(request: Request, call_next):

    if request.url.path == "/metrics":
        return await call_next(request)

    start_time = time.perf_counter()
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())

    RETRIEVAL_REQUESTS_IN_PROGRESS.inc()

    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code

        response.headers["X-Request-ID"] = request_id

        return response

    finally:
        duration = time.perf_counter() - start_time

        # Update Prometheus metrics
        RETRIEVAL_REQUEST_COUNT.labels(
            method=request.method,
            endpoint=request.url.path,
            status=str(status_code),
        ).inc()

        RETRIEVAL_REQUEST_DURATION.labels(
            method=request.method,
            endpoint=request.url.path,
        ).observe(duration)

        RETRIEVAL_REQUESTS_IN_PROGRESS.dec()

        # Create structured JSON log
        log_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "service": "retrieval",
            "request_id": request_id,
            "method": request.method,
            "endpoint": request.url.path,
            "status_code": status_code,
            "duration_seconds": round(duration, 6),
        }

        logger.info(json.dumps(log_data))


# Prometheus metrics endpoint
@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


# Configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "insurance_documents"
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

# Connect to Qdrant
qdrant = QdrantClient(url=QDRANT_URL)

# Load embedding model when first needed
embedding_model = None


class SearchRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


def get_embedding_model():
    global embedding_model

    if embedding_model is None:
        embedding_model = TextEmbedding(model_name=MODEL_NAME)

    return embedding_model


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "retrieval"
    }


@app.post("/search")
def search(request: SearchRequest):

    try:
        # Step 1: Convert question into a vector
        model = get_embedding_model()

        query_vector = list(
            model.embed([request.question])
        )[0].tolist()

        # Step 2: Search Qdrant
        results = qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=request.top_k,
            with_payload=True
        ).points

        # Step 3: Format retrieved chunks
        retrieved_chunks = []

        for point in results:
            payload = point.payload or {}

            retrieved_chunks.append({
                "text": payload.get("text", ""),
                "document_name": payload.get("document_name", ""),
                "page_number": payload.get("page_number", 0),
                "chunk_number": payload.get("chunk_number", 0),
                "score": point.score
            })

        return {
            "question": request.question,
            "total_results": len(retrieved_chunks),
            "results": retrieved_chunks
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Retrieval failed: {str(exc)}"
        )
