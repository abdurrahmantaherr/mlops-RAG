
import os
import time
import json
import logging
import uuid

from datetime import datetime, timezone
from uuid import uuid5, NAMESPACE_URL

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field

from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct
)

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

app = FastAPI(title="RAGOps Embedding Service")

# Configure structured logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ragops.embedding")

# Prometheus metrics
EMBEDDING_REQUEST_COUNT = Counter(
    "embedding_http_requests_total",
    "Total HTTP requests received by Embedding",
    ["method", "endpoint", "status"]
)

EMBEDDING_REQUEST_DURATION = Histogram(
    "embedding_http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "endpoint"]
)

EMBEDDING_REQUESTS_IN_PROGRESS = Gauge(
    "embedding_http_requests_in_progress",
    "Number of requests currently being processed"
)


# Request monitoring and structured logging
@app.middleware("http")
async def monitor_requests(request: Request, call_next):

    if request.url.path == "/metrics":
        return await call_next(request)

    start_time = time.perf_counter()

    # Generate a unique ID for this request
    request_id = str(uuid.uuid4())

    EMBEDDING_REQUESTS_IN_PROGRESS.inc()

    status_code = 500

    try:
        response = await call_next(request)

        status_code = response.status_code

        # Make request ID available in the HTTP response
        response.headers["X-Request-ID"] = request_id

        return response

    finally:
        duration = time.perf_counter() - start_time

        # Update Prometheus metrics
        EMBEDDING_REQUEST_COUNT.labels(
            method=request.method,
            endpoint=request.url.path,
            status=str(status_code),
        ).inc()

        EMBEDDING_REQUEST_DURATION.labels(
            method=request.method,
            endpoint=request.url.path,
        ).observe(duration)

        EMBEDDING_REQUESTS_IN_PROGRESS.dec()

        # Create structured JSON log
        log_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "service": "embedding",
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


# Embedding configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "insurance_documents"
VECTOR_SIZE = 384

QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "http://localhost:6333"
)

qdrant = QdrantClient(url=QDRANT_URL)

embedding_model = None


class Chunk(BaseModel):
    text: str
    metadata: dict = Field(default_factory=dict)


class EmbeddingRequest(BaseModel):
    chunks: list[Chunk]


# Load embedding model when first needed
def get_embedding_model():
    global embedding_model

    if embedding_model is None:
        embedding_model = TextEmbedding(
            model_name=MODEL_NAME
        )

    return embedding_model


# Create Qdrant collection if it does not exist
def ensure_collection():
    if not qdrant.collection_exists(COLLECTION_NAME):
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=VECTOR_SIZE,
                distance=Distance.COSINE
            )
        )


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "embedding"
    }


@app.post("/embed-and-store")
def embed_and_store(request: EmbeddingRequest):

    if not request.chunks:
        raise HTTPException(
            status_code=400,
            detail="No chunks provided"
        )

    try:
        ensure_collection()

        texts = [
            chunk.text
            for chunk in request.chunks
        ]

        model = get_embedding_model()

        vectors = list(model.embed(texts))

        points = []

        for chunk, vector in zip(request.chunks, vectors):

            metadata = chunk.metadata

            document_name = metadata.get(
                "document_name",
                "unknown"
            )

            page_number = metadata.get(
                "page_number",
                0
            )

            chunk_number = metadata.get(
                "chunk_number",
                0
            )

            # Stable ID prevents duplicate points
            point_id = str(uuid5(
                NAMESPACE_URL,
                f"{document_name}:{page_number}:{chunk_number}"
            ))

            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector.tolist(),
                    payload={
                        "text": chunk.text,
                        **metadata
                    }
                )
            )

        qdrant.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        return {
            "message": "Embeddings stored successfully",
            "model": MODEL_NAME,
            "collection": COLLECTION_NAME,
            "total_vectors": len(points)
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Embedding or storage failed: {str(exc)}"
        )
