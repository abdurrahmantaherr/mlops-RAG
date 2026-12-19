"""
RAGOps Embedding Service
------------------------
* POST /embed            -> embed query texts (used by the online pipeline / retrieval)
* POST /embed-and-store  -> embed document chunks and index them in Qdrant (offline pipeline)
* GET  /documents/{id}   -> does a document (by content hash) already exist? (duplicate check)
* DELETE /documents/by-name/{name} -> remove an old version of a document

The model is the open-source sentence-transformers/all-MiniLM-L6-v2 (384-dim),
run through FastEmbed (ONNX, CPU). The same model is used for indexing and querying.
"""

import os
import time
import json
import logging
import socket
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
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    PayloadSchemaType,
    FilterSelector,
)

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

SERVICE = "embedding"
INSTANCE = socket.gethostname()

app = FastAPI(title="RAGOps Embedding Service")


# ---------------------------------------------------------------- logging
class JsonFormatter(logging.Formatter):
    """Every log line is one JSON object -> easy to query in Loki."""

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
    "ragops_http_requests_total",
    "Total HTTP requests",
    ["service", "method", "endpoint", "status"],
)
REQUEST_DURATION = Histogram(
    "ragops_http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["service", "method", "endpoint"],
    buckets=LATENCY_BUCKETS,
)
IN_PROGRESS = Gauge(
    "ragops_http_requests_in_progress",
    "Requests currently being processed",
    ["service"],
)
EMBED_DURATION = Histogram(
    "ragops_embedding_duration_seconds",
    "Time spent computing embeddings",
    ["kind"],  # query | document
    buckets=LATENCY_BUCKETS,
)
EMBEDDED_TEXTS = Counter(
    "ragops_embedded_texts_total",
    "Number of texts embedded",
    ["kind"],
)
QDRANT_UPSERT_DURATION = Histogram(
    "ragops_qdrant_upsert_duration_seconds",
    "Time spent writing vectors to Qdrant",
    buckets=LATENCY_BUCKETS,
)
VECTORS_STORED = Counter(
    "ragops_vectors_stored_total",
    "Vectors written to Qdrant",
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
                request_id=request_id,
                method=request.method,
                endpoint=endpoint,
                status_code=status_code,
                duration_seconds=round(duration, 6),
            )


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ---------------------------------------------------------------- config
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "insurance_documents")
VECTOR_SIZE = int(os.getenv("VECTOR_SIZE", "384"))
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_SHARDS = int(os.getenv("QDRANT_SHARDS", "3"))
QDRANT_REPLICATION = int(os.getenv("QDRANT_REPLICATION", "2"))
CACHE_DIR = os.getenv("FASTEMBED_CACHE_PATH", "/models")

qdrant = QdrantClient(url=QDRANT_URL, timeout=30)

# Load the model at start-up (it is baked into the image, so no download).
embedding_model = TextEmbedding(model_name=MODEL_NAME, cache_dir=CACHE_DIR)
log(logging.INFO, "embedding model loaded", model=MODEL_NAME)


# ---------------------------------------------------------------- schemas
class Chunk(BaseModel):
    text: str = Field(min_length=1)
    metadata: dict = Field(default_factory=dict)


class EmbeddingRequest(BaseModel):
    chunks: list[Chunk]
    collection: str | None = None


class EmbedTextsRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=256)


# ---------------------------------------------------------------- helpers
def collection_name(name: str | None) -> str:
    return name or COLLECTION_NAME


def ensure_collection(name: str):
    """Create the collection (sharded + replicated) the first time it is needed."""
    if qdrant.collection_exists(name):
        return
    try:
        qdrant.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
            shard_number=QDRANT_SHARDS,
            replication_factor=QDRANT_REPLICATION,
            write_consistency_factor=1,
        )
        # Payload indexes make duplicate checks / filters fast
        for field in ("document_id", "document_name"):
            qdrant.create_payload_index(name, field, PayloadSchemaType.KEYWORD)
        log(
            logging.INFO,
            "collection created",
            collection=name,
            shards=QDRANT_SHARDS,
            replication_factor=QDRANT_REPLICATION,
        )
    except Exception as exc:
        # Another replica may have created it at the same moment
        if not qdrant.collection_exists(name):
            raise exc


def embed(texts: list[str], kind: str) -> list[list[float]]:
    start = time.perf_counter()
    vectors = [v.tolist() for v in embedding_model.embed(texts)]
    EMBED_DURATION.labels(kind).observe(time.perf_counter() - start)
    EMBEDDED_TEXTS.labels(kind).inc(len(texts))
    return vectors


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    return {"status": "healthy", "service": SERVICE, "instance": INSTANCE, "model": MODEL_NAME}


@app.post("/embed")
def embed_texts(request: EmbedTextsRequest):
    """Query-side embedding (online pipeline)."""
    vectors = embed(request.texts, "query")
    return {"model": MODEL_NAME, "dimension": VECTOR_SIZE, "vectors": vectors}


@app.get("/documents/{document_id}")
def document_exists(document_id: str, collection: str | None = None):
    name = collection_name(collection)
    if not qdrant.collection_exists(name):
        return {"document_id": document_id, "exists": False, "chunks": 0}
    count = qdrant.count(
        collection_name=name,
        count_filter=Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]),
        exact=True,
    ).count
    return {"document_id": document_id, "exists": count > 0, "chunks": count}


@app.delete("/documents/by-name/{document_name}")
def delete_document_versions(document_name: str, keep_document_id: str | None = None, collection: str | None = None):
    """Delete older versions of a document (same file name, different content hash)."""
    name = collection_name(collection)
    if not qdrant.collection_exists(name):
        return {"deleted": False}
    must = [FieldCondition(key="document_name", match=MatchValue(value=document_name))]
    must_not = []
    if keep_document_id:
        must_not.append(FieldCondition(key="document_id", match=MatchValue(value=keep_document_id)))
    qdrant.delete(
        collection_name=name,
        points_selector=FilterSelector(filter=Filter(must=must, must_not=must_not)),
        wait=True,
    )
    return {"deleted": True, "document_name": document_name}


@app.post("/embed-and-store")
def embed_and_store(request: EmbeddingRequest, http_request: Request):
    if not request.chunks:
        raise HTTPException(status_code=400, detail="No chunks provided")

    name = collection_name(request.collection)
    try:
        ensure_collection(name)
        vectors = embed([c.text for c in request.chunks], "document")

        points = []
        for chunk, vector in zip(request.chunks, vectors):
            md = chunk.metadata
            # Stable ID = content hash + chunk index -> re-sending the same chunk
            # overwrites instead of duplicating.
            key = f"{md.get('document_id', md.get('document_name', 'unknown'))}:{md.get('chunk_index', md.get('chunk_number', 0))}"
            points.append(
                PointStruct(
                    id=str(uuid5(NAMESPACE_URL, key)),
                    vector=vector,
                    payload={"text": chunk.text, **md},
                )
            )

        start = time.perf_counter()
        qdrant.upsert(collection_name=name, points=points, wait=True)
        QDRANT_UPSERT_DURATION.observe(time.perf_counter() - start)
        VECTORS_STORED.inc(len(points))

        return {
            "message": "Embeddings stored successfully",
            "model": MODEL_NAME,
            "collection": name,
            "total_vectors": len(points),
        }
    except Exception as exc:
        log(
            logging.ERROR,
            "embed-and-store failed",
            request_id=http_request.state.request_id,
            error=str(exc),
        )
        raise HTTPException(status_code=500, detail=f"Embedding or storage failed: {exc}")
