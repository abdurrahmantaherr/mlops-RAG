"""Embedding service. Stateless, CPU-bound: scale by adding replicas behind the load balancer.

Both pipelines must embed with the same model:
  * online: this service embeds queries (is_query=true adds the BGE query instruction).
  * offline: the ingestion workers should call POST /embed with is_query=false for chunks.
"""
import hashlib
import logging
import math
import re
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram
from pydantic import BaseModel, Field

from common.config import env_int, env_str
from common.obs import LATENCY_BUCKETS, log_event, setup_service

BACKEND = env_str("EMBEDDING_BACKEND", "fastembed")  # fastembed | hash (tests / infra-only runs)
MODEL_NAME = env_str("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
QUERY_PREFIX = env_str("QUERY_PREFIX", "Represent this sentence for searching relevant passages: ")
HASH_DIM = 384
MAX_BATCH = env_int("EMBED_MAX_BATCH", 128)
MAX_CHARS = env_int("EMBED_MAX_CHARS", 8000)

EMBED_LATENCY = Histogram("embed_batch_duration_seconds", "Model time per /embed call", buckets=LATENCY_BUCKETS)
EMBED_TEXTS = Counter("embed_texts_total", "Texts embedded", ["kind"])

state: dict = {"model": None, "dim": None}


_STOP = set("a an the of to is are was were be been in on at for and or if do does did what which who how when under with by as it its this that from can may not no any".split())


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder. NOT for quality evaluation; lets the
    whole stack run without downloading a model (CI, smoke tests, infra load tests)."""

    dim = HASH_DIM

    def embed(self, texts):
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for tok in (t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
                vec[(h >> 8) % self.dim] += 0.5
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class FastEmbedder:
    def __init__(self, name: str):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=name)
        self.dim = len(next(iter(self.model.embed(["warmup"]))))

    def embed(self, texts):
        return [v.tolist() for v in self.model.embed(texts)]


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.perf_counter()
    if BACKEND == "hash":
        log_event(logger, "using_hash_embedder_not_for_evaluation", logging.WARNING)
        state["model"] = HashEmbedder()
    else:
        state["model"] = FastEmbedder(MODEL_NAME)
    state["dim"] = state["model"].dim
    log_event(logger, "model_loaded", backend=BACKEND, model=MODEL_NAME, dim=state["dim"],
              load_seconds=round(time.perf_counter() - t0, 2))
    yield


app = FastAPI(title="Embedding service", lifespan=lifespan)
logger = setup_service(app, "embedding")


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1)
    is_query: bool = False


@app.get("/health")
def health():
    if state["model"] is None:
        raise HTTPException(503, "model not loaded")
    return {"status": "ok", "model": MODEL_NAME, "backend": BACKEND, "dim": state["dim"]}


@app.post("/embed")
def embed(req: EmbedRequest):
    """Sync endpoint on purpose: FastAPI runs it in a worker thread so the event loop
    (health checks, metrics) stays responsive while the model computes."""
    if state["model"] is None:
        raise HTTPException(503, "model not loaded")
    if len(req.texts) > MAX_BATCH:
        raise HTTPException(413, f"batch too large (max {MAX_BATCH})")
    texts = [t[:MAX_CHARS] for t in req.texts]
    if req.is_query:
        texts = [QUERY_PREFIX + t for t in texts]
    start = time.perf_counter()
    vectors = state["model"].embed(texts)
    elapsed = time.perf_counter() - start
    EMBED_LATENCY.observe(elapsed)
    EMBED_TEXTS.labels("query" if req.is_query else "passage").inc(len(texts))
    return {
        "embeddings": vectors,
        "model": MODEL_NAME,
        "dim": state["dim"],
        "embed_ms": round(elapsed * 1000, 2),
    }
