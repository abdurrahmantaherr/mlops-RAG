"""API gateway for the online pipeline: POST /query.

query -> retrieval service (embedding + Qdrant) -> abstain gate -> generation service (LLM)
-> answer with source citations. Stateless; scale with replicas behind the load balancer.
"""
import hashlib
import hmac
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Gauge, Histogram
from pydantic import BaseModel, Field

from common.cache import JsonCache
from common.clients import DownstreamError, ServiceClient
from common.config import env_bool, env_float, env_int, env_str, get_secret
from common.obs import LATENCY_BUCKETS, log_event, request_id_ctx, setup_service

RETRIEVAL_URL = env_str("RETRIEVAL_URL", "http://lb:8002")
GENERATION_URL = env_str("GENERATION_URL", "http://lb:8003")
DEFAULT_TOP_K = env_int("DEFAULT_TOP_K", 5)
MIN_SCORE = env_float("MIN_RETRIEVAL_SCORE", 0.45)   # abstain gate; tune with evaluation/tune_threshold.py
MAX_INFLIGHT = env_int("MAX_INFLIGHT_QUERIES", 64)   # per-replica backpressure limit
API_KEY = get_secret("GATEWAY_API_KEY")              # optional client auth
CACHE_TTL = env_int("ANSWER_CACHE_TTL", 600)  # short: newly indexed documents must become visible quickly

QUERIES = Counter("rag_queries_total", "Queries by outcome", ["outcome"])
ABSTENTIONS = Counter("rag_abstentions_total", "Abstained answers by reason", ["reason"])
QUERY_LATENCY = Histogram("rag_query_duration_seconds", "End-to-end query latency", buckets=LATENCY_BUCKETS)
STAGE_LATENCY = Histogram("rag_stage_duration_seconds", "Latency per pipeline stage", ["stage"], buckets=LATENCY_BUCKETS)
INFLIGHT = Gauge("rag_inflight_queries", "Queries currently being processed")

state: dict = {"inflight": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["retrieval"] = ServiceClient("retrieval", RETRIEVAL_URL, timeout=env_float("RETRIEVAL_TIMEOUT", 10.0),
                                       max_attempts=env_int("RETRIEVAL_ATTEMPTS", 2), logger=logger)
    # Generation is billed and the generation service already retries the LLM: the gateway only retries
    # connection-level failures (a dead replica), never timeouts or HTTP error statuses.
    state["generation"] = ServiceClient("generation", GENERATION_URL, timeout=env_float("GENERATION_TIMEOUT", 45.0),
                                        max_attempts=env_int("GENERATION_ATTEMPTS", 2), retry_on_timeout=False,
                                        retry_statuses=set(), logger=logger)
    state["cache"] = JsonCache("answer", env_str("REDIS_URL"), CACHE_TTL, env_bool("CACHE_ENABLED", True), logger)
    yield
    await state["retrieval"].aclose()
    await state["generation"].aclose()
    await state["cache"].aclose()


app = FastAPI(title="Insurance Policy RAG - API gateway", version="1.0", lifespan=lifespan)
logger = setup_service(app, "gateway")


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000, examples=["Does motor insurance cover damage caused by flooding?"])
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    collection: Optional[str] = Field(default=None, description="Qdrant collection (experiments only)")
    model: Optional[str] = Field(default=None, description="LLM override (must be allow-listed)")
    include_contexts: bool = Field(default=False, description="Return retrieved chunk text (used by evaluation)")
    use_cache: bool = True


def _fail(status: int, code: str, message: str, **extra) -> JSONResponse:
    QUERIES.labels("error").inc()
    return JSONResponse(status_code=status, content={"error": code, "message": message,
                                                     "request_id": request_id_ctx.get(), **extra})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
async def ready():
    """Reports dependency health (used by the demo and smoke tests, not by the container healthcheck)."""
    deps = {}
    for name in ("retrieval", "generation"):
        try:
            r = await state[name].get("/health")
            deps[name] = "ok" if r.status_code == 200 else f"http_{r.status_code}"
        except Exception as exc:
            deps[name] = type(exc).__name__
    ok = all(v == "ok" for v in deps.values())
    return JSONResponse(status_code=200 if ok else 503, content={"status": "ready" if ok else "degraded", "dependencies": deps})


@app.post("/query")
async def query(req: QueryRequest, x_api_key: Optional[str] = Header(default=None)):
    if API_KEY and not (x_api_key and hmac.compare_digest(x_api_key, API_KEY)):
        QUERIES.labels("rejected").inc()
        return JSONResponse(status_code=401, content={"error": "unauthorized", "message": "missing or invalid X-API-Key"})
    if state["inflight"] >= MAX_INFLIGHT:  # controlled backpressure instead of unbounded queueing
        QUERIES.labels("rejected").inc()
        log_event(logger, "backpressure_reject", logging.WARNING, inflight=state["inflight"])
        return JSONResponse(status_code=429, headers={"Retry-After": "1"},
                            content={"error": "overloaded", "message": "Server busy, retry shortly",
                                     "request_id": request_id_ctx.get()})
    state["inflight"] += 1
    INFLIGHT.inc()
    t_start = time.perf_counter()
    try:
        return await _handle(req, t_start)
    finally:
        state["inflight"] -= 1
        INFLIGHT.dec()
        QUERY_LATENCY.observe(time.perf_counter() - t_start)


async def _handle(req: QueryRequest, t_start: float):
    top_k = req.top_k or DEFAULT_TOP_K
    rid = request_id_ctx.get()
    cache_key = "ans:" + hashlib.sha256(
        f"{req.query.strip().lower()}|{top_k}|{req.collection}|{req.model}|{MIN_SCORE}|{req.include_contexts}".encode()
    ).hexdigest()
    if req.use_cache:
        hit = await state["cache"].get(cache_key)
        if hit:
            QUERIES.labels("abstained" if hit["abstained"] else "answered").inc()
            hit.update(request_id=rid, cached=True, timings={"total_ms": round((time.perf_counter() - t_start) * 1000, 2)})
            log_event(logger, "query_done", outcome="cache_hit", query_chars=len(req.query))
            return hit

    # ---- retrieval ----
    t0 = time.perf_counter()
    try:
        retrieved = await state["retrieval"].post_json(
            "/retrieve", {"query": req.query, "top_k": top_k, **({"collection": req.collection} if req.collection else {})})
    except DownstreamError as exc:
        log_event(logger, "retrieval_failed", logging.ERROR, status=exc.status, detail=exc.detail)
        if exc.status in (400, 404):
            return _fail(exc.status, "bad_request", exc.detail)
        return _fail(503, "retrieval_unavailable", "Retrieval is temporarily unavailable. Please retry.")
    retrieval_ms = (time.perf_counter() - t0) * 1000
    STAGE_LATENCY.labels("retrieval_total").observe(retrieval_ms / 1000)
    STAGE_LATENCY.labels("embedding").observe(retrieved["embedding_ms"] / 1000)
    STAGE_LATENCY.labels("vector_search").observe(retrieved["search_ms"] / 1000)

    all_chunks = retrieved["chunks"]
    relevant = [c for c in all_chunks if c["score"] >= MIN_SCORE]
    retrieved_view = [{k: c[k] for k in ("chunk_id", "doc_id", "filename", "page", "section", "score")} for c in all_chunks]
    timings = {"embedding_ms": retrieved["embedding_ms"], "vector_search_ms": retrieved["search_ms"],
               "retrieval_ms": round(retrieval_ms, 2)}

    def finish(body: dict, outcome: str):
        timings["total_ms"] = round((time.perf_counter() - t_start) * 1000, 2)
        body.update(request_id=rid, query=req.query, timings=timings, retrieved=retrieved_view, cached=False)
        if req.include_contexts:
            body["contexts"] = [c["text"] for c in relevant]
        return body

    # ---- abstain gate: do not call the LLM when nothing relevant was retrieved ----
    if not relevant:
        QUERIES.labels("abstained").inc()
        ABSTENTIONS.labels("no_relevant_context").inc()
        timings["generation_ms"] = 0.0
        log_event(logger, "query_done", outcome="abstained", reason="no_relevant_context",
                  top_score=all_chunks[0]["score"] if all_chunks else None, retrieval_ms=round(retrieval_ms, 1))
        body = finish({"answer": "I could not find relevant information in the policy documents to answer this question.",
                       "abstained": True, "abstain_reason": "no_relevant_context", "sources": [],
                       "usage": {"prompt_tokens": 0, "completion_tokens": 0}, "cost_usd": 0.0}, "abstained")
        return body

    # ---- generation ----
    t1 = time.perf_counter()
    try:
        gen = await state["generation"].post_json(
            "/generate", {"query": req.query, "contexts": relevant, **({"model": req.model} if req.model else {})})
    except DownstreamError as exc:
        log_event(logger, "generation_failed", logging.ERROR, status=exc.status, detail=exc.detail)
        if exc.status == 400:
            return _fail(400, "bad_request", exc.detail)
        resp = _fail(503, "generation_unavailable",
                     "The answer service is temporarily unavailable. Retrieved sources are included; please retry.",
                     sources=retrieved_view[:len(relevant)])
        resp.headers["Retry-After"] = "5"
        return resp
    generation_ms = (time.perf_counter() - t1) * 1000
    STAGE_LATENCY.labels("generation").observe(generation_ms / 1000)
    timings["generation_ms"] = round(generation_ms, 2)
    timings["llm_ms"] = gen["llm_ms"]

    abstained = gen["abstained"]
    QUERIES.labels("abstained" if abstained else "answered").inc()
    if abstained:
        ABSTENTIONS.labels("model_declined").inc()
    log_event(logger, "query_done", outcome="abstained" if abstained else "answered",
              reason="model_declined" if abstained else None, top_k=top_k, chunks_used=len(relevant),
              prompt_tokens=gen["usage"]["prompt_tokens"], completion_tokens=gen["usage"]["completion_tokens"],
              cost_usd=gen["cost_usd"], retrieval_ms=round(retrieval_ms, 1), generation_ms=round(generation_ms, 1),
              total_ms=round((time.perf_counter() - t_start) * 1000, 1),
              retrieved_doc_ids=sorted({str(c["doc_id"]) for c in relevant}), cited_chunk_ids=[c["chunk_id"] for c in gen["citations"]])
    body = finish({"answer": gen["answer"], "abstained": abstained,
                   "abstain_reason": "model_declined" if abstained else None,
                   "sources": gen["citations"], "usage": gen["usage"], "cost_usd": gen["cost_usd"], "model": gen["model"]},
                  "abstained" if abstained else "answered")
    if req.use_cache:
        await state["cache"].set(cache_key, body)
    return body
