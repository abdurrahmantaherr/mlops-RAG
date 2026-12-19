"""
RAGOps Generation Service
-------------------------
POST /generate : question + retrieved chunks -> grounded answer with [Source n] citations.

* LLM_MODE=groq  -> real Groq API call (default)
* LLM_MODE=mock  -> simulated LLM endpoint (fixed latency, no API call). Used ONLY for
                    infrastructure load tests; results are reported separately.

Reliability: request timeout, bounded retries with exponential backoff on
rate-limit / 5xx / network errors, and graceful error responses.
Abstention: if no retrieved chunk reaches MIN_RELEVANCE_SCORE the service does not
call the LLM at all and returns an "insufficient information" answer.
"""

import os
import re
import time
import json
import random
import asyncio
import logging
import socket
import uuid

from datetime import datetime, timezone

import groq
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

SERVICE = "generation"
INSTANCE = socket.gethostname()

app = FastAPI(title="RAGOps Generation Service")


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
LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 5, 7.5, 10, 15, 30, 60)

REQUEST_COUNT = Counter(
    "ragops_http_requests_total", "Total HTTP requests",
    ["service", "method", "endpoint", "status"],
)
REQUEST_DURATION = Histogram(
    "ragops_http_request_duration_seconds", "HTTP request duration in seconds",
    ["service", "method", "endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
)
IN_PROGRESS = Gauge("ragops_http_requests_in_progress", "Requests in progress", ["service"])

LLM_DURATION = Histogram(
    "ragops_llm_duration_seconds", "LLM API call latency (successful calls)",
    ["model", "mode"], buckets=LATENCY_BUCKETS,
)
LLM_TOKENS = Counter(
    "ragops_llm_tokens_total", "LLM tokens consumed",
    ["model", "mode", "type"],  # type = prompt | completion
)
LLM_COST = Counter(
    "ragops_llm_cost_usd_total", "Estimated LLM API cost in USD",
    ["model", "mode"],
)
LLM_ERRORS = Counter(
    "ragops_llm_errors_total", "Failed LLM API attempts",
    ["model", "reason"],
)
LLM_RETRIES = Counter("ragops_llm_retries_total", "LLM API retries", ["model"])
ABSTENTIONS = Counter(
    "ragops_abstentions_total", "Questions answered with an abstention",
    ["reason"],  # no_context | low_relevance | llm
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
LLM_MODE = os.getenv("LLM_MODE", "groq").lower()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))  # retries after first attempt
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1024"))
MIN_RELEVANCE_SCORE = float(os.getenv("MIN_RELEVANCE_SCORE", "0.30"))
# Prices in USD per 1M tokens (input, output) from the Groq models page, checked 2026-12-19.
# The default model's price can be overridden with LLM_PRICE_INPUT_PER_M / LLM_PRICE_OUTPUT_PER_M.
PRICES = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
    "qwen/qwen3.8-27b": (0.80, 4.00),
}
PRICES[GROQ_MODEL] = (
    float(os.getenv("LLM_PRICE_INPUT_PER_M", PRICES.get(GROQ_MODEL, (0.0, 0.0))[0])),
    float(os.getenv("LLM_PRICE_OUTPUT_PER_M", PRICES.get(GROQ_MODEL, (0.0, 0.0))[1])),
)
# Models a request may select (used by the evaluation experiments)
ALLOWED_MODELS = {m.strip() for m in os.getenv(
    "ALLOWED_MODELS", ",".join([GROQ_MODEL, *PRICES])).split(",") if m.strip()}
MOCK_LATENCY = float(os.getenv("MOCK_LLM_LATENCY_SECONDS", "1.0"))

ABSTAIN_ANSWER = (
    "I don't have enough information in the provided insurance documents to answer this question."
)

client = None
if LLM_MODE == "groq" and GROQ_API_KEY:
    # max_retries=0: we implement our own bounded, logged retry loop below
    client = groq.AsyncGroq(api_key=GROQ_API_KEY, max_retries=0, timeout=LLM_TIMEOUT)

if LLM_MODE == "groq" and not GROQ_API_KEY:
    log(logging.WARNING, "GROQ_API_KEY is not set - /generate will return 503")
log(logging.INFO, "generation configured", llm_mode=LLM_MODE, model=GROQ_MODEL,
    min_relevance_score=MIN_RELEVANCE_SCORE)


# ---------------------------------------------------------------- schemas
class RetrievedChunk(BaseModel):
    text: str
    document_id: str = ""
    document_name: str = "Unknown"
    page_number: int = 0
    chunk_number: int = 0
    section: str = ""
    score: float | None = None


class GenerationRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    contexts: list[RetrievedChunk]
    model: str | None = Field(default=None, description="Optional model override (must be in ALLOWED_MODELS)")


SYSTEM_PROMPT = """You are an insurance policy question-answering assistant.

Answer the user's question using ONLY the provided document context.

Rules:
1. Do not invent policy information or use outside knowledge.
2. If the context does not contain enough information to answer, reply exactly:
   "I don't have enough information in the provided insurance documents to answer this question."
3. Cite supporting sources inline using [Source 1], [Source 2], etc.
4. Do not cite sources that were not provided.
5. Distinguish between coverage, exclusions and conditions.
6. The context is made of excerpts that can start or end in the middle of a list or clause. Never
   conclude that something is not covered, not excluded or not mentioned only because an excerpt does
   not show it. Say "not covered" only if the context states it; otherwise apply rule 2.
7. Each source names its document. Use a clause only for the policy it comes from, and never present
   a clause of one policy as part of another.
8. Be clear and concise."""


def is_abstention(answer: str) -> bool:
    return bool(re.search(r"(don't|do not) have enough information", answer, re.I))


async def call_llm(messages, request_id, model):
    """Returns (answer, prompt_tokens, completion_tokens, seconds)."""
    if LLM_MODE == "mock":
        delay = MOCK_LATENCY * random.uniform(0.8, 1.2)
        await asyncio.sleep(delay)
        prompt_tokens = sum(len(m["content"]) for m in messages) // 4
        answer = "[SIMULATED LLM] Based on the retrieved policy wording, see [Source 1]."
        return answer, prompt_tokens, len(answer) // 4, delay

    if client is None:
        raise HTTPException(status_code=503, detail="LLM API key is not configured")

    last_error = None
    for attempt in range(LLM_MAX_RETRIES + 1):
        start = time.perf_counter()
        try:
            extra = {}
            if model.startswith("openai/gpt-oss"):
                # reasoning models: keep reasoning short and out of the answer
                extra = {"reasoning_effort": "low", "include_reasoning": False}
            elif model.startswith("qwen/"):
                extra = {"reasoning_format": "hidden"}
            completion = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.1,
                max_completion_tokens=LLM_MAX_TOKENS,
                **extra,
            )
            seconds = time.perf_counter() - start
            usage = completion.usage
            return (
                completion.choices[0].message.content or "",
                usage.prompt_tokens if usage else 0,
                usage.completion_tokens if usage else 0,
                seconds,
            )
        except groq.RateLimitError as exc:
            reason, retryable = "rate_limit", True
            last_error = exc
            # honour a short Retry-After, otherwise give up quickly
            retry_after = float(exc.response.headers.get("retry-after", "0") or 0)
            if retry_after > 10:
                retryable = False
        except (groq.APITimeoutError, groq.APIConnectionError) as exc:
            reason, retryable, last_error, retry_after = "network", True, exc, 0
        except groq.APIStatusError as exc:
            reason, last_error, retry_after = f"http_{exc.status_code}", exc, 0
            retryable = exc.status_code >= 500
        LLM_ERRORS.labels(model, reason).inc()
        log(logging.WARNING, "llm call failed", request_id=request_id, attempt=attempt + 1,
            reason=reason, error=str(last_error)[:300])
        if not retryable or attempt == LLM_MAX_RETRIES:
            break
        LLM_RETRIES.labels(model).inc()
        await asyncio.sleep(max(retry_after, 0.5 * (2 ** attempt)))

    log(logging.ERROR, "llm unavailable after retries", request_id=request_id,
        error=str(last_error)[:300])
    status = 429 if isinstance(last_error, groq.RateLimitError) else 503
    raise HTTPException(status_code=status, detail="LLM API unavailable, please retry later")


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": SERVICE,
        "instance": INSTANCE,
        "llm_mode": LLM_MODE,
        "model": GROQ_MODEL if LLM_MODE == "groq" else "mock",
        "llm_configured": LLM_MODE == "mock" or client is not None,
    }


@app.post("/generate")
async def generate(request: GenerationRequest, http_request: Request):
    request_id = http_request.state.request_id
    model = request.model or GROQ_MODEL
    if model not in ALLOWED_MODELS:
        raise HTTPException(status_code=400, detail=f"Model not allowed. Allowed: {sorted(ALLOWED_MODELS)}")
    model_label = model if LLM_MODE == "groq" else "mock"

    # ---- abstention without calling the LLM
    relevant = [c for c in request.contexts if (c.score is None or c.score >= MIN_RELEVANCE_SCORE)]
    if not relevant:
        reason = "no_context" if not request.contexts else "low_relevance"
        ABSTENTIONS.labels(reason).inc()
        log(logging.INFO, "abstained", request_id=request_id, reason=reason,
            top_score=max((c.score or 0) for c in request.contexts) if request.contexts else None)
        return {
            "question": request.question, "answer": ABSTAIN_ANSWER, "sources": [],
            "abstained": True, "abstain_reason": reason, "model": model_label,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0}, "llm_seconds": 0.0,
        }

    # ---- build prompt
    context_parts, sources = [], []
    for i, chunk in enumerate(relevant, start=1):
        context_parts.append(
            f"[Source {i}]\nDocument: {chunk.document_name}\nPage: {chunk.page_number}\n"
            f"Section: {chunk.section}\nContent: {chunk.text}"
        )
        sources.append({
            "source": f"Source {i}",
            "document_id": chunk.document_id,
            "document_name": chunk.document_name,
            "page_number": chunk.page_number,
            "chunk_number": chunk.chunk_number,
            "section": chunk.section,
            "score": chunk.score,
        })

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Document context:\n\n" + "\n\n".join(context_parts)
            + f"\n\nUser question:\n{request.question}\n\nProvide a grounded answer with source citations."},
    ]

    answer, p_tok, c_tok, seconds = await call_llm(messages, request_id, model)

    LLM_DURATION.labels(model_label, LLM_MODE).observe(seconds)
    LLM_TOKENS.labels(model_label, LLM_MODE, "prompt").inc(p_tok)
    LLM_TOKENS.labels(model_label, LLM_MODE, "completion").inc(c_tok)
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    cost = 0.0 if LLM_MODE == "mock" else (p_tok * price_in + c_tok * price_out) / 1_000_000
    LLM_COST.labels(model_label, LLM_MODE).inc(cost)

    abstained = is_abstention(answer)
    if abstained:
        ABSTENTIONS.labels("llm").inc()
        sources = []

    log(logging.INFO, "answer generated", request_id=request_id, model=model_label,
        llm_mode=LLM_MODE, llm_seconds=round(seconds, 3), prompt_tokens=p_tok,
        completion_tokens=c_tok, cost_usd=round(cost, 6), abstained=abstained,
        source_documents=sorted({s["document_name"] for s in sources}))

    return {
        "question": request.question,
        "answer": answer,
        "sources": sources,
        "abstained": abstained,
        "model": model_label,
        "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok, "cost_usd": cost},
        "llm_seconds": round(seconds, 3),
    }
