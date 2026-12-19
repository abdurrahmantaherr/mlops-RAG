
import os
import time
import json
import logging
import uuid

from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field
from groq import Groq

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

app = FastAPI(title="RAGOps Generation Service")

# Configure structured logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ragops.generation")

# Prometheus metrics
GENERATION_REQUEST_COUNT = Counter(
    "generation_http_requests_total",
    "Total HTTP requests received by Generation",
    ["method", "endpoint", "status"]
)

GENERATION_REQUEST_DURATION = Histogram(
    "generation_http_request_duration_seconds",
    "Time taken to process Generation HTTP requests",
    ["method", "endpoint"]
)

GENERATION_REQUESTS_IN_PROGRESS = Gauge(
    "generation_http_requests_in_progress",
    "Number of Generation requests currently being processed"
)


# Request monitoring and structured logging
@app.middleware("http")
async def monitor_requests(request: Request, call_next):

    if request.url.path == "/metrics":
        return await call_next(request)

    start_time = time.perf_counter()
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())

    GENERATION_REQUESTS_IN_PROGRESS.inc()

    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code

        response.headers["X-Request-ID"] = request_id

        return response

    finally:
        duration = time.perf_counter() - start_time

        # Update Prometheus metrics
        GENERATION_REQUEST_COUNT.labels(
            method=request.method,
            endpoint=request.url.path,
            status=str(status_code),
        ).inc()

        GENERATION_REQUEST_DURATION.labels(
            method=request.method,
            endpoint=request.url.path,
        ).observe(duration)

        GENERATION_REQUESTS_IN_PROGRESS.dec()

        # Create structured JSON log
        log_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "service": "generation",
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


# Groq configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)

client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None


class RetrievedChunk(BaseModel):
    text: str
    document_name: str = "Unknown"
    page_number: int = 0
    chunk_number: int = 0
    score: float | None = None


class GenerationRequest(BaseModel):
    question: str = Field(min_length=1)
    contexts: list[RetrievedChunk]


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "generation",
        "llm_configured": client is not None
    }


@app.post("/generate")
def generate(request: GenerationRequest):

    # Abstain when no document context is available
    if not request.contexts:
        return {
            "question": request.question,
            "answer": "I don't have enough information in the provided documents to answer this question.",
            "sources": []
        }

    if client is None:
        raise HTTPException(
            status_code=503,
            detail="Groq API key is not configured"
        )

    # Prepare context and source references
    context_parts = []
    sources = []

    for index, chunk in enumerate(request.contexts, start=1):

        source_id = f"Source {index}"

        context_parts.append(
            f"[{source_id}]\n"
            f"Document: {chunk.document_name}\n"
            f"Page: {chunk.page_number}\n"
            f"Content: {chunk.text}"
        )

        sources.append({
            "source": source_id,
            "document_name": chunk.document_name,
            "page_number": chunk.page_number,
            "chunk_number": chunk.chunk_number,
            "score": chunk.score
        })

    context = "\n\n".join(context_parts)

    system_prompt = """
You are an insurance policy question-answering assistant.

Answer the user's question using ONLY the provided document context.

Rules:
1. Do not invent policy information.
2. If the context does not contain enough information,
   clearly say that you do not have enough information.
3. Cite supporting sources using [Source 1], [Source 2], etc.
4. Do not cite sources that were not provided.
5. Distinguish between coverage, exclusions and conditions.
6. Be clear and concise.
"""

    user_prompt = f"""
Document context:

{context}

User question:

{request.question}

Provide a grounded answer with source citations.
"""

    try:
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            temperature=0.1
        )

        answer = completion.choices[0].message.content

        return {
            "question": request.question,
            "answer": answer,
            "sources": sources,
            "model": GROQ_MODEL
        }

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"LLM generation failed: {str(exc)}"
        )
