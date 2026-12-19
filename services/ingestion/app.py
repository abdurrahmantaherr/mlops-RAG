"""
RAGOps Ingestion Service (offline pipeline)
-------------------------------------------
POST /ingest : PDF -> text extraction (pypdf, OCR fallback) -> cleaning -> chunking
               -> Embedding service (/embed-and-store) -> Qdrant

* Duplicate prevention: document_id = SHA-256 of the file bytes. If that id is
  already indexed the upload is skipped (HTTP 200, status "duplicate").
* Versioning: a new file with the same name but different content replaces the
  old version's chunks (incremental indexing).
* Metadata stored per chunk: document_id, document_name, page_number, section,
  chunk_number, chunk_index, extraction_method, chunk_tokens, overlap.
* Chunks are sent to the embedding service in batches, concurrently, so several
  embedding replicas share the work. The online pipeline is never blocked.
* Failures (invalid PDF, no text, embedding errors) are logged and returned as
  HTTP errors without crashing the service.
"""

import os
import re
import time
import json
import asyncio
import hashlib
import logging
import socket
import uuid

from io import BytesIO
from datetime import datetime, timezone

import httpx
import fitz
import pytesseract

from PIL import Image
from pypdf import PdfReader
from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Response, Query
from fastapi.concurrency import run_in_threadpool

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

SERVICE = "ingestion"
INSTANCE = socket.gethostname()

app = FastAPI(title="RAGOps Ingestion Service")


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
LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600)

REQUEST_COUNT = Counter(
    "ragops_http_requests_total", "Total HTTP requests",
    ["service", "method", "endpoint", "status"],
)
REQUEST_DURATION = Histogram(
    "ragops_http_request_duration_seconds", "HTTP request duration in seconds",
    ["service", "method", "endpoint"], buckets=LATENCY_BUCKETS,
)
IN_PROGRESS = Gauge("ragops_http_requests_in_progress", "Requests in progress", ["service"])

DOCUMENTS = Counter(
    "ragops_ingestion_documents_total", "Documents processed by outcome",
    ["status"],  # indexed | duplicate | failed
)
CHUNKS_INDEXED = Counter("ragops_ingestion_chunks_indexed_total", "Chunks indexed into Qdrant")
PAGES = Counter("ragops_ingestion_pages_total", "Pages processed", ["method"])  # text_extraction | ocr
INGEST_DURATION = Histogram(
    "ragops_ingestion_duration_seconds", "Total time to ingest one document",
    buckets=LATENCY_BUCKETS,
)
EXTRACT_DURATION = Histogram(
    "ragops_ingestion_extraction_duration_seconds", "PDF parsing + chunking time",
    buckets=LATENCY_BUCKETS,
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
EMBEDDING_URL = os.getenv("EMBEDDING_URL", "http://localhost:8002")
DEFAULT_CHUNK_TOKENS = int(os.getenv("CHUNK_TOKENS", "256"))
DEFAULT_OVERLAP = float(os.getenv("CHUNK_OVERLAP", "0.10"))  # fraction of chunk size
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "32"))
EMBED_CONCURRENCY = int(os.getenv("EMBED_CONCURRENCY", "4"))
EMBED_RETRIES = int(os.getenv("EMBED_RETRIES", "2"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
# Rough conversion for English text with the MiniLM WordPiece tokenizer
WORDS_PER_TOKEN = 0.75

# Only the keyword alternative is case-insensitive; numbered headings must be
# followed by a capital letter (e.g. "3. Exclusions"), not ordinary sentences.
HEADING_RE = re.compile(
    r"^(?i:section|part|chapter|schedule|annexure|clause|article)\b"
    r"|^\d+(\.\d+)*[.)]?\s+[A-Z][a-z]+"
)


# ---------------------------------------------------------------- helpers
def clean_text(text: str) -> str:
    """Remove control characters, de-hyphenate line breaks, collapse whitespace."""
    # drop invalid code points (e.g. lone UTF-16 surrogates some PDFs produce)
    text = text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    text = text.replace("\x00", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return text.strip()


def is_heading(line: str) -> bool:
    line = line.strip()
    if not (4 <= len(line) <= 90):
        return False
    letters = [c for c in line if c.isalpha()]
    if len(letters) < 3:
        return False
    # ALL-CAPS lines such as "GENERAL EXCLUSIONS" (mostly letters, short)
    if line.isupper() and len(line.split()) <= 12:
        return True
    # numbered / keyword headings like "3. Exclusions" / "Section II - Liability"
    return bool(HEADING_RE.match(line)) and len(line.split()) <= 10 and not line.endswith((".", ",", ";"))


def page_words_with_sections(page_text: str, current_section: str):
    """Return [(word, section)], tracking the most recent heading."""
    words = []
    for line in page_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if is_heading(line):
            current_section = " ".join(line.split())[:120]
        for w in line.split():
            words.append((w, current_section))
    return words, current_section


def create_chunks(words_with_sections, chunk_tokens: int, overlap: float):
    """Sliding-window chunking measured in (approximate) tokens."""
    chunk_words = max(20, int(chunk_tokens * WORDS_PER_TOKEN))
    step = max(1, chunk_words - int(chunk_words * overlap))
    chunks = []
    start = 0
    while start < len(words_with_sections):
        window = words_with_sections[start:start + chunk_words]
        chunks.append((" ".join(w for w, _ in window), window[0][1]))
        if start + chunk_words >= len(words_with_sections):
            break
        start += step
    return chunks


def extract_page_text(pdf_page, image_page):
    text = ""
    try:
        text = pdf_page.extract_text() or ""
    except Exception:
        text = ""
    if len(text.strip()) >= 20:
        return text, "text_extraction"
    # Scanned page -> OCR
    pixmap = image_page.get_pixmap(matrix=fitz.Matrix(2, 2))
    image = Image.open(BytesIO(pixmap.tobytes("png")))
    return pytesseract.image_to_string(image, lang="eng"), "ocr"


def parse_pdf(contents: bytes, filename: str, document_id: str, chunk_tokens: int, overlap: float):
    """CPU-heavy work; runs in a thread so the event loop stays responsive."""
    reader = PdfReader(BytesIO(contents))
    pdf_document = fitz.open(stream=contents, filetype="pdf")
    try:
        chunks, methods = [], {"text_extraction": 0, "ocr": 0}
        section = ""
        chunk_index = 0
        for page_number, pdf_page in enumerate(reader.pages, start=1):
            raw, method = extract_page_text(pdf_page, pdf_document[page_number - 1])
            text = clean_text(raw)
            if not text:
                continue
            methods[method] += 1
            PAGES.labels(method).inc()
            words, section = page_words_with_sections(text, section)
            for chunk_number, (chunk_text, chunk_section) in enumerate(
                create_chunks(words, chunk_tokens, overlap), start=1
            ):
                chunks.append({
                    "text": chunk_text,
                    "metadata": {
                        "document_id": document_id,
                        "document_name": filename,
                        "page_number": page_number,
                        "section": chunk_section,
                        "chunk_number": chunk_number,
                        "chunk_index": chunk_index,
                        "extraction_method": method,
                        "chunk_tokens": chunk_tokens,
                        "overlap": overlap,
                        "indexed_at": datetime.now(timezone.utc).isoformat(),
                    },
                })
                chunk_index += 1
        return chunks, methods, len(reader.pages)
    finally:
        pdf_document.close()


async def embed_batches(client, chunks, collection, headers):
    """Send chunk batches concurrently (bounded) with bounded retries."""
    sem = asyncio.Semaphore(EMBED_CONCURRENCY)

    async def send(batch):
        async with sem:
            for attempt in range(EMBED_RETRIES + 1):
                try:
                    r = await client.post(
                        f"{EMBEDDING_URL}/embed-and-store",
                        json={"chunks": batch, "collection": collection},
                        headers=headers,
                    )
                    r.raise_for_status()
                    return r.json()["total_vectors"]
                except (httpx.RequestError, httpx.HTTPStatusError) as exc:
                    if attempt == EMBED_RETRIES:
                        raise
                    log(logging.WARNING, "embedding batch failed, retrying",
                        request_id=headers["X-Request-ID"], attempt=attempt + 1, error=repr(exc)[:200])
                    await asyncio.sleep(0.5 * (2 ** attempt))

    batches = [chunks[i:i + EMBED_BATCH_SIZE] for i in range(0, len(chunks), EMBED_BATCH_SIZE)]
    results = await asyncio.gather(*(send(b) for b in batches))
    return sum(results)


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    return {"status": "healthy", "service": SERVICE, "instance": INSTANCE}


@app.post("/ingest")
async def ingest_document(
    request: Request,
    file: UploadFile = File(...),
    chunk_tokens: int = Query(DEFAULT_CHUNK_TOKENS, ge=64, le=2048),
    overlap: float = Query(DEFAULT_OVERLAP, ge=0.0, le=0.5),
    collection: str | None = Query(None, description="Target Qdrant collection (experiments)"),
    force: bool = Query(False, description="Re-index even if the document already exists"),
):
    request_id = request.state.request_id
    headers = {"X-Request-ID": request_id}
    started = time.perf_counter()
    filename = os.path.basename(file.filename or "")

    def fail(status, detail, **fields):
        DOCUMENTS.labels("failed").inc()
        log(logging.ERROR, "ingestion failed", request_id=request_id,
            document_name=filename, status_code=status, error=detail, **fields)
        return HTTPException(status_code=status, detail=detail)

    if not filename.lower().endswith(".pdf"):
        raise fail(400, "Only PDF files are supported")

    contents = await file.read()
    if not contents:
        raise fail(400, "Uploaded file is empty")
    if len(contents) > MAX_UPLOAD_MB * 1024 * 1024:
        raise fail(413, f"File larger than {MAX_UPLOAD_MB} MB")
    if not contents.startswith(b"%PDF"):
        raise fail(400, "File is not a valid PDF (missing %PDF header)")

    document_id = hashlib.sha256(contents).hexdigest()[:32]

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=5.0)) as client:
        # ---- duplicate check
        try:
            r = await client.get(f"{EMBEDDING_URL}/documents/{document_id}",
                                 params={"collection": collection} if collection else None,
                                 headers=headers)
            r.raise_for_status()
            existing = r.json()
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            raise fail(503, f"Embedding service unavailable: {exc}")

        if existing["exists"] and not force:
            DOCUMENTS.labels("duplicate").inc()
            log(logging.INFO, "duplicate document skipped", request_id=request_id,
                document_name=filename, document_id=document_id, chunks=existing["chunks"])
            return {
                "status": "duplicate",
                "message": "Document already indexed; skipped",
                "document_id": document_id,
                "document_name": filename,
                "existing_chunks": existing["chunks"],
            }

        # ---- parse + chunk (in a worker thread)
        t0 = time.perf_counter()
        try:
            chunks, methods, total_pages = await run_in_threadpool(
                parse_pdf, contents, filename, document_id, chunk_tokens, overlap
            )
        except Exception as exc:
            raise fail(422, f"Could not parse PDF: {exc}")
        EXTRACT_DURATION.observe(time.perf_counter() - t0)

        if not chunks:
            raise fail(422, "No extractable text found, even after OCR")

        # ---- remove older versions of the same file name (incremental update)
        try:
            await client.delete(
                f"{EMBEDDING_URL}/documents/by-name/{filename}",
                params={"keep_document_id": document_id, **({"collection": collection} if collection else {})},
                headers=headers,
            )
        except httpx.RequestError:
            pass

        # ---- embed + store
        try:
            stored = await embed_batches(client, chunks, collection, headers)
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            raise fail(502, f"Embedding service failed to process the chunks: {exc!r}")
        except Exception as exc:  # never let one bad document crash a request
            raise fail(500, f"Unexpected ingestion error: {exc!r}")

    duration = time.perf_counter() - started
    DOCUMENTS.labels("indexed").inc()
    CHUNKS_INDEXED.inc(stored)
    INGEST_DURATION.observe(duration)
    log(logging.INFO, "document indexed", request_id=request_id, document_name=filename,
        document_id=document_id, pages=total_pages, chunks=stored,
        extraction_methods=methods, chunk_tokens=chunk_tokens, overlap=overlap,
        collection=collection, duration_seconds=round(duration, 3))

    return {
        "status": "indexed",
        "message": "Document ingested successfully",
        "document_id": document_id,
        "document_name": filename,
        "total_pages": total_pages,
        "total_chunks": stored,
        "extraction_methods": methods,
        "chunk_tokens": chunk_tokens,
        "overlap": overlap,
        "collection": collection,
        "duration_seconds": round(duration, 3),
        "chunks_per_second": round(stored / duration, 2) if duration else None,
    }
