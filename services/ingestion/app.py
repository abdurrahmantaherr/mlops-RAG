from io import BytesIO
from datetime import datetime, timezone

import os
import time
import json
import logging
import uuid
import httpx
import fitz
import pytesseract

from PIL import Image
from pypdf import PdfReader
from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Response

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST,
)


app = FastAPI(title="RAGOps Ingestion Service")


# Structured logging configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ragops.ingestion")


# Prometheus metrics
INGESTION_REQUEST_COUNT = Counter(
    "ingestion_http_requests_total",
    "Total HTTP requests received by Ingestion",
    ["method", "endpoint", "status"]
)

INGESTION_REQUEST_DURATION = Histogram(
    "ingestion_http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "endpoint"]
)

INGESTION_REQUESTS_IN_PROGRESS = Gauge(
    "ingestion_http_requests_in_progress",
    "Number of requests currently being processed"
)


# Request monitoring and structured logging middleware
@app.middleware("http")
async def monitor_requests(request: Request, call_next):

    if request.url.path == "/metrics":
        return await call_next(request)

    start_time = time.perf_counter()
    request_id = str(uuid.uuid4())

    INGESTION_REQUESTS_IN_PROGRESS.inc()

    status_code = 500

    try:
        response = await call_next(request)

        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id

        return response

    finally:
        duration = time.perf_counter() - start_time

        INGESTION_REQUEST_COUNT.labels(
            method=request.method,
            endpoint=request.url.path,
            status=str(status_code),
        ).inc()

        INGESTION_REQUEST_DURATION.labels(
            method=request.method,
            endpoint=request.url.path,
        ).observe(duration)

        INGESTION_REQUESTS_IN_PROGRESS.dec()

        log_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "service": "ingestion",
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


# Embedding service URL
EMBEDDING_URL = os.getenv(
    "EMBEDDING_URL",
    "http://localhost:8002"
)


# Clean extracted text
def clean_text(text: str) -> str:
    return " ".join(text.split())


# Divide document text into chunks
def create_chunks(text: str, chunk_size: int = 400, overlap: int = 50):
    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size

        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


# Extract text from a PDF page, using OCR when necessary
def extract_page_text(pdf_page, image_page):

    extracted_text = pdf_page.extract_text() or ""

    if extracted_text.strip():
        return extracted_text, "text_extraction"

    pixmap = image_page.get_pixmap(matrix=fitz.Matrix(2, 2))

    image_bytes = pixmap.tobytes("png")
    image = Image.open(BytesIO(image_bytes))

    ocr_text = pytesseract.image_to_string(
        image,
        lang="eng"
    )

    return ocr_text, "ocr"


# Health endpoint
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "ingestion"
    }


# PDF ingestion endpoint
@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported"
        )

    pdf_document = None

    try:
        contents = await file.read()

        pdf_reader = PdfReader(BytesIO(contents))

        pdf_document = fitz.open(
            stream=contents,
            filetype="pdf"
        )

        document_chunks = []

        extraction_methods = {
            "text_extraction": 0,
            "ocr": 0
        }

        for page_number, pdf_page in enumerate(pdf_reader.pages):

            image_page = pdf_document[page_number]

            extracted_text, method = extract_page_text(
                pdf_page,
                image_page
            )

            cleaned_text = clean_text(extracted_text)

            if not cleaned_text:
                continue

            extraction_methods[method] += 1

            chunks = create_chunks(cleaned_text)

            for chunk_number, chunk in enumerate(chunks, start=1):

                document_chunks.append({
                    "text": chunk,
                    "metadata": {
                        "document_name": file.filename,
                        "page_number": page_number + 1,
                        "chunk_number": chunk_number,
                        "extraction_method": method
                    }
                })

        if not document_chunks:
            raise HTTPException(
                status_code=422,
                detail="No extractable text found, even after OCR"
            )

        # Send chunks to the Embedding Service
        async with httpx.AsyncClient(timeout=300.0) as client:

            response = await client.post(
                f"{EMBEDDING_URL}/embed-and-store",
                json={
                    "chunks": document_chunks
                }
            )

            response.raise_for_status()

            embedding_result = response.json()

        return {
            "message": "Document ingested successfully",
            "document_name": file.filename,
            "total_pages": len(pdf_reader.pages),
            "total_chunks": len(document_chunks),
            "extraction_methods": extraction_methods,
            "embedding_result": embedding_result
        }

    except HTTPException:
        raise

    except httpx.RequestError:
        raise HTTPException(
            status_code=502,
            detail="Could not connect to the Embedding Service"
        )

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=502,
            detail="Embedding Service failed to process the chunks"
        )

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not process PDF: {str(exc)}"
        )

    finally:
        if pdf_document is not None:
            pdf_document.close()
