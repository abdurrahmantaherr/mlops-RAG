"""Observability: structured JSON logs, request IDs, Prometheus HTTP metrics.

Every service calls `setup_service(app, "name")`. It
  * installs a JSON log formatter (one line per event, scraped by Promtail -> Loki),
  * assigns/propagates an X-Request-ID,
  * records HTTP throughput / latency / in-flight metrics,
  * exposes GET /metrics.
Secrets are scrubbed from every log line.
"""
import contextvars
import json
import logging
import os
import re
import sys
import time
import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

request_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

_SECRET_RE = re.compile(
    r"(gsk_[A-Za-z0-9]{8,}|sk-[A-Za-z0-9_\-]{8,}|AIza[0-9A-Za-z_\-]{20,}|Bearer\s+[A-Za-z0-9._\-]{8,})"
)

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 12, 20, 30, 60)

HTTP_REQUESTS = Counter(
    "http_requests_total", "HTTP requests", ["service", "method", "path", "status"]
)
HTTP_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency",
    ["service", "method", "path"],
    buckets=LATENCY_BUCKETS,
)
HTTP_INFLIGHT = Gauge("http_inflight_requests", "In-flight HTTP requests", ["service"])


def redact(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", text)


class JsonFormatter(logging.Formatter):
    def __init__(self, service: str):
        super().__init__()
        self.service = service

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "service": self.service,
            "request_id": request_id_ctx.get(),
            "event": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if fields:
            entry.update(fields)
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return redact(json.dumps(entry, default=str))


def setup_logging(service: str) -> logging.Logger:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter(service))
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    # uvicorn's own access log duplicates ours
    logging.getLogger("uvicorn.access").disabled = True
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return logging.getLogger(service)


def log_event(logger: logging.Logger, event: str, level: int = logging.INFO, **fields) -> None:
    logger.log(level, event, extra={"fields": fields})


def setup_service(app: FastAPI, service: str) -> logging.Logger:
    logger = setup_logging(service)

    @app.middleware("http")
    async def _observe(request: Request, call_next):
        if request.url.path == "/metrics":
            return await call_next(request)
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        token = request_id_ctx.set(rid)
        HTTP_INFLIGHT.labels(service).inc()
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        except Exception as exc:  # last-resort handler: never leak a stack trace to clients
            log_event(logger, "unhandled_exception", logging.ERROR, error=repr(exc), path=request.url.path)
            response = JSONResponse(
                status_code=500,
                content={"error": "internal_error", "message": "Unexpected server error", "request_id": rid},
            )
        finally:
            elapsed = time.perf_counter() - start
            HTTP_INFLIGHT.labels(service).dec()
            route = request.scope.get("route")
            path = getattr(route, "path", None) or "unmatched"
            HTTP_REQUESTS.labels(service, request.method, path, str(status)).inc()
            HTTP_LATENCY.labels(service, request.method, path).observe(elapsed)
            if path not in ("/health", "/ready"):
                log_event(
                    logger,
                    "http_request",
                    logging.ERROR if status >= 500 else logging.INFO,
                    method=request.method,
                    path=path,
                    status=status,
                    duration_ms=round(elapsed * 1000, 2),
                )
            request_id_ctx.reset(token)
        response.headers["X-Request-ID"] = rid
        return response

    @app.get("/metrics", include_in_schema=False)
    def _metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return logger
