"""HTTP client for service-to-service calls: timeouts, bounded retries, request-ID propagation."""
import asyncio
import logging
import random
import time
from typing import Any, Optional

import httpx
from prometheus_client import Counter, Histogram

from common.obs import LATENCY_BUCKETS, log_event, request_id_ctx

DOWNSTREAM_REQUESTS = Counter(
    "downstream_requests_total", "Calls to downstream services", ["target", "outcome"]
)
DOWNSTREAM_RETRIES = Counter("downstream_retries_total", "Retried downstream calls", ["target"])
DOWNSTREAM_LATENCY = Histogram(
    "downstream_request_duration_seconds", "Downstream call latency", ["target"], buckets=LATENCY_BUCKETS
)

RETRYABLE_STATUS = {502, 503, 504}


class DownstreamError(Exception):
    """A downstream service failed after bounded retries."""

    def __init__(self, target: str, status: Optional[int], detail: str):
        super().__init__(f"{target} failed (status={status}): {detail}")
        self.target = target
        self.status = status
        self.detail = detail


class ServiceClient:
    def __init__(
        self,
        target: str,
        base_url: str,
        timeout: float = 10.0,
        max_attempts: int = 3,
        backoff: float = 0.2,
        retry_on_timeout: bool = True,
        retry_statuses: Optional[set] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.target = target
        self.max_attempts = max_attempts
        self.backoff = backoff
        self.retry_on_timeout = retry_on_timeout
        # HTTP statuses worth retrying. Pass set() for services that already retry internally
        # (generation) so a single LLM outage is not multiplied across layers.
        self.retry_statuses = RETRYABLE_STATUS if retry_statuses is None else retry_statuses
        self.logger = logger or logging.getLogger(target)
        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(timeout, connect=min(2.0, timeout)),
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def get(self, path: str) -> httpx.Response:
        return await self._client.get(path, headers={"X-Request-ID": request_id_ctx.get()})

    async def post_json(self, path: str, payload: dict) -> Any:
        headers = {"X-Request-ID": request_id_ctx.get()}
        last_detail, last_status = "unknown", None
        for attempt in range(1, self.max_attempts + 1):
            start = time.perf_counter()
            try:
                resp = await self._client.post(path, json=payload, headers=headers)
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError) as exc:
                last_detail, last_status = f"{type(exc).__name__}", None
            except httpx.TimeoutException as exc:
                last_detail, last_status = f"{type(exc).__name__}", None
                if not self.retry_on_timeout:
                    DOWNSTREAM_REQUESTS.labels(self.target, "timeout").inc()
                    raise DownstreamError(self.target, None, last_detail)
            else:
                DOWNSTREAM_LATENCY.labels(self.target).observe(time.perf_counter() - start)
                if resp.status_code < 400:
                    DOWNSTREAM_REQUESTS.labels(self.target, "ok").inc()
                    return resp.json()
                last_status = resp.status_code
                last_detail = _error_text(resp)
                if resp.status_code not in self.retry_statuses:
                    DOWNSTREAM_REQUESTS.labels(self.target, "error").inc()
                    raise DownstreamError(self.target, resp.status_code, last_detail)
            if attempt < self.max_attempts:
                DOWNSTREAM_RETRIES.labels(self.target).inc()
                delay = self.backoff * (2 ** (attempt - 1)) * (0.5 + random.random())
                log_event(
                    self.logger, "downstream_retry", logging.WARNING,
                    target=self.target, attempt=attempt, detail=last_detail, status=last_status,
                    retry_in_ms=round(delay * 1000),
                )
                await asyncio.sleep(delay)
        DOWNSTREAM_REQUESTS.labels(self.target, "failed").inc()
        raise DownstreamError(self.target, last_status, last_detail)


def _error_text(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        if isinstance(body, dict):
            return str(body.get("error") or body.get("detail") or body)[:200]
    except Exception:
        pass
    return resp.text[:200]
