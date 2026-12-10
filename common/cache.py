"""Optional Redis cache. Every failure degrades to a cache miss; Redis is never required."""
import json
import logging
from typing import Any, Optional

from prometheus_client import Counter

from common.obs import log_event

CACHE_REQUESTS = Counter("cache_requests_total", "Cache lookups", ["cache", "result"])


class JsonCache:
    def __init__(self, name: str, url: str, ttl: int, enabled: bool, logger: logging.Logger):
        self.name, self.ttl, self.logger = name, ttl, logger
        self._redis = None
        if enabled and url:
            import redis.asyncio as aioredis

            self._redis = aioredis.from_url(url, socket_timeout=0.3, socket_connect_timeout=0.3)

    @property
    def enabled(self) -> bool:
        return self._redis is not None

    async def get(self, key: str) -> Optional[Any]:
        if not self._redis:
            return None
        try:
            raw = await self._redis.get(key)
        except Exception as exc:
            CACHE_REQUESTS.labels(self.name, "error").inc()
            log_event(self.logger, "cache_error", logging.WARNING, cache=self.name, error=type(exc).__name__)
            return None
        CACHE_REQUESTS.labels(self.name, "hit" if raw else "miss").inc()
        return json.loads(raw) if raw else None

    async def set(self, key: str, value: Any) -> None:
        if not self._redis:
            return
        try:
            await self._redis.set(key, json.dumps(value), ex=self.ttl)
        except Exception as exc:
            CACHE_REQUESTS.labels(self.name, "error").inc()
            log_event(self.logger, "cache_error", logging.WARNING, cache=self.name, error=type(exc).__name__)

    async def aclose(self) -> None:
        if self._redis:
            await self._redis.aclose()
