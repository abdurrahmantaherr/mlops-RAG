"""Simulated OpenAI-compatible LLM endpoint for infrastructure load tests and fault injection.

Results obtained with this service measure the RAG *infrastructure* only. Report them
separately from real end-to-end runs (assignment section 8).

Runtime controls:
  POST /admin/config {"latency_ms": 400, "fail_rate": 0.0, "fail_status": 503, "rpm_limit": 0}
  GET  /admin/config
"""
import asyncio
import random
import re
import time
from collections import deque

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from prometheus_client import Counter

from common.config import env_float, env_int
from common.obs import setup_service

app = FastAPI(title="Mock LLM")
logger = setup_service(app, "mock-llm")
REQS = Counter("mock_llm_requests_total", "Mock LLM requests", ["outcome"])

cfg = {
    "latency_ms": env_float("MOCK_LLM_LATENCY_MS", 400.0),
    "jitter_ms": env_float("MOCK_LLM_JITTER_MS", 150.0),
    "fail_rate": env_float("MOCK_LLM_FAIL_RATE", 0.0),
    "fail_status": env_int("MOCK_LLM_FAIL_STATUS", 503),
    "rpm_limit": env_int("MOCK_LLM_RPM_LIMIT", 0),  # 0 = unlimited
}
recent: deque = deque()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/admin/config")
def get_config():
    return cfg


@app.post("/admin/config")
async def set_config(request: Request):
    cfg.update(await request.json())
    return cfg


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    now = time.time()
    if cfg["rpm_limit"]:
        while recent and now - recent[0] > 60:
            recent.popleft()
        if len(recent) >= cfg["rpm_limit"]:
            REQS.labels("rate_limited").inc()
            return JSONResponse(status_code=429, headers={"retry-after": "2"}, content={"error": {"message": "rate limit"}})
        recent.append(now)
    if random.random() < cfg["fail_rate"]:
        REQS.labels("failed").inc()
        return JSONResponse(status_code=int(cfg["fail_status"]), content={"error": {"message": "injected failure"}})

    await asyncio.sleep(max(0.0, cfg["latency_ms"] + random.uniform(-cfg["jitter_ms"], cfg["jitter_ms"])) / 1000)
    user = next((m["content"] for m in reversed(body.get("messages", [])) if m["role"] == "user"), "")
    match = re.search(r"\[1\][^\n]*\n(.+?)(?:\n\n|\Z)", user, re.S)
    if match:
        first = re.split(r"(?<=[.!?])\s", match.group(1).strip())[0][:300]
        answer = f"According to the policy: {first} [1]"
    else:
        answer = "INSUFFICIENT_CONTEXT"
    pt = max(1, len(user) // 4)
    ct = max(1, len(answer) // 4)
    REQS.labels("ok").inc()
    return {
        "id": "mock", "object": "chat.completion", "model": body.get("model", "mock"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
    }
