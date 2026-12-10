import httpx
import pytest

from common.clients import DOWNSTREAM_RETRIES
from common.obs import JsonFormatter, redact
import logging



async def ask(stack, q, **kw):
    return await stack.client.post("/query", json={"query": q, **kw})


async def test_answerable_question_returns_cited_sources(stack):
    r = await ask(stack, "Does motor insurance cover damage caused by flooding?", include_contexts=True)
    assert r.status_code == 200
    body = r.json()
    assert body["abstained"] is False
    assert body["sources"], "answer must carry citations"
    assert body["sources"][0]["filename"].endswith(".pdf") and body["sources"][0]["page"]
    assert "[1]" in body["answer"]
    assert {"embedding_ms", "vector_search_ms", "retrieval_ms", "generation_ms", "total_ms"} <= set(body["timings"])
    assert body["usage"]["prompt_tokens"] > 0
    assert r.headers["x-request-id"] == body["request_id"]


async def test_irrelevant_question_abstains_without_calling_llm(stack):
    before = stack.gen.LLM_REQUESTS.labels("mock-model", "ok")._value.get()
    r = await ask(stack, "What is the price of Bitcoin today?")
    body = r.json()
    assert r.status_code == 200 and body["abstained"] is True
    assert body["abstain_reason"] == "no_relevant_context" and body["sources"] == []
    assert stack.gen.LLM_REQUESTS.labels("mock-model", "ok")._value.get() == before


async def test_model_declining_is_reported_as_abstention(stack):
    # contexts are relevant enough to pass the gate, but the (mock) LLM sees no [1] block -> abstains
    stack.mock.cfg["latency_ms"] = 1
    async def decline(messages, model):
        return {"choices": [{"message": {"content": "INSUFFICIENT_CONTEXT"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
    orig = stack.gen.call_llm
    stack.gen.call_llm = decline
    try:
        r = await ask(stack, "Does motor insurance cover damage caused by flooding?")
    finally:
        stack.gen.call_llm = orig
    assert r.json()["abstained"] is True and r.json()["abstain_reason"] == "model_declined"


async def test_llm_down_gives_bounded_retries_and_graceful_error(stack):
    stack.mock.cfg["fail_rate"] = 1.0
    before = stack.gen.LLM_REQUESTS.labels("mock-model", "failed")._value.get()
    r = await ask(stack, "Does motor insurance cover damage caused by flooding?")
    assert r.status_code == 503
    body = r.json()
    assert body["error"] == "generation_unavailable" and body["request_id"] and body["sources"]
    assert r.headers["retry-after"]
    assert "Traceback" not in r.text
    assert stack.gen.LLM_REQUESTS.labels("mock-model", "failed")._value.get() == before + 1  # one logical failure, not one per layer
    assert stack.mock.REQS.labels("failed")._value.get() >= 3  # generation retried the LLM 3x (bounded)


async def test_llm_rate_limit_is_retried_honouring_retry_after(stack):
    calls = {"n": 0}
    good = {"choices": [{"message": {"content": "Floods are covered [1]"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"retry-after": "0"}, json={"error": "rate"})
        return httpx.Response(200, json=good)

    stack.gen.state["http"] = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://llm")
    r = await ask(stack, "Does motor insurance cover damage caused by flooding?")
    assert r.status_code == 200 and calls["n"] == 2


async def test_embedding_replica_failure_is_retried(stack):
    state = {"n": 0}
    real = httpx.ASGITransport(app=stack.emb.app)

    class Flaky(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            state["n"] += 1
            if state["n"] == 1:
                raise httpx.ConnectError("replica down")
            return await real.handle_async_request(request)

    stack.ret.state["embedding"]._client = httpx.AsyncClient(transport=Flaky(), base_url="http://embedding")
    before = DOWNSTREAM_RETRIES.labels("embedding")._value.get()
    r = await ask(stack, "What documents are required to submit a motor insurance claim?")
    assert r.status_code == 200 and r.json()["abstained"] is False
    assert DOWNSTREAM_RETRIES.labels("embedding")._value.get() == before + 1


async def test_embedding_fully_down_returns_503(stack):
    def boom(request):
        raise httpx.ConnectError("down")
    stack.ret.state["embedding"]._client = httpx.AsyncClient(transport=httpx.MockTransport(boom), base_url="http://embedding")
    stack.ret.state["embedding"].backoff = 0.001
    r = await ask(stack, "anything about motor cover")
    assert r.status_code == 503 and r.json()["error"] == "retrieval_unavailable"


async def test_qdrant_down_returns_503(stack):
    class Dead:
        async def query_points(self, **kw):
            raise ConnectionError("qdrant unreachable")
        async def close(self): pass
    stack.ret.state["qdrant"] = Dead()
    r = await ask(stack, "Does home insurance cover theft?")
    assert r.status_code == 503 and r.json()["error"] == "retrieval_unavailable"


async def test_unknown_collection_is_404_and_foreign_collection_rejected(stack):
    assert (await ask(stack, "motor cover", collection="insurance_missing")).status_code == 404
    assert (await ask(stack, "motor cover", collection="secrets")).status_code == 400


async def test_backpressure_rejects_when_overloaded(stack):
    stack.gw.MAX_INFLIGHT = 0
    r = await ask(stack, "motor cover")
    assert r.status_code == 429 and r.headers["retry-after"] == "1"


async def test_api_key_enforced_when_configured(stack):
    stack.gw.API_KEY = "s3cret"
    assert (await ask(stack, "motor cover")).status_code == 401
    ok = await stack.client.post("/query", json={"query": "Does home insurance cover theft?"}, headers={"X-API-Key": "s3cret"})
    assert ok.status_code == 200


async def test_input_validation(stack):
    assert (await ask(stack, "")).status_code == 422
    assert (await ask(stack, "x" * 1001)).status_code == 422
    assert (await ask(stack, "motor", top_k=0)).status_code == 422


async def test_model_override_must_be_allow_listed(stack):
    r = await ask(stack, "Does home insurance cover theft?", model="gpt-evil")
    assert r.status_code == 400


async def test_answer_cache_hit(stack):
    import fakeredis.aioredis as fr
    from common.cache import JsonCache
    cache = JsonCache("answer", "", 60, False, logging.getLogger("t"))
    cache._redis = fr.FakeRedis()
    stack.gw.state["cache"] = cache
    q = "Does home insurance cover theft? What conditions apply?"
    first = (await ask(stack, q)).json()
    second = (await ask(stack, q)).json()
    assert first["cached"] is False and second["cached"] is True
    assert second["answer"] == first["answer"]


async def test_metrics_endpoints_expose_pipeline_metrics(stack):
    await ask(stack, "Does home insurance cover theft?")
    text = (await asgi_get(stack.gw.app, "/metrics")).text
    for name in ("rag_queries_total", "rag_query_duration_seconds_bucket", "rag_stage_duration_seconds_bucket",
                 "http_requests_total", "downstream_requests_total"):
        assert name in text


async def asgi_get(app, path):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://x") as c:
        return await c.get(path)


async def test_dependency_health(stack):
    r = await stack.client.get("/ready")
    assert r.status_code == 200 and r.json()["dependencies"] == {"retrieval": "ok", "generation": "ok"}


def test_secrets_never_appear_in_logs():
    fmt = JsonFormatter("t")
    rec = logging.LogRecord("t", logging.INFO, "", 0, "calling with Authorization: Bearer gsk_abcdefghijklmnop1234", None, None)
    rec.fields = {"key": "sk-abcdefghijklmnop", "url": "x"}
    out = fmt.format(rec)
    assert "gsk_abc" not in out and "sk-abcdef" not in out and "[REDACTED]" in out
    assert redact("AIzaSyA1234567890abcdefghijklmnop") == "[REDACTED]"


def test_citation_parsing_ignores_out_of_range_markers():
    ctx = [stack_ctx(i) for i in range(1, 3)]
    from conftest import gen_mod
    cites = gen_mod.parse_citations("Covered [1]. Also [2][2] and bogus [7].", ctx)
    assert [c["index"] for c in cites] == [1, 2]


def stack_ctx(i):
    from conftest import gen_mod
    return gen_mod.Context(chunk_id=str(i), doc_id="d", filename="f.pdf", page=i, text="t")
