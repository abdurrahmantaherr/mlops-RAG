"""In-process end-to-end fixtures: all five apps are wired together through ASGI transports,
Qdrant runs in qdrant-client's in-memory mode, embeddings use the deterministic hash backend.
This exercises the real service code (retries, abstention, citations, metrics) without Docker."""
import importlib.util
import os
import pathlib
import sys
import uuid

os.environ.setdefault("EMBEDDING_BACKEND", "hash")
os.environ.setdefault("QUERY_PREFIX", "")
os.environ.setdefault("LLM_API_KEY", "test-key")
os.environ.setdefault("LLM_MODEL", "mock-model")
os.environ.setdefault("CACHE_ENABLED", "false")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import httpx  # noqa: E402
import pytest_asyncio  # noqa: E402
from qdrant_client import AsyncQdrantClient  # noqa: E402
from qdrant_client.models import Distance, PointStruct, VectorParams  # noqa: E402


def load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


emb_mod = load("emb_app", "services/embedding/app.py")
ret_mod = load("ret_app", "services/retrieval/app.py")
gen_mod = load("gen_app", "services/generation/app.py")
gw_mod = load("gw_app", "services/gateway/app.py")
mock_mod = load("mock_app", "services/mock_llm/app.py")
seed_mod = load("seed_sample", "scripts/seed_sample.py")


def asgi(app, base="http://svc"):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=base)


class Stack:
    pass


@pytest_asyncio.fixture
async def stack():
    s = Stack()
    s.emb, s.ret, s.gen, s.gw, s.mock = emb_mod, ret_mod, gen_mod, gw_mod, mock_mod
    ctxs = [m.app.router.lifespan_context(m.app) for m in (emb_mod, ret_mod, gen_mod, gw_mod)]
    for c in ctxs:
        await c.__aenter__()

    # wire services together in-process
    ret_mod.state["embedding"]._client = asgi(emb_mod.app)
    gen_mod.state["http"] = asgi(mock_mod.app, "http://llm/v1")
    gw_mod.state["retrieval"]._client = asgi(ret_mod.app)
    gw_mod.state["generation"]._client = asgi(gen_mod.app)

    # in-memory Qdrant seeded with the synthetic sample docs, using the same embedder
    q = AsyncQdrantClient(":memory:")
    vecs = emb_mod.HashEmbedder().embed([d[4] for d in seed_mod.DOCS])
    await q.create_collection("insurance_policies", vectors_config=VectorParams(size=384, distance=Distance.COSINE))
    await q.upsert("insurance_policies", points=[
        PointStruct(id=str(uuid.uuid5(seed_mod.NAMESPACE, f"{d[0]}:{i}")), vector=v,
                    payload={"doc_id": d[0], "filename": d[1], "page": d[2], "section": d[3], "chunk_index": i, "text": d[4]})
        for i, (d, v) in enumerate(zip(seed_mod.DOCS, vecs))])
    ret_mod.state["qdrant"] = q

    emb_mod.state["model"] = emb_mod.HashEmbedder()
    emb_mod.state["dim"] = 384
    mock_mod.cfg.update(latency_ms=1, jitter_ms=0, fail_rate=0.0, rpm_limit=0)
    gw_mod.MIN_SCORE = 0.2
    gw_mod.MAX_INFLIGHT = 64
    gw_mod.API_KEY = ""
    gen_mod.LLM_MAX_ATTEMPTS = 3
    s.client = asgi(gw_mod.app, "http://gateway")
    yield s
    await s.client.aclose()
    for c in reversed(ctxs):
        await c.__aexit__(None, None, None)
