import json
from contextlib import asynccontextmanager

import httpx
import pytest

from askdocs import generate
from askdocs.api.config import Settings
from askdocs.api.deps import get_http_client, get_settings
from askdocs.api.main import app

API_KEYS = "key-alice:alice,key-bob:bob"


def make_settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        api_keys=API_KEYS,
        db_path=str(tmp_path / "tenant.db"),
        api_key="test-llm-key",
        base_url="http://llm.test/v1",
        model="test-model",
        embed_base_url="http://embed.test/v1",
        embed_model="test-embed",
    )


def make_upstream_handler():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            payload = json.loads(request.content)
            inputs = payload["input"]
            if isinstance(inputs, str):
                inputs = [inputs]
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": index, "embedding": [1.0, 0.0, 0.0]}
                        for index, _ in enumerate(inputs)
                    ]
                },
            )
        if request.url.path.endswith("/chat/completions"):
            content = (
                '{"answer": "Alice secret project is Apollo [1].", "citations": [1]}'
            )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": content}}]},
            )
        return httpx.Response(404)

    return handler


@asynccontextmanager
async def api_client(settings: Settings, handler=None):
    upstream = httpx.AsyncClient(
        transport=httpx.MockTransport(handler or make_upstream_handler())
    )
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_http_client] = lambda: upstream
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        await upstream.aclose()


@pytest.mark.asyncio
async def test_health_is_public():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_ask_requires_api_key(tmp_path):
    async with api_client(make_settings(tmp_path)) as client:
        response = await client.post("/ask", json={"question": "Hello?"})

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_ask_rejects_empty_question(tmp_path):
    async with api_client(make_settings(tmp_path)) as client:
        response = await client.post(
            "/ask",
            json={"question": ""},
            headers={"X-API-Key": "key-alice"},
        )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_ask_maps_upstream_llm_runtime_error_to_503(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "secret.md").write_text("Alice secret project is Apollo.", encoding="utf-8")

    async def failing_llm(user_prompt: str, system_prompt: str, **kwargs) -> str:
        raise RuntimeError("LLM upstream unavailable")

    async with api_client(make_settings(tmp_path)) as client:
        ingest_res = await client.post(
            "/ingest",
            json={"folder": str(docs)},
            headers={"X-API-Key": "key-alice"},
        )
        assert ingest_res.status_code == 200

        monkeypatch.setattr(generate, "call_llm_async", failing_llm)
        response = await client.post(
            "/ask",
            json={"question": "What is Alice secret project?"},
            headers={"X-API-Key": "key-alice"},
        )

    assert response.status_code == 503
    body = response.json()
    assert "detail" in body
    assert "Traceback" not in body["detail"]


@pytest.mark.asyncio
async def test_multi_tenant_isolation_alice_vs_bob(tmp_path):
    docs = tmp_path / "alice_docs"
    docs.mkdir()
    (docs / "secret.md").write_text("Alice secret project is Apollo.", encoding="utf-8")

    async with api_client(make_settings(tmp_path)) as client:
        ingest_res = await client.post(
            "/ingest",
            json={"folder": str(docs)},
            headers={"X-API-Key": "key-alice"},
        )
        assert ingest_res.status_code == 200
        assert ingest_res.json()["chunks_ingested"] == 1

        alice_ask = await client.post(
            "/ask",
            json={"question": "What is Alice secret project?"},
            headers={"X-API-Key": "key-alice"},
        )
        assert alice_ask.status_code == 200
        alice_body = alice_ask.json()
        assert "Apollo" in alice_body["answer"]
        assert alice_body["citations"] == ["alice:secret.md#0"]
        assert alice_body["sources"] == [
            {
                "doc": "secret.md",
                "chunk_id": "alice:secret.md#0",
                "score": alice_body["sources"][0]["score"],
            }
        ]

        bob_ask = await client.post(
            "/ask",
            json={"question": "What is Alice secret project?"},
            headers={"X-API-Key": "key-bob"},
        )
        assert bob_ask.status_code == 200
        bob_body = bob_ask.json()
        assert bob_body["answer"] == "Not found in the provided sources."
        assert bob_body["citations"] == []
        assert bob_body["sources"] == []
