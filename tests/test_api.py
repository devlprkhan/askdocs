from fastapi.testclient import TestClient

from askdocs import api, generate, ingest
from askdocs.api import create_app
from askdocs.embed import fake_embed_async


def test_health_is_public():
    client = TestClient(create_app())
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_requires_valid_api_key(monkeypatch):
    monkeypatch.setenv("API_KEYS", "key-alice:alice,key-bob:bob")
    client = TestClient(create_app())

    # 1. Missing header -> 401
    res_missing = client.post("/ask", json={"question": "Hello?"})
    assert res_missing.status_code == 401

    # 2. Wrong key -> 401
    res_wrong = client.post(
        "/ask",
        json={"question": "Hello?"},
        headers={"X-API-Key": "wrong-key"},
    )
    assert res_wrong.status_code == 401


def test_multi_tenant_isolation_alice_vs_bob(tmp_path, monkeypatch):
    # Setup temp database, API keys, and fake embedder + LLM
    db_file = tmp_path / "tenant.db"
    monkeypatch.setattr(api, "DB_PATH", str(db_file))
    monkeypatch.setenv("API_KEYS", "key-alice:alice,key-bob:bob")

    # Inject fake embedder through the API layer so no Ollama server is needed
    async def fake_ingest(folder: str, db_path: str, owner: str) -> int:
        return await ingest.ingest_folder_async(
            folder=folder,
            db_path=db_path,
            owner=owner,
            embed_fn=fake_embed_async,
        )

    async def fake_answer(
        question: str, db_path: str, top_k: int, owner: str
    ) -> generate.AskResult:
        return await generate.answer_question_async(
            question=question,
            db_path=db_path,
            top_k=top_k,
            owner=owner,
            embed_fn=fake_embed_async,
        )

    monkeypatch.setattr(api, "ingest_folder_async", fake_ingest)
    monkeypatch.setattr(api, "answer_question_async", fake_answer)

    async def fake_llm(user_prompt: str, system_prompt: str, **kwargs) -> str:
        return '{"answer": "Alice secret project is Apollo [1].", "citations": [1]}'

    monkeypatch.setattr(generate, "call_llm_async", fake_llm)

    # Create a secret doc for Alice
    alice_docs = tmp_path / "alice_docs"
    alice_docs.mkdir()
    (alice_docs / "secret.md").write_text(
        "Alice secret project is Apollo.", encoding="utf-8"
    )

    client = TestClient(create_app())

    # 1. Alice ingests her folder
    ingest_res = client.post(
        "/ingest",
        json={"folder": str(alice_docs)},
        headers={"X-API-Key": "key-alice"},
    )
    assert ingest_res.status_code == 200
    assert ingest_res.json()["chunks_ingested"] == 1

    # 2. Alice asks -> finds her chunk
    alice_ask = client.post(
        "/ask",
        json={"question": "What is Alice secret project?"},
        headers={"X-API-Key": "key-alice"},
    )
    assert alice_ask.status_code == 200
    assert "Apollo" in alice_ask.json()["answer"]
    assert alice_ask.json()["citations"] == ["alice:secret.md#0"]

    # 3. Bob asks the exact same question -> gets 0 chunks ("Not found")
    bob_ask = client.post(
        "/ask",
        json={"question": "What is Alice secret project?"},
        headers={"X-API-Key": "key-bob"},
    )
    assert bob_ask.status_code == 200
    assert bob_ask.json()["answer"] == "Not found in the provided sources."
    assert bob_ask.json()["citations"] == []
