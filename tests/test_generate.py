import asyncio

from askdocs import generate
from askdocs.embed import fake_embed_async
from askdocs.ingest import ingest_folder_async


def test_answer_question_maps_and_filters_citations(tmp_path, monkeypatch):
    (tmp_path / "timeouts.md").write_text(
        "HTTPX defaults to a 5.0 second timeout for all network operations.",
        encoding="utf-8",
    )
    db_file = tmp_path / "test.db"
    asyncio.run(
        ingest_folder_async(folder=tmp_path, db_path=db_file, embed_fn=fake_embed_async)
    )

    # Simulate LLM citing valid [1] plus hallucinated [99]
    async def fake_llm(user_prompt: str, system_prompt: str, **kwargs) -> str:
        return '{"answer": "The default timeout is 5.0 seconds [1].", "citations": [1, 99]}'

    monkeypatch.setattr(generate, "call_llm_async", fake_llm)

    result = asyncio.run(
        generate.answer_question_async(
            "What is the default timeout?",
            db_path=db_file,
            top_k=3,
            embed_fn=fake_embed_async,
        )
    )

    assert "5.0 seconds" in result.answer
    assert result.citations == ["default:timeouts.md#0"]
    assert 99 not in result.citations


def test_answer_question_not_found(tmp_path, monkeypatch):
    (tmp_path / "timeouts.md").write_text(
        "HTTPX defaults to a 5.0 second timeout.", encoding="utf-8"
    )
    db_file = tmp_path / "test.db"
    asyncio.run(
        ingest_folder_async(folder=tmp_path, db_path=db_file, embed_fn=fake_embed_async)
    )

    async def fake_llm(user_prompt: str, system_prompt: str, **kwargs) -> str:
        return '{"answer": "Not found in the provided sources.", "citations": []}'

    monkeypatch.setattr(generate, "call_llm_async", fake_llm)

    result = asyncio.run(
        generate.answer_question_async(
            "How do I configure Kubernetes pods?",
            db_path=db_file,
            top_k=3,
            embed_fn=fake_embed_async,
        )
    )

    assert result.answer == "Not found in the provided sources."
    assert result.citations == []
