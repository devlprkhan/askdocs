from askdocs import generate
from askdocs.embed import fake_embed
from askdocs.ingest import ingest_folder


def test_answer_question_maps_and_filters_citations(tmp_path, monkeypatch):
    (tmp_path / "timeouts.md").write_text(
        "HTTPX defaults to a 5.0 second timeout for all network operations.",
        encoding="utf-8",
    )
    db_file = tmp_path / "test.db"
    ingest_folder(folder=tmp_path, db_path=db_file, embed_fn=fake_embed)

    # Simulate LLM citing valid [1] plus hallucinated [99]
    monkeypatch.setattr(
        generate,
        "call_llm",
        lambda user_prompt, system_prompt: (
            '{"answer": "The default timeout is 5.0 seconds [1].", "citations": [1, 99]}'
        ),
    )

    result = generate.answer_question(
        "What is the default timeout?", db_path=db_file, top_k=3, embed_fn=fake_embed
    )

    assert "5.0 seconds" in result.answer
    assert result.citations == ["timeouts.md#0"]
    assert 99 not in result.citations


def test_answer_question_not_found(tmp_path, monkeypatch):
    (tmp_path / "timeouts.md").write_text(
        "HTTPX defaults to a 5.0 second timeout.", encoding="utf-8"
    )
    db_file = tmp_path / "test.db"
    ingest_folder(folder=tmp_path, db_path=db_file, embed_fn=fake_embed)

    monkeypatch.setattr(
        generate,
        "call_llm",
        lambda user_prompt, system_prompt: (
            '{"answer": "Not found in the provided sources.", "citations": []}'
        ),
    )

    result = generate.answer_question(
        "How do I configure Kubernetes pods?",
        db_path=db_file,
        top_k=3,
        embed_fn=fake_embed,
    )

    assert result.answer == "Not found in the provided sources."
    assert result.citations == []
