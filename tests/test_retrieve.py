import pytest

from askdocs.embed import fake_embed
from askdocs.ingest import ingest_folder
from askdocs.retrieve import (
    escape_fts_query,
    search_bm25,
    search_hybrid,
    search_vector,
)


def test_escape_fts_query():
    # Hyphens, quotes, and question marks must not break FTS5 syntax
    escaped = escape_fts_query('How does "http-2" & SSL/TLS work?')
    assert escaped == '"How" OR "does" OR "http" OR "2" OR "SSL" OR "TLS" OR "work"'
    assert escape_fts_query("???") == ""


def test_retrieval_modes_and_hybrid(tmp_path):
    (tmp_path / "timeouts.md").write_text(
        "HTTPX enforces strict timeouts by default. You can pass Timeout(10.0) to clients.",
        encoding="utf-8",
    )
    (tmp_path / "proxies.md").write_text(
        "Configure HTTP and SOCKS proxies using the proxy parameter.",
        encoding="utf-8",
    )

    db_file = tmp_path / "test.db"
    ingest_folder(folder=tmp_path, db_path=db_file, embed_fn=fake_embed)

    # Punctuation-heavy query shouldn't crash BM25
    bm25_hits = search_bm25("strict timeouts?! -default", db_path=db_file, top_k=2)
    assert bm25_hits[0][0] == "timeouts.md#0"

    vec_hits = search_vector(
        "strict timeouts", db_path=db_file, top_k=2, embed_fn=fake_embed
    )
    assert vec_hits[0][0] == "timeouts.md#0"

    hybrid_hits = search_hybrid(
        "strict timeouts", db_path=db_file, top_k=2, embed_fn=fake_embed
    )
    assert hybrid_hits[0][0] == "timeouts.md#0"


def test_vector_model_mismatch_raises(tmp_path):
    (tmp_path / "doc.md").write_text("Sample text for embedding.", encoding="utf-8")
    db_file = tmp_path / "test.db"
    ingest_folder(
        folder=tmp_path, db_path=db_file, embed_fn=fake_embed, embed_model="model-a"
    )

    with pytest.raises(RuntimeError, match="Embedding model mismatch"):
        search_vector(
            "Sample", db_path=db_file, embed_fn=fake_embed, embed_model="model-b"
        )
