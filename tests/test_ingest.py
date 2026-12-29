import asyncio
import sqlite3

from askdocs.embed import fake_embed_async
from askdocs.ingest import chunk_text, ingest_folder_async


def test_chunk_sizes_and_no_empty():
    # Create ~3,000 chars across 15 paragraphs
    text = "\n\n".join([f"Paragraph {i} " + ("word" * 35) for i in range(15)])
    chunks = chunk_text(text, size=500, overlap=50)

    assert len(chunks) > 1
    for c in chunks:
        assert len(c.strip()) > 0
        assert len(c) <= 500


def test_chunk_overlap_present():
    # Two 250-char paragraphs with size=350 forces a split after paragraph 1
    p1 = "A" * 250
    p2 = "B" * 250
    chunks = chunk_text(f"{p1}\n\n{p2}", size=350, overlap=50)

    assert len(chunks) == 2
    # The last 50 chars of chunk 0 must appear at the start of chunk 1
    assert chunks[1].startswith(chunks[0][-50:])


def test_ingest_folder_sqlite(tmp_path):
    # tmp_path is a temporary directory pytest creates and cleans up automatically
    doc_file = tmp_path / "sample.md"
    doc_file.write_text("First paragraph.\n\nSecond paragraph.", encoding="utf-8")

    db_file = tmp_path / "test.db"
    count = asyncio.run(
        ingest_folder_async(folder=tmp_path, db_path=db_file, embed_fn=fake_embed_async)
    )

    assert count == 1
    with sqlite3.connect(db_file) as conn:
        rows = conn.execute("SELECT id, doc, position, text FROM chunks").fetchall()

    assert len(rows) == 1
    assert rows[0][0] == "default:sample.md#0"
    assert rows[0][1] == "sample.md"
    assert rows[0][2] == 0
    assert "First paragraph." in rows[0][3]
