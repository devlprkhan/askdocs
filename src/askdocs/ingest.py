import sqlite3
from collections.abc import Callable
from pathlib import Path

import numpy as np

from askdocs.embed import EMBED_MODEL, embed_texts


def load_docs(folder: str | Path) -> list[tuple[str, str]]:
    root = Path(folder)
    docs = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".md", ".txt"}:
            text = p.read_text(encoding="utf-8")
            if text.strip():
                docs.append((str(p.relative_to(root)), text))
    return docs


def chunk_text(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""
    for p in paragraphs:
        if len(p) > size:
            if current:
                chunks.append(current)
                current = ""
            for i in range(0, len(p), size - overlap):
                chunks.append(p[i : i + size])
        elif not current:
            current = p
        elif len(current) + 2 + len(p) <= size:
            current = f"{current}\n\n{p}"
        else:
            chunks.append(current)
            current = f"{current[-overlap:]}\n\n{p}"
    if current.strip():
        chunks.append(current)
    return chunks


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY,
            doc TEXT NOT NULL,
            position INTEGER NOT NULL,
            text TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            id UNINDEXED,
            text
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS embeddings (
            chunk_id TEXT PRIMARY KEY,
            model TEXT NOT NULL,
            vector BLOB NOT NULL
        )
        """
    )


def ingest_folder(
    folder: str | Path = "docs",
    db_path: str | Path = "askdocs.db",
    embed_fn: Callable[[list[str]], list[np.ndarray]] = embed_texts,
    embed_model: str = EMBED_MODEL,
) -> int:
    total = 0
    with sqlite3.connect(db_path) as conn:
        init_db(conn)
        for doc, text in load_docs(folder):
            old_ids = [
                r[0]
                for r in conn.execute(
                    "SELECT id FROM chunks WHERE doc = ?", (doc,)
                ).fetchall()
            ]
            for cid in old_ids:
                conn.execute("DELETE FROM chunks_fts WHERE id = ?", (cid,))
                conn.execute("DELETE FROM embeddings WHERE chunk_id = ?", (cid,))
            conn.execute("DELETE FROM chunks WHERE doc = ?", (doc,))

            doc_chunks = chunk_text(text)
            if not doc_chunks:
                continue
            vectors = embed_fn(doc_chunks)

            for position, (chunk, vec) in enumerate(
                zip(doc_chunks, vectors, strict=True)
            ):
                chunk_id = f"{doc}#{position}"
                conn.execute(
                    "INSERT INTO chunks (id, doc, position, text) VALUES (?, ?, ?, ?)",
                    (chunk_id, doc, position, chunk),
                )
                conn.execute(
                    "INSERT INTO chunks_fts (id, text) VALUES (?, ?)",
                    (chunk_id, chunk),
                )
                conn.execute(
                    "INSERT INTO embeddings (chunk_id, model, vector) VALUES (?, ?, ?)",
                    (chunk_id, embed_model, vec.astype(np.float32).tobytes()),
                )
                total += 1
    return total
