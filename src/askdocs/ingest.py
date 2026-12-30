import asyncio
import sqlite3
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx
import numpy as np

from askdocs.embed import EMBED_MODEL, embed_texts_async, embed_texts_with_client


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
            owner TEXT NOT NULL DEFAULT 'default',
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
            owner UNINDEXED,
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


async def ingest_folder_async(
    folder: str | Path = "docs",
    db_path: str | Path = "askdocs.db",
    embed_fn: Callable[[list[str]], Awaitable[list[np.ndarray]]] = embed_texts_async,
    embed_model: str = EMBED_MODEL,
    owner: str = "default",
    client: httpx.AsyncClient | None = None,
    embed_base_url: str | None = None,
) -> int:
    docs = load_docs(folder)
    prepared: list[tuple[str, list[str]]] = []
    for doc, text in docs:
        doc_chunks = chunk_text(text)
        if doc_chunks:
            prepared.append((doc, doc_chunks))

    async def _embed(chunks: list[str]) -> list[np.ndarray]:
        return await embed_texts_with_client(
            embed_fn,
            chunks,
            client=client,
            model=embed_model,
            base_url=embed_base_url,
        )

    # Embed all documents concurrently (capped by EMBED_SEMAPHORE inside embed_texts_async)
    all_vectors = await asyncio.gather(*(_embed(chunks) for _, chunks in prepared))

    total = 0
    with sqlite3.connect(db_path) as conn:
        init_db(conn)
        for (doc, doc_chunks), vectors in zip(prepared, all_vectors, strict=True):
            # 1. Delete only this owner's old chunks for this doc
            old_ids = [
                r[0]
                for r in conn.execute(
                    "SELECT id FROM chunks WHERE doc = ? AND owner = ?", (doc, owner)
                ).fetchall()
            ]
            for cid in old_ids:
                conn.execute("DELETE FROM chunks_fts WHERE id = ?", (cid,))
                conn.execute("DELETE FROM embeddings WHERE chunk_id = ?", (cid,))
            conn.execute("DELETE FROM chunks WHERE doc = ? AND owner = ?", (doc, owner))

            # 2. Insert with owner-scoped ID so Alice and Bob can both have "notes.md"
            for position, (chunk, vec) in enumerate(
                zip(doc_chunks, vectors, strict=True)
            ):
                chunk_id = f"{owner}:{doc}#{position}"
                conn.execute(
                    "INSERT INTO chunks (id, owner, doc, position, text) VALUES (?, ?, ?, ?, ?)",
                    (chunk_id, owner, doc, position, chunk),
                )
                conn.execute(
                    "INSERT INTO chunks_fts (id, owner, text) VALUES (?, ?, ?)",
                    (chunk_id, owner, chunk),
                )
                conn.execute(
                    "INSERT INTO embeddings (chunk_id, model, vector) VALUES (?, ?, ?)",
                    (chunk_id, embed_model, vec.astype(np.float32).tobytes()),
                )
                total += 1
    return total
