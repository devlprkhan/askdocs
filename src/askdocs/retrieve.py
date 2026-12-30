import re
import sqlite3
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx
import numpy as np

from askdocs.embed import EMBED_MODEL, embed_texts_async, embed_texts_with_client


def escape_fts_query(query: str) -> str:
    tokens = re.findall(r"\w+", query)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


def search_bm25(
    query: str,
    db_path: str | Path = "askdocs.db",
    top_k: int = 5,
    owner: str = "default",
) -> list[tuple[str, float]]:
    safe_query = escape_fts_query(query)
    if not safe_query:
        return []
    with sqlite3.connect(db_path) as conn:
        # In SQLite FTS5, bm25() returns negative numbers where more negative = better match
        rows = conn.execute(
            """
            SELECT id, -bm25(chunks_fts) AS score
            FROM chunks_fts
            WHERE chunks_fts MATCH ? AND owner = ?
            ORDER BY bm25(chunks_fts) ASC
            LIMIT ?
            """,
            (safe_query, owner, top_k),
        ).fetchall()
    return [(row[0], float(row[1])) for row in rows]


async def search_vector_async(
    query: str,
    db_path: str | Path = "askdocs.db",
    top_k: int = 5,
    embed_fn: Callable[[list[str]], Awaitable[list[np.ndarray]]] = embed_texts_async,
    embed_model: str = EMBED_MODEL,
    owner: str = "default",
    client: httpx.AsyncClient | None = None,
    embed_base_url: str | None = None,
) -> list[tuple[str, float]]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT e.chunk_id, e.model, e.vector
            FROM embeddings e
            JOIN chunks c ON e.chunk_id = c.id
            WHERE c.owner = ?
            """,
            (owner,),
        ).fetchall()

    if not rows:
        return []

    stored_models = {r[1] for r in rows}
    if stored_models != {embed_model}:
        raise RuntimeError(
            f"Embedding model mismatch: DB has {stored_models}, query used '{embed_model}'. Re-ingest required."
        )

    query_vectors = await embed_texts_with_client(
        embed_fn,
        [query],
        client=client,
        model=embed_model,
        base_url=embed_base_url,
    )
    q_vec = query_vectors[0].astype(np.float32)
    q_norm = np.linalg.norm(q_vec)
    if q_norm == 0:
        return []
    q_vec = q_vec / q_norm

    chunk_ids = []
    matrix = []
    for cid, _, blob in rows:
        vec = np.frombuffer(blob, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            chunk_ids.append(cid)
            matrix.append(vec / norm)

    if not matrix:
        return []

    scores = np.vstack(matrix) @ q_vec
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(chunk_ids[i], float(scores[i])) for i in top_indices]


async def search_hybrid_async(
    query: str,
    db_path: str | Path = "askdocs.db",
    top_k: int = 5,
    embed_fn: Callable[[list[str]], Awaitable[list[np.ndarray]]] = embed_texts_async,
    embed_model: str = EMBED_MODEL,
    rrf_k: int = 60,
    bm25_weight: float = 0.5,
    vector_weight: float = 0.5,
    owner: str = "default",
    client: httpx.AsyncClient | None = None,
    embed_base_url: str | None = None,
) -> list[tuple[str, float]]:
    # Fetch slightly deeper candidate lists before fusing
    candidates = max(top_k * 2, 10)
    bm25_hits = search_bm25(query, db_path=db_path, top_k=candidates, owner=owner)
    vec_hits = await search_vector_async(
        query,
        db_path=db_path,
        top_k=candidates,
        embed_fn=embed_fn,
        embed_model=embed_model,
        owner=owner,
        client=client,
        embed_base_url=embed_base_url,
    )

    rrf_scores: dict[str, float] = {}
    for rank, (cid, _) in enumerate(bm25_hits):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + bm25_weight / (rrf_k + rank + 1)
    for rank, (cid, _) in enumerate(vec_hits):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + vector_weight / (rrf_k + rank + 1)

    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]
