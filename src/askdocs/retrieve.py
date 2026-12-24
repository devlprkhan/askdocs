import re
import sqlite3
from collections.abc import Callable
from pathlib import Path

import numpy as np

from askdocs.embed import EMBED_MODEL, embed_texts


def escape_fts_query(query: str) -> str:
    tokens = re.findall(r"\w+", query)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


def search_bm25(
    query: str, db_path: str | Path = "askdocs.db", top_k: int = 5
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
            WHERE chunks_fts MATCH ?
            ORDER BY bm25(chunks_fts) ASC
            LIMIT ?
            """,
            (safe_query, top_k),
        ).fetchall()
    return [(row[0], float(row[1])) for row in rows]


def search_vector(
    query: str,
    db_path: str | Path = "askdocs.db",
    top_k: int = 5,
    embed_fn: Callable[[list[str]], list[np.ndarray]] = embed_texts,
    embed_model: str = EMBED_MODEL,
) -> list[tuple[str, float]]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT chunk_id, model, vector FROM embeddings").fetchall()
    if not rows:
        return []

    stored_models = {r[1] for r in rows}
    if stored_models != {embed_model}:
        raise RuntimeError(
            f"Embedding model mismatch: DB has {stored_models}, query used '{embed_model}'. Re-ingest required."
        )

    q_vec = embed_fn([query])[0].astype(np.float32)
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


def search_hybrid(
    query: str,
    db_path: str | Path = "askdocs.db",
    top_k: int = 5,
    embed_fn: Callable[[list[str]], list[np.ndarray]] = embed_texts,
    embed_model: str = EMBED_MODEL,
    rrf_k: int = 60,
    bm25_weight: float = 0.5,
    vector_weight: float = 0.5,
) -> list[tuple[str, float]]:
    # Fetch slightly deeper candidate lists before fusing
    candidates = max(top_k * 2, 10)
    bm25_hits = search_bm25(query, db_path=db_path, top_k=candidates)
    vec_hits = search_vector(
        query,
        db_path=db_path,
        top_k=candidates,
        embed_fn=embed_fn,
        embed_model=embed_model,
    )

    rrf_scores: dict[str, float] = {}
    for rank, (cid, _) in enumerate(bm25_hits):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + bm25_weight / (rrf_k + rank + 1)
    for rank, (cid, _) in enumerate(vec_hits):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + vector_weight / (rrf_k + rank + 1)

    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]
