import sqlite3
from collections.abc import Awaitable, Callable
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from askdocs.embed import EMBED_MODEL, embed_texts_async
from askdocs.llm import call_llm_async, clean_json
from askdocs.retrieve import search_hybrid_async

SYSTEM_PROMPT = (
    "You are a strict documentation assistant. Answer the user's question ONLY using "
    "the numbered sources provided below. Cite your claims using the source numbers "
    "in brackets like [1] or. If the sources do not contain the answer, respond "
    'with "Not found in the provided sources." and an empty citations list. '
    "Return ONLY a JSON object with keys: "
    '"answer" (string) and "citations" (list of integer source numbers). No markdown.'
)


class LLMGeneration(BaseModel):
    answer: str
    citations: list[int]


class AskResult(BaseModel):
    question: str
    answer: str
    citations: list[str]
    retrieved_ids: list[str]


def fetch_chunks(
    chunk_ids: list[str], db_path: str | Path = "askdocs.db"
) -> dict[str, str]:

    if not chunk_ids:
        return {}

    placeholders = ",".join("?" for _ in chunk_ids)

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            f"SELECT id, text FROM chunks WHERE id IN ({placeholders})",
            chunk_ids,
        ).fetchall()

    return {row[0]: row[1] for row in rows}


async def answer_question_async(
    question: str,
    db_path: str | Path = "askdocs.db",
    top_k: int = 5,
    embed_fn: Callable[[list[str]], Awaitable[list[np.ndarray]]] = embed_texts_async,
    embed_model: str = EMBED_MODEL,
    owner: str = "default",
) -> AskResult:

    hits = await search_hybrid_async(
        question,
        db_path=db_path,
        top_k=top_k,
        embed_fn=embed_fn,
        embed_model=embed_model,
        owner=owner,
    )

    retrieved_ids = [cid for cid, _ in hits]

    if not retrieved_ids:
        return AskResult(
            question=question,
            answer="Not found in the provided sources.",
            citations=[],
            retrieved_ids=[],
        )

    chunk_map = fetch_chunks(retrieved_ids, db_path=db_path)

    # Number each retrieved source [1]..[k] so the LLM can cite cleanly
    index_to_id: dict[int, str] = {}
    context_blocks = []
    for idx, cid in enumerate(retrieved_ids, start=1):
        if cid in chunk_map:
            index_to_id[idx] = cid
            context_blocks.append(f"[{idx}] (source: {cid})\n{chunk_map[cid]}")

    user_prompt = (
        "Sources:\n\n"
        + "\n\n---\n\n".join(context_blocks)
        + f"\n\nQuestion: {question}"
    )

    raw = await call_llm_async(user_prompt=user_prompt, system_prompt=SYSTEM_PROMPT)
    parsed = LLMGeneration.model_validate_json(clean_json(raw))

    # Reject any citation ID that was not in the retrieved set
    valid_citations: list[str] = []
    for num in parsed.citations:
        if num in index_to_id:
            cid = index_to_id[num]
            if cid not in valid_citations:
                valid_citations.append(cid)

    return AskResult(
        question=question,
        answer=parsed.answer,
        citations=valid_citations,
        retrieved_ids=retrieved_ids,
    )
