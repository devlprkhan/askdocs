import sqlite3
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx
import numpy as np
from pydantic import BaseModel, Field

from askdocs.embed import EMBED_MODEL, embed_texts_async
from askdocs.llm import call_llm_async, clean_json
from askdocs.retrieve import (
    search_bm25,
    search_hybrid_async,
    search_vector_async,
)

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


class SourceInfo(BaseModel):
    doc: str
    chunk_id: str
    score: float


class AskResult(BaseModel):
    question: str
    answer: str
    citations: list[str]
    retrieved_ids: list[str]
    sources: list[SourceInfo] = Field(default_factory=list)


def fetch_chunk_records(
    chunk_ids: list[str], db_path: str | Path = "askdocs.db"
) -> dict[str, tuple[str, str]]:
    if not chunk_ids:
        return {}

    placeholders = ",".join("?" for _ in chunk_ids)

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            f"SELECT id, doc, text FROM chunks WHERE id IN ({placeholders})",
            chunk_ids,
        ).fetchall()

    return {row[0]: (row[1], row[2]) for row in rows}


def fetch_chunks(
    chunk_ids: list[str], db_path: str | Path = "askdocs.db"
) -> dict[str, str]:
    records = fetch_chunk_records(chunk_ids, db_path=db_path)
    return {chunk_id: text for chunk_id, (_, text) in records.items()}


async def answer_question_async(
    question: str,
    db_path: str | Path = "askdocs.db",
    top_k: int = 5,
    embed_fn: Callable[[list[str]], Awaitable[list[np.ndarray]]] = embed_texts_async,
    embed_model: str = EMBED_MODEL,
    owner: str = "default",
    mode: str = "hybrid",
    client: httpx.AsyncClient | None = None,
    embed_base_url: str | None = None,
    llm_base_url: str | None = None,
    llm_api_key: str | None = None,
    llm_model: str | None = None,
) -> AskResult:
    mode_value = str(getattr(mode, "value", mode)).lower()
    if mode_value == "bm25":
        hits = search_bm25(question, db_path=db_path, top_k=top_k, owner=owner)
    elif mode_value == "vector":
        hits = await search_vector_async(
            question,
            db_path=db_path,
            top_k=top_k,
            embed_fn=embed_fn,
            embed_model=embed_model,
            owner=owner,
            client=client,
            embed_base_url=embed_base_url,
        )
    elif mode_value == "hybrid":
        hits = await search_hybrid_async(
            question,
            db_path=db_path,
            top_k=top_k,
            embed_fn=embed_fn,
            embed_model=embed_model,
            owner=owner,
            client=client,
            embed_base_url=embed_base_url,
        )
    else:
        raise ValueError(f"Unsupported search mode: {mode_value}")

    retrieved_ids = [cid for cid, _ in hits]

    if not retrieved_ids:
        return AskResult(
            question=question,
            answer="Not found in the provided sources.",
            citations=[],
            retrieved_ids=[],
            sources=[],
        )

    records = fetch_chunk_records(retrieved_ids, db_path=db_path)
    scores = dict(hits)

    # Number each retrieved source [1]..[k] so the LLM can cite cleanly
    index_to_id: dict[int, str] = {}
    context_blocks = []
    sources: list[SourceInfo] = []
    for idx, cid in enumerate(retrieved_ids, start=1):
        record = records.get(cid)
        if record is None:
            continue
        doc, text = record
        index_to_id[idx] = cid
        context_blocks.append(f"[{idx}] (source: {cid})\n{text}")
        sources.append(SourceInfo(doc=doc, chunk_id=cid, score=scores.get(cid, 0.0)))

    user_prompt = (
        "Sources:\n\n"
        + "\n\n---\n\n".join(context_blocks)
        + f"\n\nQuestion: {question}"
    )

    llm_kwargs: dict[str, str] = {}
    if llm_base_url is not None:
        llm_kwargs["base_url"] = llm_base_url
    if llm_api_key is not None:
        llm_kwargs["api_key"] = llm_api_key
    if llm_model is not None:
        llm_kwargs["model"] = llm_model

    raw = await call_llm_async(
        user_prompt=user_prompt,
        system_prompt=SYSTEM_PROMPT,
        client=client,
        **llm_kwargs,
    )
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
        sources=sources,
    )
