from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, HTTPException

from askdocs.api.config import Settings
from askdocs.api.deps import (
    explicit_setting,
    get_current_owner,
    get_http_client,
    get_settings,
)
from askdocs.api.schemas import AskRequest, AskResponse, Source
from askdocs.embed import EMBED_MODEL
from askdocs.generate import answer_question_async

router = APIRouter()


@router.post("/ask", response_model=AskResponse)
async def ask_endpoint(
    payload: AskRequest,
    owner: Annotated[str, Depends(get_current_owner)],
    settings: Annotated[Settings, Depends(get_settings)],
    client: Annotated[httpx.AsyncClient, Depends(get_http_client)],
) -> AskResponse:
    """Ask a question and return the answer with citations and sources."""
    try:
        result = await answer_question_async(
            question=payload.question,
            db_path=settings.db_path,
            top_k=payload.k,
            mode=payload.mode.value,
            owner=owner,
            client=client,
            embed_model=explicit_setting(settings, "embed_model") or EMBED_MODEL,
            embed_base_url=explicit_setting(settings, "embed_base_url"),
            llm_base_url=explicit_setting(settings, "base_url"),
            llm_api_key=explicit_setting(settings, "api_key"),
            llm_model=explicit_setting(settings, "model"),
        )
    except (RuntimeError, httpx.HTTPError, TimeoutError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Upstream service error: {exc}",
        ) from exc

    return AskResponse(
        question=result.question,
        answer=result.answer,
        citations=result.citations,
        sources=[
            Source(doc=source.doc, chunk_id=source.chunk_id, score=source.score)
            for source in result.sources
        ],
    )
