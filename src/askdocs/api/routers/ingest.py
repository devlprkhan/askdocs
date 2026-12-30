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
from askdocs.api.schemas import IngestRequest, IngestResponse
from askdocs.embed import EMBED_MODEL
from askdocs.ingest import ingest_folder_async

router = APIRouter()


@router.post("/ingest", response_model=IngestResponse)
async def ingest_endpoint(
    payload: IngestRequest,
    owner: Annotated[str, Depends(get_current_owner)],
    settings: Annotated[Settings, Depends(get_settings)],
    client: Annotated[httpx.AsyncClient, Depends(get_http_client)],
) -> IngestResponse:
    """Ingest documents from a folder into the authenticated owner's database."""
    try:
        count = await ingest_folder_async(
            folder=payload.folder,
            db_path=settings.db_path,
            owner=owner,
            client=client,
            embed_model=explicit_setting(settings, "embed_model") or EMBED_MODEL,
            embed_base_url=explicit_setting(settings, "embed_base_url"),
        )
    except (RuntimeError, httpx.HTTPError, TimeoutError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Upstream service error: {exc}",
        ) from exc
    return IngestResponse(chunks_ingested=count, folder=payload.folder)
