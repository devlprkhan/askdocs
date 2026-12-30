from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, HTTPException

from askdocs.agent import DocAgent
from askdocs.api.config import Settings
from askdocs.api.deps import (
    explicit_setting,
    get_current_owner,
    get_http_client,
    get_settings,
)
from askdocs.api.schemas import AgentRequest, AgentResponse

router = APIRouter()
AGENTS: dict[tuple[str, str, str], DocAgent] = {}


@router.post("/agent", response_model=AgentResponse)
async def agent_endpoint(
    payload: AgentRequest,
    owner: Annotated[str, Depends(get_current_owner)],
    settings: Annotated[Settings, Depends(get_settings)],
    client: Annotated[httpx.AsyncClient, Depends(get_http_client)],
) -> AgentResponse:
    key = (settings.db_path, owner, payload.session_id)
    if key not in AGENTS:
        AGENTS[key] = DocAgent(db_path=settings.db_path, owner=owner)

    llm_options: dict[str, str] = {}
    if value := explicit_setting(settings, "base_url"):
        llm_options["base_url"] = value
    if value := explicit_setting(settings, "api_key"):
        llm_options["api_key"] = value
    if value := explicit_setting(settings, "model"):
        llm_options["model"] = value

    try:
        answer = await AGENTS[key].chat(
            payload.message, client=client, llm_options=llm_options
        )
    except (RuntimeError, httpx.HTTPError, TimeoutError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Upstream service error: {exc}",
        ) from exc
    return AgentResponse(answer=answer, session_id=payload.session_id)
