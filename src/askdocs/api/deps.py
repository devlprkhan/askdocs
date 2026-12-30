from typing import Annotated

import httpx
from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from askdocs.api.config import Settings, get_settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_http_client(request: Request) -> httpx.AsyncClient:
    client = getattr(request.app.state, "http_client", None)
    if client is None or getattr(client, "is_closed", False):
        # ASGITransport tests do not run the lifespan; fall back to a lazy client.
        client = httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=10.0))
        request.app.state.http_client = client
    return client


def explicit_setting(settings: Settings, field: str) -> str | None:
    """Return a settings value only when it was explicitly configured."""
    value = getattr(settings, field, None)
    if not value:
        return None
    fields_set = getattr(settings, "model_fields_set", None)
    if fields_set is None or field in fields_set:
        return value
    return None


def parse_api_keys(raw: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for pair in raw.split(","):
        if ":" in pair:
            key, owner = pair.strip().split(":", 1)
            if key and owner:
                mapping[key] = owner
    return mapping


def get_current_owner(
    api_key: Annotated[str | None, Security(api_key_header)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> str:
    keys = parse_api_keys(settings.api_keys)
    if not api_key or api_key not in keys:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header",
        )
    return keys[api_key]
