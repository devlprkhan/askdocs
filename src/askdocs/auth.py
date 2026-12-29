import os

from dotenv import load_dotenv
from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

load_dotenv()

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def load_api_keys() -> dict[str, str]:
    raw = os.getenv("API_KEYS", "")
    mapping: dict[str, str] = {}
    for pair in raw.split(","):
        if ":" in pair:
            key, owner = pair.strip().split(":", 1)
            if key and owner:
                mapping[key] = owner
    return mapping


def get_current_owner(api_key: str | None = Security(api_key_header)) -> str:
    keys = load_api_keys()
    if not api_key or api_key not in keys:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header",
        )
    return keys[api_key]
