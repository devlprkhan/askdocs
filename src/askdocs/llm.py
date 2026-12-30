import asyncio
import json
import os
import random

import httpx
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("BASE_URL", "https://openrouter.ai")
API_KEY = os.getenv("API_KEY", "")
MODEL = os.getenv("MODEL", "nvidia/nemotron-3.5-lightning:free")

# Global semaphore to cap concurrent LLM calls across the service
LLM_SEMAPHORE = asyncio.Semaphore(5)


def clean_json(raw: str) -> str:
    start = raw.find("{")
    if start == -1:
        return raw.strip()
    try:
        obj, _ = json.JSONDecoder().raw_decode(raw, start)
        return json.dumps(obj)
    except json.JSONDecodeError:
        end = raw.rfind("}")
        if end == -1 or end < start:
            return raw.strip()
        return raw[start : end + 1]


async def call_llm_async(
    user_prompt: str,
    system_prompt: str,
    max_retries: int = 3,
    client: httpx.AsyncClient | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    effective_base_url = base_url if base_url is not None else BASE_URL
    effective_api_key = api_key if api_key is not None else API_KEY
    effective_model = model if model is not None else MODEL

    if not effective_api_key:
        raise RuntimeError("API_KEY is not set")

    owns_client = client is None
    if owns_client:
        client = httpx.AsyncClient(timeout=60)

    try:
        async with LLM_SEMAPHORE:
            for attempt in range(max_retries):
                try:
                    response = await client.post(
                        url=f"{effective_base_url.rstrip('/')}/chat/completions",
                        headers={"Authorization": f"Bearer {effective_api_key}"},
                        json={
                            "model": effective_model,
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt},
                            ],
                        },
                    )
                    response.raise_for_status()
                    content = response.json()["choices"][0]["message"]["content"]

                    if not content or not content.strip():
                        raise RuntimeError(
                            "LLM returned empty content (token budget may be exhausted)"
                        )
                    return content

                except httpx.HTTPStatusError as e:
                    status = e.response.status_code
                    if (status == 429 or status >= 500) and attempt < max_retries - 1:
                        retry_after = e.response.headers.get("Retry-After")
                        wait = (
                            float(retry_after)
                            if retry_after
                            else (2**attempt) + random.uniform(0, 0.5)
                        )
                        await asyncio.sleep(wait)
                        continue
                    raise RuntimeError(
                        f"API error: {status} - {e.response.text}"
                    ) from e

                except httpx.RequestError as e:
                    if attempt < max_retries - 1:
                        await asyncio.sleep((2**attempt) + random.uniform(0, 0.5))
                        continue
                    raise RuntimeError(f"Request error: {e}") from e

        raise RuntimeError("Max retries exceeded")
    finally:
        if owns_client:
            await client.aclose()
