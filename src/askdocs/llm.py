import os
import random
import time

import httpx
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("BASE_URL", "https://openrouter.ai/api/v1")
API_KEY = os.getenv("API_KEY", "")
MODEL = os.getenv("MODEL", "nvidia/nemotron-3.5-lightning:free")


def clean_json(raw: str) -> str:
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end < start:
        return raw.strip()
    return raw[start : end + 1]


def call_llm(user_prompt: str, system_prompt: str, max_retries: int = 3) -> str:
    if not API_KEY:
        raise RuntimeError("API_KEY is not set")

    for attempt in range(max_retries):
        try:
            response = httpx.post(
                url=f"{BASE_URL}/chat/completions",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json={
                    "model": MODEL,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                timeout=60,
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
                time.sleep(wait)
                continue
            raise RuntimeError(f"API error: {status} - {e.response.text}") from e

        except httpx.RequestError as e:
            if attempt < max_retries - 1:
                time.sleep(2**attempt)
                continue
            raise RuntimeError(f"Request error: {e}") from e

    raise RuntimeError("Max retries exceeded")
