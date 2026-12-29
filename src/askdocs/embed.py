import asyncio
import hashlib
import os

import httpx
import numpy as np
from dotenv import load_dotenv

load_dotenv()

EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", "http://localhost:11434/v1")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
EMBED_SEMAPHORE = asyncio.Semaphore(2)


async def embed_texts_async(
    texts: list[str],
    model: str = EMBED_MODEL,
    base_url: str = EMBED_BASE_URL,
    client: httpx.AsyncClient | None = None,
) -> list[np.ndarray]:

    if not texts:
        return []

    owns_client = client is None
    if owns_client:
        client = httpx.AsyncClient(timeout=180)

    try:
        async with EMBED_SEMAPHORE:
            response = await client.post(
                f"{base_url}/embeddings", json={"model": model, "input": texts}
            )
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda item: item["index"])
        return [np.array(item["embedding"], dtype=np.float32) for item in data]
    finally:
        if owns_client:
            await client.aclose()


async def fake_embed_async(texts: list[str], dim: int = 32) -> list[np.ndarray]:
    return fake_embed(texts, dim=dim)


def fake_embed(texts: list[str], dim: int = 32) -> list[np.ndarray]:
    """Deterministic bag-of-words hash embedder for fast offline tests."""
    vectors = []

    for text in texts:
        vec = np.zeros(dim, dtype=np.float32)

        for token in text.lower().split():
            h = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16)
            vec[h % dim] += 1.0

        norm = np.linalg.norm(vec)

        if norm > 0:
            vec = vec / norm

        vectors.append(vec)

    return vectors
