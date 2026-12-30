from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from askdocs import __version__
from askdocs.api.config import get_settings
from askdocs.api.routers import agent, ask, health, ingest


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    app.state.http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(180.0, connect=10.0)
    )
    try:
        yield
    finally:
        await app.state.http_client.aclose()


def create_app() -> FastAPI:
    get_settings.cache_clear()
    app = FastAPI(title="askdocs API", version=__version__, lifespan=lifespan)
    app.include_router(health.router)
    app.include_router(ask.router)
    app.include_router(ingest.router)
    app.include_router(agent.router)
    return app


app = create_app()
