import os

from fastapi import APIRouter, Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from askdocs.agent import DocAgent
from askdocs.auth import get_current_owner
from askdocs.generate import AskResult, answer_question_async
from askdocs.ingest import ingest_folder_async

DB_PATH = os.getenv("DB_PATH", "askdocs.db")

router = APIRouter()
AGENTS: dict[tuple[str, str], DocAgent] = {}


class HealthResponse(BaseModel):
    status: str = Field(..., description="Health status of the API")


class IngestRequest(BaseModel):
    folder: str = Field(default="docs", description="Folder path to ingest")


class IngestResponse(BaseModel):
    chunks_ingested: int = Field(
        ..., description="Number of chunks ingested into the database"
    )
    folder: str = Field(..., description="Folder path that was ingested")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question to ask")
    top_k: int = Field(
        default=5, ge=1, le=20, description="Number of top results to return"
    )


class AgentRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(default="default")


class AgentResponse(BaseModel):
    answer: str
    session_id: str


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(status="ok")


@router.post("/ingest", response_model=IngestResponse)
async def ingest_endpoint(
    payload: IngestRequest, owner: str = Depends(get_current_owner)
) -> IngestResponse:
    """Ingest documents from a folder into the database."""
    try:
        count = await ingest_folder_async(
            folder=payload.folder, db_path=DB_PATH, owner=owner
        )
        return IngestResponse(chunks_ingested=count, folder=payload.folder)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/ask", response_model=AskResult)
async def ask_endpoint(
    payload: AskRequest, owner: str = Depends(get_current_owner)
) -> AskResult:
    """Ask a question and return the answer."""
    try:
        return await answer_question_async(
            question=payload.question,
            db_path=DB_PATH,
            top_k=payload.top_k,
            owner=owner,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.post("/agent", response_model=AgentResponse)
async def agent_endpoint(
    payload: AgentRequest, owner: str = Depends(get_current_owner)
) -> AgentResponse:
    try:
        key = (owner, payload.session_id)
        if key not in AGENTS:
            AGENTS[key] = DocAgent(db_path=DB_PATH, owner=owner)
        answer = await AGENTS[key].chat(payload.message)
        return AgentResponse(answer=answer, session_id=payload.session_id)
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


def create_app() -> FastAPI:
    app = FastAPI(title="askdocs API", version="0.3.0")
    app.include_router(router)
    return app


app = create_app()
