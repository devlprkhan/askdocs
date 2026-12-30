from enum import Enum

from pydantic import BaseModel, Field


class SearchMode(str, Enum):
    bm25 = "bm25"
    vector = "vector"
    hybrid = "hybrid"


class HealthResponse(BaseModel):
    status: str = Field(..., description="Health status of the API")


class Source(BaseModel):
    doc: str = Field(..., description="Document path for the retrieved source")
    chunk_id: str = Field(..., description="Owner-scoped chunk identifier")
    score: float = Field(..., description="Retrieval score for the source")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question to ask")
    k: int = Field(
        default=5, ge=1, le=20, description="Number of top results to return"
    )
    mode: SearchMode = Field(
        default=SearchMode.hybrid, description="Search mode to use"
    )


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[str]
    sources: list[Source]


class IngestRequest(BaseModel):
    folder: str = Field(default="docs", description="Folder path to ingest")


class IngestResponse(BaseModel):
    chunks_ingested: int = Field(
        ..., description="Number of chunks ingested into the database"
    )
    folder: str = Field(..., description="Folder path that was ingested")


class AgentRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(default="default")


class AgentResponse(BaseModel):
    answer: str
    session_id: str
