
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class SearchRequest(BaseModel):
    """Request schema for semantic document search."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=100,
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Search query cannot be empty.")

        return value


class SearchResult(BaseModel):
    """Individual retrieved document chunk."""

    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    page_number: int | None = None
    content: str
    similarity_score: float


class SearchResponse(BaseModel):
    """Response schema for semantic search."""

    query: str
    total_results: int
    results: list[SearchResult]
