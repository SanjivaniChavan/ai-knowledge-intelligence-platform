
from pydantic import BaseModel, Field, field_validator


class QuestionRequest(BaseModel):
    """Request schema for document question answering."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Question about uploaded documents",
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of document chunks to retrieve",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty.")

        return value
