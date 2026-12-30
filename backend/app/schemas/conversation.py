
import uuid
from datetime import datetime
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class ConversationCreate(BaseModel):
    """Request schema for creating a conversation."""

    title: str = Field(
        default="New Conversation",
        min_length=1,
        max_length=255,
    )

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Title cannot be empty.")

        return value


class ConversationUpdate(BaseModel):
    """Request schema for updating a conversation."""

    title: str = Field(
        min_length=1,
        max_length=255,
    )

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Title cannot be empty.")

        return value


class ConversationResponse(BaseModel):
    """Response schema for conversation details."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    summary: str | None = None
    created_at: datetime
    updated_at: datetime


class MessageResponse(BaseModel):
    """Response schema for a conversation message."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    conversation_id: uuid.UUID
    role: Literal["user", "assistant", "system"]
    content: str
    sources: list[dict] | None = None
    model_name: str | None = None
    created_at: datetime


class ConversationListResponse(BaseModel):
    """Paginated conversation list."""

    conversations: list[ConversationResponse]
    total: int
    limit: int
    offset: int


class MessageListResponse(BaseModel):
    """Paginated conversation message history."""

    conversation_id: uuid.UUID
    messages: list[MessageResponse]
    total: int
    limit: int
    offset: int


class ConversationAskRequest(BaseModel):
    """Request schema for conversational RAG."""

    question: str = Field(
        min_length=1,
        max_length=2000,
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty.")

        return value


class ConversationAskResponse(BaseModel):
    """Response schema for conversational RAG."""

    conversation_id: uuid.UUID
    message_id: uuid.UUID
    question: str
    answer: str
    sources: list[dict] = Field(default_factory=list)
    total_sources: int = 0
    status: Literal["success", "no_context"]
