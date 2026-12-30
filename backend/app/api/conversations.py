
import logging
import uuid

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Response,
    status,
)
from sqlalchemy.orm import Session

from backend.app.db.database import get_db

from backend.app.schemas.conversation import (
    ConversationCreate,
    ConversationUpdate,
    ConversationResponse,
    ConversationListResponse,
    MessageListResponse,
    ConversationAskRequest,
    ConversationAskResponse,
)

from backend.app.services.conversation_service import (
    conversation_service,
    ConversationNotFoundError,
)

from backend.app.services.llm_service import (
    LLMServiceError,
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/conversations",
    tags=["Conversations"],
)


@router.post(
    "",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_conversation(
    request: ConversationCreate,
    db: Session = Depends(get_db),
):
    """Create a new conversation."""

    return conversation_service.create_conversation(
        db=db,
        title=request.title,
    )


@router.get(
    "",
    response_model=ConversationListResponse,
)
def list_conversations(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    """Retrieve all conversations with pagination."""

    return conversation_service.list_conversations(
        db=db,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{conversation_id}",
    response_model=ConversationResponse,
)
def get_conversation(
    conversation_id: uuid.UUID,
    db: Session = Depends(get_db),
):
    """Retrieve conversation details."""

    try:
        return conversation_service.get_conversation(
            db=db,
            conversation_id=conversation_id,
        )

    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.patch(
    "/{conversation_id}",
    response_model=ConversationResponse,
)
def update_conversation(
    conversation_id: uuid.UUID,
    request: ConversationUpdate,
    db: Session = Depends(get_db),
):
    """Update the conversation title."""

    try:
        return conversation_service.update_conversation(
            db=db,
            conversation_id=conversation_id,
            title=request.title,
        )

    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
def delete_conversation(
    conversation_id: uuid.UUID,
    db: Session = Depends(get_db),
):
    """Delete a conversation and its messages."""

    try:
        conversation_service.delete_conversation(
            db=db,
            conversation_id=conversation_id,
        )

        return Response(
            status_code=status.HTTP_204_NO_CONTENT
        )

    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.get(
    "/{conversation_id}/messages",
    response_model=MessageListResponse,
)
def get_messages(
    conversation_id: uuid.UUID,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    """Retrieve stored conversation messages."""

    try:
        return conversation_service.get_messages(
            db=db,
            conversation_id=conversation_id,
            limit=limit,
            offset=offset,
        )

    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.post(
    "/{conversation_id}/ask",
    response_model=ConversationAskResponse,
)
def ask_question(
    conversation_id: uuid.UUID,
    request: ConversationAskRequest,
    db: Session = Depends(get_db),
):
    """Ask a question using conversational RAG."""

    try:
        return conversation_service.ask(
            db=db,
            conversation_id=conversation_id,
            question=request.question,
            top_k=request.top_k,
        )

    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    except LLMServiceError as exc:
        logger.exception(
            "Local LLM generation failed"
        )

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Local language model is unavailable.",
        ) from exc

    except Exception as exc:
        logger.exception(
            "Conversational RAG request failed"
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate conversation answer.",
        ) from exc
