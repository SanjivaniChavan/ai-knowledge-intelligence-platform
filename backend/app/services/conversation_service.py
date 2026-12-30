
import logging
import uuid

from fastapi.encoders import jsonable_encoder
from sqlalchemy import select, func
from sqlalchemy.orm import Session

from backend.app.models.conversation import Conversation

from backend.app.repositories.conversation_repository import (
    conversation_repository,
)
from backend.app.repositories.message_repository import (
    message_repository,
)

from backend.app.memory.memory_service import memory_service
from backend.app.memory.query_rewriter import query_rewriter

from backend.app.services.rag_service import rag_service
from backend.app.services.llm_service import llm_service


logger = logging.getLogger(__name__)


class ConversationNotFoundError(ValueError):
    """Raised when a conversation does not exist."""


class ConversationService:
    """Manage conversations and conversational RAG."""

    def get_conversation(
        self,
        db: Session,
        conversation_id: uuid.UUID,
    ) -> Conversation:
        """Retrieve an existing conversation."""

        conversation = conversation_repository.get_by_id(
            db,
            conversation_id,
        )

        if conversation is None:
            raise ConversationNotFoundError(
                "Conversation not found."
            )

        return conversation

    def create_conversation(
        self,
        db: Session,
        title: str = "New Conversation",
    ) -> Conversation:
        """Create and persist a new conversation."""

        try:
            conversation = conversation_repository.create(
                db,
                title=title,
            )

            db.commit()
            db.refresh(conversation)

            return conversation

        except Exception:
            db.rollback()
            raise

    def list_conversations(
        self,
        db: Session,
        limit: int = 20,
        offset: int = 0,
    ) -> dict:
        """Retrieve paginated conversations."""

        conversations = (
            conversation_repository.list_conversations(
                db,
                limit=limit,
                offset=offset,
            )
        )

        total = db.scalar(
            select(func.count(Conversation.id))
        ) or 0

        return {
            "conversations": conversations,
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    def update_conversation(
        self,
        db: Session,
        conversation_id: uuid.UUID,
        title: str,
    ) -> Conversation:
        """Update a conversation title."""

        try:
            conversation = (
                conversation_repository.update_title(
                    db,
                    conversation_id,
                    title,
                )
            )

            if conversation is None:
                raise ConversationNotFoundError(
                    "Conversation not found."
                )

            db.commit()
            db.refresh(conversation)

            return conversation

        except Exception:
            db.rollback()
            raise

    def delete_conversation(
        self,
        db: Session,
        conversation_id: uuid.UUID,
    ) -> bool:
        """Delete a conversation and its messages."""

        try:
            deleted = conversation_repository.delete(
                db,
                conversation_id,
            )

            if not deleted:
                raise ConversationNotFoundError(
                    "Conversation not found."
                )

            db.commit()

            return True

        except Exception:
            db.rollback()
            raise

    def get_messages(
        self,
        db: Session,
        conversation_id: uuid.UUID,
        limit: int = 50,
        offset: int = 0,
    ) -> dict:
        """Retrieve paginated conversation history."""

        self.get_conversation(
            db,
            conversation_id,
        )

        messages = message_repository.list_messages(
            db,
            conversation_id,
            limit=limit,
            offset=offset,
        )

        total = message_repository.count_messages(
            db,
            conversation_id,
        )

        return {
            "conversation_id": conversation_id,
            "messages": messages,
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    def ask(
        self,
        db: Session,
        conversation_id: uuid.UUID,
        question: str,
        top_k: int = 3,
    ) -> dict:
        """Generate and persist a context-aware RAG answer."""

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty.")

        if len(question) > 2000:
            raise ValueError("Question is too long.")

        if not 1 <= top_k <= 10:
            raise ValueError(
                "top_k must be between 1 and 10."
            )

        try:
            self.get_conversation(
                db,
                conversation_id,
            )

            # Step 1: Retrieve previous conversation history
            history = memory_service.get_memory_context(
                db,
                conversation_id,
            )

            # Step 2: Rewrite follow-up questions
            standalone_question = query_rewriter.rewrite(
                question,
                history,
            )

            # Step 3: Generate document-grounded answer
            result = rag_service.generate_answer(
                db=db,
                question=standalone_question,
                top_k=top_k,
            )

            answer = result["answer"]

            # Convert UUIDs and other values for JSONB storage
            sources = jsonable_encoder(
                result.get("sources") or []
            )

            # Step 4: Persist the original question and answer
            exchange = memory_service.save_exchange(
                db=db,
                conversation_id=conversation_id,
                question=question,
                answer=answer,
                sources=sources,
                model_name=(
                    llm_service.model
                    if result["status"] == "success"
                    else None
                ),
            )

            response = {
                "conversation_id": conversation_id,
                "message_id": exchange[
                    "assistant_message_id"
                ],
                "question": question,
                "answer": answer,
                "sources": sources,
                "total_sources": len(sources),
                "status": result["status"],
            }

            # Step 5: Commit both messages together
            db.commit()

            logger.info(
                "Conversational RAG exchange saved: %s",
                conversation_id,
            )

            return response

        except Exception:
            db.rollback()

            logger.exception(
                "Conversational RAG operation failed"
            )

            raise


conversation_service = ConversationService()
