
import uuid

from sqlalchemy import select, func
from sqlalchemy.orm import Session

from backend.app.models.conversation import Conversation


class ConversationRepository:
    """Manage conversation database operations."""

    def create(
        self,
        db: Session,
        title: str = "New Conversation",
    ) -> Conversation:
        """Create a new conversation."""

        title = title.strip() or "New Conversation"

        conversation = Conversation(
            title=title[:255],
        )

        db.add(conversation)
        db.flush()
        db.refresh(conversation)

        return conversation

    def get_by_id(
        self,
        db: Session,
        conversation_id: uuid.UUID,
    ) -> Conversation | None:
        """Retrieve a conversation by its ID."""

        return db.get(Conversation, conversation_id)

    def list_conversations(
        self,
        db: Session,
        limit: int = 20,
        offset: int = 0,
    ) -> list[Conversation]:
        """Retrieve conversations with pagination."""

        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100.")

        if offset < 0:
            raise ValueError("offset cannot be negative.")

        statement = (
            select(Conversation)
            .order_by(
                Conversation.updated_at.desc(),
                Conversation.id.desc(),
            )
            .offset(offset)
            .limit(limit)
        )

        return list(db.scalars(statement).all())

    def update_title(
        self,
        db: Session,
        conversation_id: uuid.UUID,
        title: str,
    ) -> Conversation | None:
        """Update an existing conversation title."""

        conversation = self.get_by_id(
            db,
            conversation_id,
        )

        if conversation is None:
            return None

        title = title.strip()

        if not title:
            raise ValueError("Title cannot be empty.")

        conversation.title = title[:255]
        conversation.updated_at = func.now()

        db.flush()
        db.refresh(conversation)

        return conversation

    def delete(
        self,
        db: Session,
        conversation_id: uuid.UUID,
    ) -> bool:
        """Delete a conversation and its associated messages."""

        conversation = self.get_by_id(
            db,
            conversation_id,
        )

        if conversation is None:
            return False

        db.delete(conversation)
        db.flush()

        return True


conversation_repository = ConversationRepository()
