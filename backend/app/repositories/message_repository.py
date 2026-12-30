
import uuid

from sqlalchemy import select, func, update
from sqlalchemy.orm import Session

from backend.app.models.message import Message
from backend.app.models.conversation import Conversation


class MessageRepository:
    """Manage conversation message database operations."""

    def create(
        self,
        db: Session,
        conversation_id: uuid.UUID,
        role: str,
        content: str,
        sources: list[dict] | None = None,
        model_name: str | None = None,
    ) -> Message:
        """Store a new conversation message."""

        if role not in {"user", "assistant", "system"}:
            raise ValueError("Invalid message role.")

        content = content.strip()

        if not content:
            raise ValueError("Message content cannot be empty.")

        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            sources=sources,
            model_name=model_name,
            created_at=func.clock_timestamp(),
        )

        db.add(message)
        db.flush()

        # Update the conversation's last activity time
        db.execute(
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(updated_at=func.clock_timestamp())
        )

        db.refresh(message)

        return message

    def get_by_id(
        self,
        db: Session,
        message_id: uuid.UUID,
    ) -> Message | None:
        """Retrieve a message by its ID."""

        return db.get(Message, message_id)

    def list_messages(
        self,
        db: Session,
        conversation_id: uuid.UUID,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Message]:
        """Retrieve conversation messages in chronological order."""

        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100.")

        if offset < 0:
            raise ValueError("offset cannot be negative.")

        statement = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(
                Message.created_at.asc(),
                Message.id.asc(),
            )
            .offset(offset)
            .limit(limit)
        )

        return list(db.scalars(statement).all())

    def get_recent_messages(
        self,
        db: Session,
        conversation_id: uuid.UUID,
        limit: int = 6,
    ) -> list[Message]:
        """Retrieve recent messages for conversational memory."""

        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100.")

        statement = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(
                Message.created_at.desc(),
                Message.id.desc(),
            )
            .limit(limit)
        )

        messages = list(db.scalars(statement).all())

        return list(reversed(messages))

    def count_messages(
        self,
        db: Session,
        conversation_id: uuid.UUID,
    ) -> int:
        """Count messages belonging to a conversation."""

        statement = (
            select(func.count(Message.id))
            .where(Message.conversation_id == conversation_id)
        )

        return int(db.scalar(statement) or 0)


message_repository = MessageRepository()
