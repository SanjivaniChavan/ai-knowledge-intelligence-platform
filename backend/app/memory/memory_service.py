
import logging
import uuid

from sqlalchemy.orm import Session

from backend.app.repositories.conversation_repository import (
    conversation_repository,
)
from backend.app.repositories.message_repository import (
    message_repository,
)


logger = logging.getLogger(__name__)


class MemoryService:
    """Manage persistent conversational memory."""

    MAX_HISTORY_MESSAGES = 6
    MAX_HISTORY_CHARACTERS = 2000

    def get_history(
        self,
        db: Session,
        conversation_id: uuid.UUID,
        limit: int = MAX_HISTORY_MESSAGES,
    ) -> list[dict]:
        """Retrieve recent conversation messages."""

        conversation = conversation_repository.get_by_id(
            db,
            conversation_id,
        )

        if conversation is None:
            raise ValueError("Conversation not found.")

        if not 1 <= limit <= self.MAX_HISTORY_MESSAGES:
            raise ValueError(
                "Invalid conversation history limit."
            )

        messages = message_repository.get_recent_messages(
            db,
            conversation_id,
            limit=limit,
        )

        return [
            {
                "role": message.role,
                "content": message.content,
            }
            for message in messages
            if message.role in {"user", "assistant"}
        ]

    def build_history_context(
        self,
        history: list[dict],
        max_characters: int = MAX_HISTORY_CHARACTERS,
    ) -> str:
        """Prepare bounded conversation history for the LLM."""

        if max_characters <= 0:
            raise ValueError(
                "History character limit must be positive."
            )

        formatted_messages = []
        total_characters = 0

        # Prioritize the most recent messages
        for message in reversed(history):
            role = message.get("role")
            content = str(
                message.get("content", "")
            ).strip()

            if role not in {"user", "assistant"}:
                continue

            if not content:
                continue

            prefix = (
                "User: "
                if role == "user"
                else "Assistant: "
            )

            separator_length = (
                1 if formatted_messages else 0
            )

            remaining = (
                max_characters
                - total_characters
                - separator_length
            )

            if remaining <= len(prefix):
                break

            entry = prefix + content

            if len(entry) > remaining:
                if formatted_messages:
                    break

                entry = entry[:remaining]

            formatted_messages.append(entry)

            total_characters += (
                len(entry) + separator_length
            )

        formatted_messages.reverse()

        return "\n".join(formatted_messages)

    def get_memory_context(
        self,
        db: Session,
        conversation_id: uuid.UUID,
    ) -> str:
        """Retrieve and format persistent conversation history."""

        history = self.get_history(
            db,
            conversation_id,
        )

        context = self.build_history_context(history)

        logger.info(
            "Prepared conversation memory with %d characters",
            len(context),
        )

        return context

    def save_exchange(
        self,
        db: Session,
        conversation_id: uuid.UUID,
        question: str,
        answer: str,
        sources: list[dict] | None = None,
        model_name: str | None = None,
    ) -> dict:
        """Store a user question and assistant answer."""

        conversation = conversation_repository.get_by_id(
            db,
            conversation_id,
        )

        if conversation is None:
            raise ValueError("Conversation not found.")

        question = question.strip()
        answer = answer.strip()

        if not question or not answer:
            raise ValueError(
                "Question and answer cannot be empty."
            )

        user_message = message_repository.create(
            db=db,
            conversation_id=conversation_id,
            role="user",
            content=question,
        )

        assistant_message = message_repository.create(
            db=db,
            conversation_id=conversation_id,
            role="assistant",
            content=answer,
            sources=sources,
            model_name=model_name,
        )

        return {
            "user_message_id": user_message.id,
            "assistant_message_id": assistant_message.id,
        }


memory_service = MemoryService()
