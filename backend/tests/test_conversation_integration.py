
import os
import uuid
from unittest.mock import patch

import pytest

from backend.app.db.database import (
    SessionLocal,
    check_database_connection,
)

from backend.app.models.conversation import Conversation
from backend.app.models.message import Message

from backend.app.repositories.conversation_repository import (
    conversation_repository,
)
from backend.app.repositories.message_repository import (
    message_repository,
)

from backend.app.memory.memory_service import memory_service

from backend.app.services.conversation_service import (
    conversation_service,
    ConversationNotFoundError,
)


MODULE = "backend.app.services.conversation_service"

# Run real database tests only when explicitly enabled.
pytestmark = pytest.mark.skipif(
    os.getenv("RUN_DB_INTEGRATION_TESTS") != "1",
    reason="Database integration tests are not enabled.",
)


# --------------------------------------------------
# Database fixtures
# --------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def verify_database():
    """Verify PostgreSQL is available."""

    assert check_database_connection() is True


@pytest.fixture
def db():
    """Provide a real PostgreSQL session."""

    session = SessionLocal()

    try:
        yield session

    finally:
        session.rollback()
        session.close()


@pytest.fixture
def create_test_conversation(db):
    """Create isolated conversations and clean up."""

    created_ids = []

    def create(title="Integration Test"):
        conversation = (
            conversation_repository.create(
                db,
                title=f"TEST-{uuid.uuid4().hex}-{title}",
            )
        )

        created_ids.append(conversation.id)

        db.commit()

        return conversation

    try:
        yield create

    finally:
        db.rollback()

        with SessionLocal() as cleanup_db:
            for conversation_id in created_ids:
                conversation_repository.delete(
                    cleanup_db,
                    conversation_id,
                )

            cleanup_db.commit()


@pytest.fixture
def conversation(create_test_conversation):
    return create_test_conversation()


@pytest.fixture
def mock_rag():
    """Mock AI generation, not database operations."""

    with patch(
        f"{MODULE}.query_rewriter.rewrite",
        return_value="What is RAG?",
    ) as rewrite, patch(
        f"{MODULE}.rag_service.generate_answer",
        return_value={
            "answer": "Retrieval-Augmented Generation.",
            "sources": [
                {
                    "filename": "sample_ai.pdf",
                    "page_number": 1,
                    "similarity_score": 0.85,
                }
            ],
            "status": "success",
        },
    ) as generate:

        yield {
            "rewrite": rewrite,
            "generate": generate,
        }


# --------------------------------------------------
# Conversation persistence
# --------------------------------------------------


def test_database_connection():
    assert check_database_connection() is True


def test_conversation_persistence(conversation):
    conversation_id = conversation.id

    with SessionLocal() as new_db:
        stored = conversation_repository.get_by_id(
            new_db,
            conversation_id,
        )

        assert stored is not None
        assert stored.id == conversation_id
        assert stored.title == conversation.title
        assert stored.created_at is not None
        assert stored.updated_at is not None


def test_conversation_title_update(db, conversation):
    conversation_id = conversation.id

    result = conversation_service.update_conversation(
        db,
        conversation_id,
        "Updated Integration Test",
    )

    assert result.title == "Updated Integration Test"

    with SessionLocal() as new_db:
        stored = conversation_repository.get_by_id(
            new_db,
            conversation_id,
        )

        assert stored.title == "Updated Integration Test"


# --------------------------------------------------
# Message persistence
# --------------------------------------------------


def test_message_persistence(db, conversation):
    conversation_id = conversation.id

    message = message_repository.create(
        db=db,
        conversation_id=conversation_id,
        role="user",
        content="What is RAG?",
    )

    message_id = message.id

    db.commit()

    with SessionLocal() as new_db:
        stored = message_repository.get_by_id(
            new_db,
            message_id,
        )

        assert stored is not None
        assert stored.conversation_id == conversation_id
        assert stored.role == "user"
        assert stored.content == "What is RAG?"


def test_message_count(db, conversation):
    conversation_id = conversation.id

    for index in range(3):
        message_repository.create(
            db=db,
            conversation_id=conversation_id,
            role="user",
            content=f"Question {index}",
        )

    db.commit()

    with SessionLocal() as new_db:
        count = message_repository.count_messages(
            new_db,
            conversation_id,
        )

        assert count == 3


def test_message_chronological_order(db, conversation):
    conversation_id = conversation.id

    expected = [
        "First question",
        "First answer",
        "Second question",
        "Second answer",
    ]

    for index, content in enumerate(expected):
        message_repository.create(
            db=db,
            conversation_id=conversation_id,
            role="user" if index % 2 == 0 else "assistant",
            content=content,
        )

    db.commit()

    with SessionLocal() as new_db:
        messages = message_repository.list_messages(
            new_db,
            conversation_id,
        )

        assert [m.content for m in messages] == expected


def test_message_pagination(db, conversation):
    conversation_id = conversation.id

    for index in range(5):
        message_repository.create(
            db=db,
            conversation_id=conversation_id,
            role="user",
            content=f"Message {index}",
        )

    db.commit()

    with SessionLocal() as new_db:
        messages = message_repository.list_messages(
            new_db,
            conversation_id,
            limit=2,
            offset=1,
        )

        assert len(messages) == 2

        assert [m.content for m in messages] == [
            "Message 1",
            "Message 2",
        ]


def test_recent_messages(db, conversation):
    conversation_id = conversation.id

    for index in range(8):
        message_repository.create(
            db=db,
            conversation_id=conversation_id,
            role="user",
            content=f"Message {index}",
        )

    db.commit()

    with SessionLocal() as new_db:
        messages = message_repository.get_recent_messages(
            new_db,
            conversation_id,
            limit=3,
        )

        assert [m.content for m in messages] == [
            "Message 5",
            "Message 6",
            "Message 7",
        ]


# --------------------------------------------------
# JSONB source metadata
# --------------------------------------------------


def test_jsonb_source_persistence(db, conversation):
    sources = [
        {
            "document_id": str(uuid.uuid4()),
            "chunk_id": str(uuid.uuid4()),
            "filename": "sample_ai.pdf",
            "page_number": 1,
            "similarity_score": 0.85,
        }
    ]

    message = message_repository.create(
        db=db,
        conversation_id=conversation.id,
        role="assistant",
        content="RAG explanation.",
        sources=sources,
        model_name="qwen2.5:1.5b",
    )

    message_id = message.id

    db.commit()

    with SessionLocal() as new_db:
        stored = message_repository.get_by_id(
            new_db,
            message_id,
        )

        assert stored.sources == sources
        assert stored.model_name == "qwen2.5:1.5b"


# --------------------------------------------------
# Persistent conversational memory
# --------------------------------------------------


def test_memory_persistence_across_sessions(
    db, conversation
):
    conversation_id = conversation.id

    memory_service.save_exchange(
        db=db,
        conversation_id=conversation_id,
        question="What is RAG?",
        answer="Retrieval-Augmented Generation.",
        sources=[],
        model_name="qwen2.5:1.5b",
    )

    db.commit()

    with SessionLocal() as new_db:
        history = memory_service.get_history(
            new_db,
            conversation_id,
        )

        assert len(history) == 2

        assert history[0] == {
            "role": "user",
            "content": "What is RAG?",
        }

        assert history[1] == {
            "role": "assistant",
            "content": "Retrieval-Augmented Generation.",
        }


def test_memory_context_from_database(db, conversation):
    conversation_id = conversation.id

    memory_service.save_exchange(
        db=db,
        conversation_id=conversation_id,
        question="What is RAG?",
        answer="RAG combines retrieval and generation.",
    )

    db.commit()

    with SessionLocal() as new_db:
        context = memory_service.get_memory_context(
            new_db,
            conversation_id,
        )

        assert "User: What is RAG?" in context

        assert (
            "Assistant: RAG combines retrieval and generation."
            in context
        )


def test_memory_conversation_isolation(
    db, create_test_conversation
):
    first = create_test_conversation("First")
    second = create_test_conversation("Second")

    memory_service.save_exchange(
        db=db,
        conversation_id=first.id,
        question="Explain RAG.",
        answer="RAG retrieves relevant documents.",
    )

    memory_service.save_exchange(
        db=db,
        conversation_id=second.id,
        question="Explain Kafka.",
        answer="Kafka is an event streaming platform.",
    )

    db.commit()

    with SessionLocal() as new_db:
        first_context = memory_service.get_memory_context(
            new_db,
            first.id,
        )

        second_context = memory_service.get_memory_context(
            new_db,
            second.id,
        )

        assert "RAG" in first_context
        assert "Kafka" not in first_context

        assert "Kafka" in second_context
        assert "RAG" not in second_context


# --------------------------------------------------
# Transaction atomicity
# --------------------------------------------------


def test_exchange_commit(db, conversation, mock_rag):
    conversation_id = conversation.id

    result = conversation_service.ask(
        db=db,
        conversation_id=conversation_id,
        question="What is RAG?",
    )

    assert result["status"] == "success"

    with SessionLocal() as new_db:
        messages = message_repository.list_messages(
            new_db,
            conversation_id,
        )

        assert len(messages) == 2

        assert messages[0].role == "user"
        assert messages[0].content == "What is RAG?"

        assert messages[1].role == "assistant"

        assert messages[1].id == result["message_id"]

        assert messages[1].content == (
            "Retrieval-Augmented Generation."
        )


def test_uncommitted_exchange_not_visible(
    db, conversation
):
    conversation_id = conversation.id

    memory_service.save_exchange(
        db=db,
        conversation_id=conversation_id,
        question="Uncommitted question",
        answer="Uncommitted answer",
    )

    assert message_repository.count_messages(
        db,
        conversation_id,
    ) == 2

    with SessionLocal() as new_db:
        assert message_repository.count_messages(
            new_db,
            conversation_id,
        ) == 0

    db.rollback()

    with SessionLocal() as new_db:
        assert message_repository.count_messages(
            new_db,
            conversation_id,
        ) == 0


def test_exchange_rollback_after_partial_failure(
    db, conversation, mock_rag
):
    conversation_id = conversation.id

    original_create = message_repository.create

    def fail_assistant_message(*args, **kwargs):
        if kwargs.get("role") == "assistant":
            raise RuntimeError(
                "Simulated assistant storage failure"
            )

        return original_create(*args, **kwargs)

    with patch.object(
        message_repository,
        "create",
        side_effect=fail_assistant_message,
    ) as create:

        with pytest.raises(
            RuntimeError,
            match="Simulated assistant storage failure",
        ):
            conversation_service.ask(
                db=db,
                conversation_id=conversation_id,
                question="What is RAG?",
            )

        assert create.call_count == 2

    # A separate session must not see a partially saved
    # user message after the transaction rolls back.
    with SessionLocal() as new_db:
        count = message_repository.count_messages(
            new_db,
            conversation_id,
        )

        assert count == 0


def test_rag_failure_does_not_save_messages(
    db, conversation, mock_rag
):
    conversation_id = conversation.id

    mock_rag["generate"].side_effect = RuntimeError(
        "Simulated RAG failure"
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated RAG failure",
    ):
        conversation_service.ask(
            db=db,
            conversation_id=conversation_id,
            question="What is RAG?",
        )

    with SessionLocal() as new_db:
        assert message_repository.count_messages(
            new_db,
            conversation_id,
        ) == 0


# --------------------------------------------------
# Follow-up conversational RAG
# --------------------------------------------------


def test_follow_up_uses_persisted_memory(
    db, conversation, mock_rag
):
    conversation_id = conversation.id

    conversation_service.ask(
        db=db,
        conversation_id=conversation_id,
        question="What is RAG?",
    )

    mock_rag["rewrite"].reset_mock()

    mock_rag["rewrite"].return_value = (
        "What are the advantages of RAG?"
    )

    mock_rag["generate"].return_value = {
        "answer": "RAG improves answer grounding.",
        "sources": [],
        "status": "success",
    }

    # Simulate a later request using a new session.
    with SessionLocal() as new_db:
        result = conversation_service.ask(
            db=new_db,
            conversation_id=conversation_id,
            question="What are its advantages?",
        )

        assert result["status"] == "success"

    rewrite_args = mock_rag["rewrite"].call_args.args

    assert rewrite_args[0] == "What are its advantages?"
    assert "What is RAG?" in rewrite_args[1]
    assert "Retrieval-Augmented Generation." in rewrite_args[1]

    with SessionLocal() as new_db:
        messages = message_repository.list_messages(
            new_db,
            conversation_id,
        )

        assert len(messages) == 4

        assert messages[2].content == (
            "What are its advantages?"
        )

        assert messages[3].content == (
            "RAG improves answer grounding."
        )


# --------------------------------------------------
# Conversation deletion
# --------------------------------------------------


def test_cascading_message_deletion(db, conversation):
    conversation_id = conversation.id

    memory_service.save_exchange(
        db=db,
        conversation_id=conversation_id,
        question="What is RAG?",
        answer="RAG explanation.",
    )

    db.commit()

    messages = message_repository.list_messages(
        db,
        conversation_id,
    )

    assert len(messages) == 2

    message_ids = [message.id for message in messages]

    deleted = conversation_service.delete_conversation(
        db,
        conversation_id,
    )

    assert deleted is True

    with SessionLocal() as new_db:
        assert new_db.get(
            Conversation,
            conversation_id,
        ) is None

        for message_id in message_ids:
            assert new_db.get(
                Message,
                message_id,
            ) is None


def test_deleted_conversation_not_accessible(
    db, conversation
):
    conversation_id = conversation.id

    conversation_service.delete_conversation(
        db,
        conversation_id,
    )

    with SessionLocal() as new_db:
        with pytest.raises(ConversationNotFoundError):
            conversation_service.get_conversation(
                new_db,
                conversation_id,
            )
