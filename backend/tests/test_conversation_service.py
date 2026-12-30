
import uuid
from unittest.mock import MagicMock, patch

import pytest

from backend.app.services.conversation_service import (
    ConversationService,
    ConversationNotFoundError,
)
from backend.app.services.llm_service import LLMServiceError


MODULE = "backend.app.services.conversation_service"


@pytest.fixture
def service():
    return ConversationService()


@pytest.fixture
def db():
    return MagicMock()


@pytest.fixture
def conversation_id():
    return uuid.uuid4()


@pytest.fixture
def conversation(conversation_id):
    return MagicMock(
        id=conversation_id,
        title="Test Conversation",
    )


@pytest.fixture
def rag_pipeline(conversation):
    """Mock conversational RAG dependencies."""

    with patch(
        f"{MODULE}.conversation_repository.get_by_id",
        return_value=conversation,
    ) as get_conversation, patch(
        f"{MODULE}.memory_service.get_memory_context",
        return_value="",
    ) as get_memory, patch(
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
    ) as generate, patch(
        f"{MODULE}.memory_service.save_exchange",
        return_value={
            "user_message_id": uuid.uuid4(),
            "assistant_message_id": uuid.uuid4(),
        },
    ) as save_exchange, patch(
        f"{MODULE}.llm_service.model",
        "qwen2.5:1.5b",
    ):
        yield {
            "get_conversation": get_conversation,
            "get_memory": get_memory,
            "rewrite": rewrite,
            "generate": generate,
            "save_exchange": save_exchange,
        }


# --------------------------------------------------
# Conversation retrieval
# --------------------------------------------------


def test_get_conversation_success(
    service, db, conversation_id, conversation
):
    with patch(
        f"{MODULE}.conversation_repository.get_by_id",
        return_value=conversation,
    ) as get_by_id:

        result = service.get_conversation(
            db, conversation_id
        )

    assert result == conversation

    get_by_id.assert_called_once_with(
        db, conversation_id
    )


def test_get_conversation_not_found(
    service, db, conversation_id
):
    with patch(
        f"{MODULE}.conversation_repository.get_by_id",
        return_value=None,
    ):
        with pytest.raises(
            ConversationNotFoundError,
            match="Conversation not found",
        ):
            service.get_conversation(
                db, conversation_id
            )


# --------------------------------------------------
# Conversation creation
# --------------------------------------------------


def test_create_conversation_success(
    service, db, conversation
):
    with patch(
        f"{MODULE}.conversation_repository.create",
        return_value=conversation,
    ) as create:

        result = service.create_conversation(
            db,
            title="Test Conversation",
        )

    assert result == conversation

    create.assert_called_once_with(
        db,
        title="Test Conversation",
    )

    db.commit.assert_called_once()
    db.refresh.assert_called_once_with(conversation)
    db.rollback.assert_not_called()


def test_create_conversation_default_title(
    service, db, conversation
):
    with patch(
        f"{MODULE}.conversation_repository.create",
        return_value=conversation,
    ) as create:

        service.create_conversation(db)

    create.assert_called_once_with(
        db,
        title="New Conversation",
    )


def test_create_conversation_failure(
    service, db
):
    with patch(
        f"{MODULE}.conversation_repository.create",
        side_effect=RuntimeError("Database error"),
    ):
        with pytest.raises(
            RuntimeError,
            match="Database error",
        ):
            service.create_conversation(db)

    db.rollback.assert_called_once()
    db.commit.assert_not_called()


# --------------------------------------------------
# Conversation listing
# --------------------------------------------------


def test_list_conversations_success(
    service, db, conversation
):
    db.scalar.return_value = 1

    with patch(
        f"{MODULE}.conversation_repository.list_conversations",
        return_value=[conversation],
    ) as list_conversations:

        result = service.list_conversations(
            db,
            limit=10,
            offset=0,
        )

    assert result["conversations"] == [conversation]
    assert result["total"] == 1
    assert result["limit"] == 10
    assert result["offset"] == 0

    list_conversations.assert_called_once_with(
        db,
        limit=10,
        offset=0,
    )


def test_list_conversations_empty(service, db):
    db.scalar.return_value = 0

    with patch(
        f"{MODULE}.conversation_repository.list_conversations",
        return_value=[],
    ):
        result = service.list_conversations(db)

    assert result["conversations"] == []
    assert result["total"] == 0
    assert result["limit"] == 20
    assert result["offset"] == 0


# --------------------------------------------------
# Conversation updating
# --------------------------------------------------


def test_update_conversation_success(
    service, db, conversation_id, conversation
):
    with patch(
        f"{MODULE}.conversation_repository.update_title",
        return_value=conversation,
    ) as update_title:

        result = service.update_conversation(
            db,
            conversation_id,
            "Updated Title",
        )

    assert result == conversation

    update_title.assert_called_once_with(
        db,
        conversation_id,
        "Updated Title",
    )

    db.commit.assert_called_once()
    db.refresh.assert_called_once_with(conversation)
    db.rollback.assert_not_called()


def test_update_conversation_not_found(
    service, db, conversation_id
):
    with patch(
        f"{MODULE}.conversation_repository.update_title",
        return_value=None,
    ):
        with pytest.raises(ConversationNotFoundError):
            service.update_conversation(
                db,
                conversation_id,
                "Updated Title",
            )

    db.rollback.assert_called_once()
    db.commit.assert_not_called()


def test_update_conversation_failure(
    service, db, conversation_id
):
    with patch(
        f"{MODULE}.conversation_repository.update_title",
        side_effect=RuntimeError("Update failed"),
    ):
        with pytest.raises(
            RuntimeError,
            match="Update failed",
        ):
            service.update_conversation(
                db,
                conversation_id,
                "Updated Title",
            )

    db.rollback.assert_called_once()
    db.commit.assert_not_called()


# --------------------------------------------------
# Conversation deletion
# --------------------------------------------------


def test_delete_conversation_success(
    service, db, conversation_id
):
    with patch(
        f"{MODULE}.conversation_repository.delete",
        return_value=True,
    ) as delete:

        result = service.delete_conversation(
            db, conversation_id
        )

    assert result is True

    delete.assert_called_once_with(
        db, conversation_id
    )

    db.commit.assert_called_once()
    db.rollback.assert_not_called()


def test_delete_conversation_not_found(
    service, db, conversation_id
):
    with patch(
        f"{MODULE}.conversation_repository.delete",
        return_value=False,
    ):
        with pytest.raises(ConversationNotFoundError):
            service.delete_conversation(
                db, conversation_id
            )

    db.rollback.assert_called_once()
    db.commit.assert_not_called()


def test_delete_conversation_failure(
    service, db, conversation_id
):
    with patch(
        f"{MODULE}.conversation_repository.delete",
        side_effect=RuntimeError("Delete failed"),
    ):
        with pytest.raises(
            RuntimeError,
            match="Delete failed",
        ):
            service.delete_conversation(
                db, conversation_id
            )

    db.rollback.assert_called_once()
    db.commit.assert_not_called()


# --------------------------------------------------
# Conversation message retrieval
# --------------------------------------------------


def test_get_messages_success(
    service, db, conversation_id, conversation
):
    messages = [
        MagicMock(role="user", content="What is RAG?"),
        MagicMock(role="assistant", content="RAG explanation"),
    ]

    with patch(
        f"{MODULE}.conversation_repository.get_by_id",
        return_value=conversation,
    ), patch(
        f"{MODULE}.message_repository.list_messages",
        return_value=messages,
    ) as list_messages, patch(
        f"{MODULE}.message_repository.count_messages",
        return_value=2,
    ) as count_messages:

        result = service.get_messages(
            db,
            conversation_id,
            limit=10,
            offset=0,
        )

    assert result["conversation_id"] == conversation_id
    assert result["messages"] == messages
    assert result["total"] == 2
    assert result["limit"] == 10
    assert result["offset"] == 0

    list_messages.assert_called_once_with(
        db,
        conversation_id,
        limit=10,
        offset=0,
    )

    count_messages.assert_called_once_with(
        db, conversation_id
    )


def test_get_messages_empty(
    service, db, conversation_id, conversation
):
    with patch(
        f"{MODULE}.conversation_repository.get_by_id",
        return_value=conversation,
    ), patch(
        f"{MODULE}.message_repository.list_messages",
        return_value=[],
    ), patch(
        f"{MODULE}.message_repository.count_messages",
        return_value=0,
    ):
        result = service.get_messages(
            db, conversation_id
        )

    assert result["messages"] == []
    assert result["total"] == 0


def test_get_messages_conversation_not_found(
    service, db, conversation_id
):
    with patch(
        f"{MODULE}.conversation_repository.get_by_id",
        return_value=None,
    ), patch(
        f"{MODULE}.message_repository.list_messages",
    ) as list_messages:

        with pytest.raises(ConversationNotFoundError):
            service.get_messages(
                db, conversation_id
            )

    list_messages.assert_not_called()


# --------------------------------------------------
# Conversational RAG
# --------------------------------------------------


def test_ask_first_question_success(
    service, db, conversation_id, rag_pipeline
):
    result = service.ask(
        db,
        conversation_id,
        "What is RAG?",
    )

    assert result["conversation_id"] == conversation_id
    assert result["question"] == "What is RAG?"
    assert result["answer"] == (
        "Retrieval-Augmented Generation."
    )
    assert result["status"] == "success"
    assert result["total_sources"] == 1

    assert result["message_id"] == (
        rag_pipeline["save_exchange"]
        .return_value["assistant_message_id"]
    )

    rag_pipeline["get_memory"].assert_called_once_with(
        db, conversation_id
    )

    rag_pipeline["rewrite"].assert_called_once_with(
        "What is RAG?",
        "",
    )

    rag_pipeline["generate"].assert_called_once_with(
        db=db,
        question="What is RAG?",
        top_k=3,
    )

    rag_pipeline["save_exchange"].assert_called_once_with(
        db=db,
        conversation_id=conversation_id,
        question="What is RAG?",
        answer="Retrieval-Augmented Generation.",
        sources=result["sources"],
        model_name="qwen2.5:1.5b",
    )

    db.commit.assert_called_once()
    db.rollback.assert_not_called()


def test_ask_follow_up_question(
    service, db, conversation_id, rag_pipeline
):
    history = (
        "User: What is RAG?\n"
        "Assistant: Retrieval-Augmented Generation."
    )

    rag_pipeline["get_memory"].return_value = history

    rag_pipeline["rewrite"].return_value = (
        "What are the advantages of RAG?"
    )

    result = service.ask(
        db,
        conversation_id,
        "What are its advantages?",
        top_k=5,
    )

    rag_pipeline["rewrite"].assert_called_once_with(
        "What are its advantages?",
        history,
    )

    rag_pipeline["generate"].assert_called_once_with(
        db=db,
        question="What are the advantages of RAG?",
        top_k=5,
    )

    assert result["question"] == "What are its advantages?"

    saved_question = (
        rag_pipeline["save_exchange"]
        .call_args.kwargs["question"]
    )

    assert saved_question == "What are its advantages?"

    db.commit.assert_called_once()


def test_ask_strips_question(
    service, db, conversation_id, rag_pipeline
):
    result = service.ask(
        db,
        conversation_id,
        "   What is RAG?   ",
    )

    assert result["question"] == "What is RAG?"


def test_ask_serializes_uuid_sources(
    service, db, conversation_id, rag_pipeline
):
    chunk_id = uuid.uuid4()
    document_id = uuid.uuid4()

    rag_pipeline["generate"].return_value["sources"] = [
        {
            "chunk_id": chunk_id,
            "document_id": document_id,
            "filename": "sample_ai.pdf",
            "page_number": 1,
        }
    ]

    result = service.ask(
        db,
        conversation_id,
        "What is RAG?",
    )

    source = result["sources"][0]

    assert source["chunk_id"] == str(chunk_id)
    assert source["document_id"] == str(document_id)

    saved_sources = (
        rag_pipeline["save_exchange"]
        .call_args.kwargs["sources"]
    )

    assert saved_sources == result["sources"]


def test_ask_no_context(
    service, db, conversation_id, rag_pipeline
):
    rag_pipeline["generate"].return_value = {
        "answer": "Insufficient document information.",
        "sources": [],
        "status": "no_context",
    }

    result = service.ask(
        db,
        conversation_id,
        "What is the capital of Japan?",
    )

    assert result["status"] == "no_context"
    assert result["sources"] == []
    assert result["total_sources"] == 0

    saved = (
        rag_pipeline["save_exchange"].call_args.kwargs
    )

    assert saved["model_name"] is None
    assert saved["sources"] == []

    db.commit.assert_called_once()


# --------------------------------------------------
# Input validation
# --------------------------------------------------


@pytest.mark.parametrize(
    "question",
    ["", " ", "\n\t"],
)
def test_ask_empty_question(
    service, db, conversation_id, question
):
    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):
        service.ask(
            db,
            conversation_id,
            question,
        )

    db.commit.assert_not_called()


def test_ask_question_too_long(
    service, db, conversation_id
):
    with pytest.raises(
        ValueError,
        match="Question is too long",
    ):
        service.ask(
            db,
            conversation_id,
            "A" * 2001,
        )

    db.commit.assert_not_called()


@pytest.mark.parametrize("top_k", [0, -1, 11])
def test_ask_invalid_top_k(
    service, db, conversation_id, top_k
):
    with pytest.raises(
        ValueError,
        match="top_k must be between 1 and 10",
    ):
        service.ask(
            db,
            conversation_id,
            "What is RAG?",
            top_k=top_k,
        )

    db.commit.assert_not_called()


# --------------------------------------------------
# Error handling and transactions
# --------------------------------------------------


def test_ask_conversation_not_found(
    service, db, conversation_id, rag_pipeline
):
    rag_pipeline["get_conversation"].return_value = None

    with pytest.raises(ConversationNotFoundError):
        service.ask(
            db,
            conversation_id,
            "What is RAG?",
        )

    rag_pipeline["get_memory"].assert_not_called()
    rag_pipeline["generate"].assert_not_called()
    rag_pipeline["save_exchange"].assert_not_called()

    db.rollback.assert_called_once()
    db.commit.assert_not_called()


def test_ask_memory_failure(
    service, db, conversation_id, rag_pipeline
):
    rag_pipeline["get_memory"].side_effect = (
        RuntimeError("Memory retrieval failed")
    )

    with pytest.raises(
        RuntimeError,
        match="Memory retrieval failed",
    ):
        service.ask(
            db,
            conversation_id,
            "What is RAG?",
        )

    rag_pipeline["rewrite"].assert_not_called()
    rag_pipeline["generate"].assert_not_called()
    rag_pipeline["save_exchange"].assert_not_called()

    db.rollback.assert_called_once()
    db.commit.assert_not_called()


def test_ask_query_rewriting_failure(
    service, db, conversation_id, rag_pipeline
):
    rag_pipeline["rewrite"].side_effect = (
        RuntimeError("Rewriting failed")
    )

    with pytest.raises(
        RuntimeError,
        match="Rewriting failed",
    ):
        service.ask(
            db,
            conversation_id,
            "What is RAG?",
        )

    rag_pipeline["generate"].assert_not_called()
    rag_pipeline["save_exchange"].assert_not_called()

    db.rollback.assert_called_once()
    db.commit.assert_not_called()


def test_ask_llm_failure(
    service, db, conversation_id, rag_pipeline
):
    rag_pipeline["generate"].side_effect = (
        LLMServiceError("Ollama unavailable")
    )

    with pytest.raises(
        LLMServiceError,
        match="Ollama unavailable",
    ):
        service.ask(
            db,
            conversation_id,
            "What is RAG?",
        )

    rag_pipeline["save_exchange"].assert_not_called()

    db.rollback.assert_called_once()
    db.commit.assert_not_called()


def test_ask_message_storage_failure(
    service, db, conversation_id, rag_pipeline
):
    rag_pipeline["save_exchange"].side_effect = (
        RuntimeError("Message storage failed")
    )

    with pytest.raises(
        RuntimeError,
        match="Message storage failed",
    ):
        service.ask(
            db,
            conversation_id,
            "What is RAG?",
        )

    db.rollback.assert_called_once()
    db.commit.assert_not_called()


def test_ask_commit_failure(
    service, db, conversation_id, rag_pipeline
):
    db.commit.side_effect = RuntimeError(
        "Commit failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Commit failed",
    ):
        service.ask(
            db,
            conversation_id,
            "What is RAG?",
        )

    rag_pipeline["save_exchange"].assert_called_once()

    db.commit.assert_called_once()
    db.rollback.assert_called_once()


def test_ask_commits_after_saving_messages(
    service, db, conversation_id, rag_pipeline
):
    events = []

    exchange = {
        "user_message_id": uuid.uuid4(),
        "assistant_message_id": uuid.uuid4(),
    }

    def save_exchange(**kwargs):
        events.append("save_exchange")
        return exchange

    def commit():
        events.append("commit")

    rag_pipeline["save_exchange"].side_effect = (
        save_exchange
    )

    db.commit.side_effect = commit

    result = service.ask(
        db,
        conversation_id,
        "What is RAG?",
    )

    assert events == ["save_exchange", "commit"]
    assert result["message_id"] == (
        exchange["assistant_message_id"]
    )

    db.rollback.assert_not_called()
