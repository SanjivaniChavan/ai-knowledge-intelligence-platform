
import uuid
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.api.conversations import router
from backend.app.db.database import get_db

from backend.app.services.conversation_service import (
    ConversationNotFoundError,
)
from backend.app.services.llm_service import LLMServiceError


MODULE = "backend.app.api.conversations"
BASE_URL = "/api/v1/conversations"


@pytest.fixture
def db():
    return MagicMock()


@pytest.fixture
def client(db):
    """Create an isolated API test application."""

    app = FastAPI()

    app.include_router(
        router,
        prefix="/api/v1",
    )

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


@pytest.fixture
def conversation_id():
    return uuid.uuid4()


@pytest.fixture
def conversation(conversation_id):
    now = datetime.now(timezone.utc)

    return {
        "id": conversation_id,
        "title": "Test Conversation",
        "summary": None,
        "created_at": now,
        "updated_at": now,
    }


# --------------------------------------------------
# Create conversation
# --------------------------------------------------


def test_create_conversation_success(
    client, db, conversation
):
    with patch(
        f"{MODULE}.conversation_service.create_conversation",
        return_value=conversation,
    ) as create:

        response = client.post(
            BASE_URL,
            json={"title": "Test Conversation"},
        )

    assert response.status_code == 201

    data = response.json()

    assert data["id"] == str(conversation["id"])
    assert data["title"] == "Test Conversation"
    assert data["summary"] is None

    create.assert_called_once_with(
        db=db,
        title="Test Conversation",
    )


def test_create_conversation_default_title(
    client, db, conversation
):
    conversation["title"] = "New Conversation"

    with patch(
        f"{MODULE}.conversation_service.create_conversation",
        return_value=conversation,
    ) as create:

        response = client.post(
            BASE_URL,
            json={},
        )

    assert response.status_code == 201
    assert response.json()["title"] == "New Conversation"

    create.assert_called_once_with(
        db=db,
        title="New Conversation",
    )


def test_create_conversation_strips_title(
    client, db, conversation
):
    with patch(
        f"{MODULE}.conversation_service.create_conversation",
        return_value=conversation,
    ) as create:

        response = client.post(
            BASE_URL,
            json={"title": "  Test Conversation  "},
        )

    assert response.status_code == 201

    create.assert_called_once_with(
        db=db,
        title="Test Conversation",
    )


@pytest.mark.parametrize(
    "title",
    ["", "   ", "A" * 256],
)
def test_create_conversation_invalid_title(
    client, title
):
    with patch(
        f"{MODULE}.conversation_service.create_conversation"
    ) as create:

        response = client.post(
            BASE_URL,
            json={"title": title},
        )

    assert response.status_code == 422
    create.assert_not_called()


# --------------------------------------------------
# List conversations
# --------------------------------------------------


def test_list_conversations_success(
    client, db, conversation
):
    with patch(
        f"{MODULE}.conversation_service.list_conversations",
        return_value={
            "conversations": [conversation],
            "total": 1,
            "limit": 20,
            "offset": 0,
        },
    ) as list_conversations:

        response = client.get(BASE_URL)

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 1
    assert len(data["conversations"]) == 1
    assert data["limit"] == 20
    assert data["offset"] == 0

    list_conversations.assert_called_once_with(
        db=db,
        limit=20,
        offset=0,
    )


def test_list_conversations_empty(client):
    with patch(
        f"{MODULE}.conversation_service.list_conversations",
        return_value={
            "conversations": [],
            "total": 0,
            "limit": 20,
            "offset": 0,
        },
    ):
        response = client.get(BASE_URL)

    assert response.status_code == 200
    assert response.json()["conversations"] == []
    assert response.json()["total"] == 0


def test_list_conversations_pagination(
    client, db, conversation
):
    with patch(
        f"{MODULE}.conversation_service.list_conversations",
        return_value={
            "conversations": [conversation],
            "total": 25,
            "limit": 10,
            "offset": 10,
        },
    ) as list_conversations:

        response = client.get(
            BASE_URL,
            params={"limit": 10, "offset": 10},
        )

    assert response.status_code == 200
    assert response.json()["limit"] == 10
    assert response.json()["offset"] == 10

    list_conversations.assert_called_once_with(
        db=db,
        limit=10,
        offset=10,
    )


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 101},
        {"offset": -1},
    ],
)
def test_list_conversations_invalid_pagination(
    client, params
):
    with patch(
        f"{MODULE}.conversation_service.list_conversations"
    ) as list_conversations:

        response = client.get(
            BASE_URL,
            params=params,
        )

    assert response.status_code == 422
    list_conversations.assert_not_called()


# --------------------------------------------------
# Get conversation
# --------------------------------------------------


def test_get_conversation_success(
    client, db, conversation_id, conversation
):
    with patch(
        f"{MODULE}.conversation_service.get_conversation",
        return_value=conversation,
    ) as get_conversation:

        response = client.get(
            f"{BASE_URL}/{conversation_id}"
        )

    assert response.status_code == 200
    assert response.json()["id"] == str(conversation_id)

    get_conversation.assert_called_once_with(
        db=db,
        conversation_id=conversation_id,
    )


def test_get_conversation_not_found(
    client, conversation_id
):
    with patch(
        f"{MODULE}.conversation_service.get_conversation",
        side_effect=ConversationNotFoundError(
            "Conversation not found."
        ),
    ):
        response = client.get(
            f"{BASE_URL}/{conversation_id}"
        )

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Conversation not found."
    )


def test_get_conversation_invalid_uuid(client):
    with patch(
        f"{MODULE}.conversation_service.get_conversation"
    ) as get_conversation:

        response = client.get(
            f"{BASE_URL}/invalid-uuid"
        )

    assert response.status_code == 422
    get_conversation.assert_not_called()


# --------------------------------------------------
# Update conversation
# --------------------------------------------------


def test_update_conversation_success(
    client, db, conversation_id, conversation
):
    conversation["title"] = "Updated Title"

    with patch(
        f"{MODULE}.conversation_service.update_conversation",
        return_value=conversation,
    ) as update:

        response = client.patch(
            f"{BASE_URL}/{conversation_id}",
            json={"title": "Updated Title"},
        )

    assert response.status_code == 200
    assert response.json()["title"] == "Updated Title"

    update.assert_called_once_with(
        db=db,
        conversation_id=conversation_id,
        title="Updated Title",
    )


def test_update_conversation_not_found(
    client, conversation_id
):
    with patch(
        f"{MODULE}.conversation_service.update_conversation",
        side_effect=ConversationNotFoundError(
            "Conversation not found."
        ),
    ):
        response = client.patch(
            f"{BASE_URL}/{conversation_id}",
            json={"title": "Updated Title"},
        )

    assert response.status_code == 404


@pytest.mark.parametrize(
    "payload",
    [
        {"title": ""},
        {"title": "   "},
        {"title": "A" * 256},
        {},
    ],
)
def test_update_conversation_invalid_title(
    client, conversation_id, payload
):
    with patch(
        f"{MODULE}.conversation_service.update_conversation"
    ) as update:

        response = client.patch(
            f"{BASE_URL}/{conversation_id}",
            json=payload,
        )

    assert response.status_code == 422
    update.assert_not_called()


# --------------------------------------------------
# Delete conversation
# --------------------------------------------------


def test_delete_conversation_success(
    client, db, conversation_id
):
    with patch(
        f"{MODULE}.conversation_service.delete_conversation",
        return_value=True,
    ) as delete:

        response = client.delete(
            f"{BASE_URL}/{conversation_id}"
        )

    assert response.status_code == 204
    assert response.content == b""

    delete.assert_called_once_with(
        db=db,
        conversation_id=conversation_id,
    )


def test_delete_conversation_not_found(
    client, conversation_id
):
    with patch(
        f"{MODULE}.conversation_service.delete_conversation",
        side_effect=ConversationNotFoundError(
            "Conversation not found."
        ),
    ):
        response = client.delete(
            f"{BASE_URL}/{conversation_id}"
        )

    assert response.status_code == 404


# --------------------------------------------------
# Conversation messages
# --------------------------------------------------


def test_get_messages_success(
    client, db, conversation_id
):
    now = datetime.now(timezone.utc)

    messages = [
        {
            "id": uuid.uuid4(),
            "conversation_id": conversation_id,
            "role": "user",
            "content": "What is RAG?",
            "sources": None,
            "model_name": None,
            "created_at": now,
        },
        {
            "id": uuid.uuid4(),
            "conversation_id": conversation_id,
            "role": "assistant",
            "content": "Retrieval-Augmented Generation.",
            "sources": [
                {
                    "filename": "sample_ai.pdf",
                    "page_number": 1,
                }
            ],
            "model_name": "qwen2.5:1.5b",
            "created_at": now,
        },
    ]

    with patch(
        f"{MODULE}.conversation_service.get_messages",
        return_value={
            "conversation_id": conversation_id,
            "messages": messages,
            "total": 2,
            "limit": 50,
            "offset": 0,
        },
    ) as get_messages:

        response = client.get(
            f"{BASE_URL}/{conversation_id}/messages"
        )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 2
    assert data["messages"][0]["role"] == "user"
    assert data["messages"][1]["role"] == "assistant"

    assert data["messages"][1]["sources"][0][
        "filename"
    ] == "sample_ai.pdf"

    get_messages.assert_called_once_with(
        db=db,
        conversation_id=conversation_id,
        limit=50,
        offset=0,
    )


def test_get_messages_empty(
    client, conversation_id
):
    with patch(
        f"{MODULE}.conversation_service.get_messages",
        return_value={
            "conversation_id": conversation_id,
            "messages": [],
            "total": 0,
            "limit": 50,
            "offset": 0,
        },
    ):
        response = client.get(
            f"{BASE_URL}/{conversation_id}/messages"
        )

    assert response.status_code == 200
    assert response.json()["messages"] == []
    assert response.json()["total"] == 0


def test_get_messages_not_found(
    client, conversation_id
):
    with patch(
        f"{MODULE}.conversation_service.get_messages",
        side_effect=ConversationNotFoundError(
            "Conversation not found."
        ),
    ):
        response = client.get(
            f"{BASE_URL}/{conversation_id}/messages"
        )

    assert response.status_code == 404


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 101},
        {"offset": -1},
    ],
)
def test_get_messages_invalid_pagination(
    client, conversation_id, params
):
    with patch(
        f"{MODULE}.conversation_service.get_messages"
    ) as get_messages:

        response = client.get(
            f"{BASE_URL}/{conversation_id}/messages",
            params=params,
        )

    assert response.status_code == 422
    get_messages.assert_not_called()


# --------------------------------------------------
# Conversational RAG
# --------------------------------------------------


def test_ask_question_success(
    client, db, conversation_id
):
    message_id = uuid.uuid4()

    result = {
        "conversation_id": conversation_id,
        "message_id": message_id,
        "question": "What is RAG?",
        "answer": "Retrieval-Augmented Generation.",
        "sources": [
            {
                "filename": "sample_ai.pdf",
                "page_number": 1,
                "similarity_score": 0.85,
            }
        ],
        "total_sources": 1,
        "status": "success",
    }

    with patch(
        f"{MODULE}.conversation_service.ask",
        return_value=result,
    ) as ask:

        response = client.post(
            f"{BASE_URL}/{conversation_id}/ask",
            json={
                "question": "What is RAG?",
                "top_k": 3,
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["conversation_id"] == str(conversation_id)
    assert data["message_id"] == str(message_id)
    assert data["status"] == "success"
    assert data["total_sources"] == 1
    assert data["answer"] == (
        "Retrieval-Augmented Generation."
    )

    ask.assert_called_once_with(
        db=db,
        conversation_id=conversation_id,
        question="What is RAG?",
        top_k=3,
    )


def test_ask_question_default_top_k(
    client, db, conversation_id
):
    with patch(
        f"{MODULE}.conversation_service.ask",
        return_value={
            "conversation_id": conversation_id,
            "message_id": uuid.uuid4(),
            "question": "What is RAG?",
            "answer": "RAG explanation.",
            "sources": [],
            "total_sources": 0,
            "status": "success",
        },
    ) as ask:

        response = client.post(
            f"{BASE_URL}/{conversation_id}/ask",
            json={"question": "What is RAG?"},
        )

    assert response.status_code == 200

    ask.assert_called_once_with(
        db=db,
        conversation_id=conversation_id,
        question="What is RAG?",
        top_k=3,
    )


def test_ask_question_no_context(
    client, conversation_id
):
    with patch(
        f"{MODULE}.conversation_service.ask",
        return_value={
            "conversation_id": conversation_id,
            "message_id": uuid.uuid4(),
            "question": "What is the capital of Japan?",
            "answer": "Insufficient document information.",
            "sources": [],
            "total_sources": 0,
            "status": "no_context",
        },
    ):
        response = client.post(
            f"{BASE_URL}/{conversation_id}/ask",
            json={
                "question": "What is the capital of Japan?"
            },
        )

    assert response.status_code == 200
    assert response.json()["status"] == "no_context"
    assert response.json()["sources"] == []
    assert response.json()["total_sources"] == 0


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "A" * 2001},
        {"question": "What is RAG?", "top_k": 0},
        {"question": "What is RAG?", "top_k": 11},
        {},
    ],
)
def test_ask_question_invalid_input(
    client, conversation_id, payload
):
    with patch(
        f"{MODULE}.conversation_service.ask"
    ) as ask:

        response = client.post(
            f"{BASE_URL}/{conversation_id}/ask",
            json=payload,
        )

    assert response.status_code == 422
    ask.assert_not_called()


def test_ask_question_invalid_uuid(client):
    with patch(
        f"{MODULE}.conversation_service.ask"
    ) as ask:

        response = client.post(
            f"{BASE_URL}/invalid-uuid/ask",
            json={"question": "What is RAG?"},
        )

    assert response.status_code == 422
    ask.assert_not_called()


# --------------------------------------------------
# API error handling
# --------------------------------------------------


def test_ask_conversation_not_found(
    client, conversation_id
):
    with patch(
        f"{MODULE}.conversation_service.ask",
        side_effect=ConversationNotFoundError(
            "Conversation not found."
        ),
    ):
        response = client.post(
            f"{BASE_URL}/{conversation_id}/ask",
            json={"question": "What is RAG?"},
        )

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Conversation not found."
    )


def test_ask_service_validation_error(
    client, conversation_id
):
    with patch(
        f"{MODULE}.conversation_service.ask",
        side_effect=ValueError("Invalid question."),
    ):
        response = client.post(
            f"{BASE_URL}/{conversation_id}/ask",
            json={"question": "What is RAG?"},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid question."


def test_ask_llm_unavailable(
    client, conversation_id
):
    with patch(
        f"{MODULE}.conversation_service.ask",
        side_effect=LLMServiceError(
            "Ollama unavailable"
        ),
    ):
        response = client.post(
            f"{BASE_URL}/{conversation_id}/ask",
            json={"question": "What is RAG?"},
        )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Local language model is unavailable."
    )


def test_ask_unexpected_error(
    client, conversation_id
):
    with patch(
        f"{MODULE}.conversation_service.ask",
        side_effect=RuntimeError(
            "Unexpected internal error"
        ),
    ):
        response = client.post(
            f"{BASE_URL}/{conversation_id}/ask",
            json={"question": "What is RAG?"},
        )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Failed to generate conversation answer."
    )

    assert "Unexpected internal error" not in response.text
