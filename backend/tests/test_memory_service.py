
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from backend.app.memory.memory_service import MemoryService


MODULE = "backend.app.memory.memory_service"


@pytest.fixture
def service():
    return MemoryService()


@pytest.fixture
def db():
    return MagicMock()


@pytest.fixture
def conversation_id():
    return uuid.uuid4()


def test_get_history_success(
    service, db, conversation_id
):
    messages = [
        SimpleNamespace(
            role="user",
            content="What is RAG?",
        ),
        SimpleNamespace(
            role="assistant",
            content="Retrieval-Augmented Generation.",
        ),
    ]

    with patch(
        f"{MODULE}.conversation_repository.get_by_id",
        return_value=MagicMock(),
    ), patch(
        f"{MODULE}.message_repository.get_recent_messages",
        return_value=messages,
    ) as get_messages:

        result = service.get_history(
            db, conversation_id
        )

    assert len(result) == 2
    assert result[0]["role"] == "user"
    assert result[1]["role"] == "assistant"

    get_messages.assert_called_once_with(
        db,
        conversation_id,
        limit=6,
    )


def test_get_history_conversation_not_found(
    service, db, conversation_id
):
    with patch(
        f"{MODULE}.conversation_repository.get_by_id",
        return_value=None,
    ):
        with pytest.raises(
            ValueError,
            match="Conversation not found",
        ):
            service.get_history(
                db, conversation_id
            )


@pytest.mark.parametrize("limit", [0, -1, 7])
def test_get_history_invalid_limit(
    service, db, conversation_id, limit
):
    with patch(
        f"{MODULE}.conversation_repository.get_by_id",
        return_value=MagicMock(),
    ):
        with pytest.raises(
            ValueError,
            match="Invalid conversation history limit",
        ):
            service.get_history(
                db,
                conversation_id,
                limit=limit,
            )


def test_get_history_empty(
    service, db, conversation_id
):
    with patch(
        f"{MODULE}.conversation_repository.get_by_id",
        return_value=MagicMock(),
    ), patch(
        f"{MODULE}.message_repository.get_recent_messages",
        return_value=[],
    ):
        result = service.get_history(
            db, conversation_id
        )

    assert result == []


def test_get_history_excludes_system_messages(
    service, db, conversation_id
):
    messages = [
        SimpleNamespace(
            role="system",
            content="System instruction",
        ),
        SimpleNamespace(
            role="user",
            content="Hello",
        ),
        SimpleNamespace(
            role="assistant",
            content="Hi",
        ),
    ]

    with patch(
        f"{MODULE}.conversation_repository.get_by_id",
        return_value=MagicMock(),
    ), patch(
        f"{MODULE}.message_repository.get_recent_messages",
        return_value=messages,
    ):
        result = service.get_history(
            db, conversation_id
        )

    assert len(result) == 2
    assert all(
        message["role"] != "system"
        for message in result
    )


def test_build_history_context_success(service):
    history = [
        {
            "role": "user",
            "content": "What is RAG?",
        },
        {
            "role": "assistant",
            "content": "RAG retrieves relevant documents.",
        },
    ]

    result = service.build_history_context(history)

    assert result == (
        "User: What is RAG?\n"
        "Assistant: RAG retrieves relevant documents."
    )


def test_build_history_context_empty(service):
    assert service.build_history_context([]) == ""


@pytest.mark.parametrize("limit", [0, -10])
def test_build_history_context_invalid_limit(
    service, limit
):
    with pytest.raises(
        ValueError,
        match="History character limit must be positive",
    ):
        service.build_history_context(
            [],
            max_characters=limit,
        )


def test_build_history_context_ignores_invalid_roles(
    service,
):
    history = [
        {
            "role": "system",
            "content": "Ignore this message",
        },
        {
            "role": "user",
            "content": "Hello",
        },
    ]

    result = service.build_history_context(history)

    assert result == "User: Hello"


def test_build_history_context_ignores_empty_content(
    service,
):
    history = [
        {
            "role": "user",
            "content": "   ",
        },
        {
            "role": "assistant",
            "content": "Hello",
        },
    ]

    result = service.build_history_context(history)

    assert result == "Assistant: Hello"


def test_build_history_context_character_limit(
    service,
):
    history = [
        {
            "role": "assistant",
            "content": "A" * 5000,
        },
    ]

    result = service.build_history_context(
        history,
        max_characters=100,
    )

    assert len(result) == 100
    assert result.startswith("Assistant: ")


def test_build_history_context_prioritizes_recent_messages(
    service,
):
    history = [
        {
            "role": "user",
            "content": "Old question " * 100,
        },
        {
            "role": "assistant",
            "content": "Recent answer",
        },
    ]

    result = service.build_history_context(
        history,
        max_characters=50,
    )

    assert result == "Assistant: Recent answer"
    assert len(result) <= 50


def test_get_memory_context(
    service, db, conversation_id
):
    history = [
        {
            "role": "user",
            "content": "What is AI?",
        },
        {
            "role": "assistant",
            "content": "Artificial Intelligence.",
        },
    ]

    with patch.object(
        service,
        "get_history",
        return_value=history,
    ) as get_history:

        result = service.get_memory_context(
            db, conversation_id
        )

    get_history.assert_called_once_with(
        db, conversation_id
    )

    assert result == (
        "User: What is AI?\n"
        "Assistant: Artificial Intelligence."
    )


def test_save_exchange_success(
    service, db, conversation_id
):
    user_id = uuid.uuid4()
    assistant_id = uuid.uuid4()

    sources = [
        {
            "filename": "sample_ai.pdf",
            "page_number": 1,
        }
    ]

    with patch(
        f"{MODULE}.conversation_repository.get_by_id",
        return_value=MagicMock(),
    ), patch(
        f"{MODULE}.message_repository.create",
        side_effect=[
            SimpleNamespace(id=user_id),
            SimpleNamespace(id=assistant_id),
        ],
    ) as create_message:

        result = service.save_exchange(
            db=db,
            conversation_id=conversation_id,
            question="  What is RAG?  ",
            answer="  Retrieval-Augmented Generation.  ",
            sources=sources,
            model_name="qwen2.5:1.5b",
        )

    assert result["user_message_id"] == user_id
    assert result["assistant_message_id"] == assistant_id

    assert create_message.call_count == 2

    user_call = create_message.call_args_list[0].kwargs
    assistant_call = create_message.call_args_list[1].kwargs

    assert user_call["role"] == "user"
    assert user_call["content"] == "What is RAG?"
    assert user_call["conversation_id"] == conversation_id

    assert assistant_call["role"] == "assistant"
    assert assistant_call["content"] == (
        "Retrieval-Augmented Generation."
    )
    assert assistant_call["conversation_id"] == conversation_id
    assert assistant_call["sources"] == sources
    assert assistant_call["model_name"] == "qwen2.5:1.5b"


def test_save_exchange_conversation_not_found(
    service, db, conversation_id
):
    with patch(
        f"{MODULE}.conversation_repository.get_by_id",
        return_value=None,
    ), patch(
        f"{MODULE}.message_repository.create",
    ) as create_message:

        with pytest.raises(
            ValueError,
            match="Conversation not found",
        ):
            service.save_exchange(
                db,
                conversation_id,
                "Question",
                "Answer",
            )

    create_message.assert_not_called()


@pytest.mark.parametrize(
    "question, answer",
    [
        ("", "Answer"),
        ("Question", ""),
        ("   ", "Answer"),
        ("Question", "   "),
    ],
)
def test_save_exchange_invalid_content(
    service,
    db,
    conversation_id,
    question,
    answer,
):
    with patch(
        f"{MODULE}.conversation_repository.get_by_id",
        return_value=MagicMock(),
    ), patch(
        f"{MODULE}.message_repository.create",
    ) as create_message:

        with pytest.raises(
            ValueError,
            match="Question and answer cannot be empty",
        ):
            service.save_exchange(
                db,
                conversation_id,
                question,
                answer,
            )

    create_message.assert_not_called()
