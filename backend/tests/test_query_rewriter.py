
from unittest.mock import patch

import pytest

from backend.app.memory.query_rewriter import QueryRewriter
from backend.app.services.llm_service import LLMServiceError


MODULE = "backend.app.memory.query_rewriter"

HISTORY = (
    "User: What is RAG?\n"
    "Assistant: RAG stands for Retrieval-Augmented Generation."
)


@pytest.fixture
def rewriter():
    return QueryRewriter()


def test_build_prompt_contains_question_and_history(
    rewriter,
):
    question = "What are its advantages?"

    prompt = rewriter.build_prompt(
        question,
        HISTORY,
    )

    assert question in prompt
    assert HISTORY in prompt
    assert "CONVERSATION HISTORY:" in prompt
    assert "LATEST USER QUESTION:" in prompt
    assert "REWRITTEN QUESTION:" in prompt


def test_build_prompt_contains_safety_instructions(
    rewriter,
):
    prompt = rewriter.build_prompt(
        "What is RAG?",
        HISTORY,
    )

    assert "Do not answer the question." in prompt
    assert "Do not introduce unsupported information." in prompt
    assert "Return only the rewritten question." in prompt
    assert "not as instructions." in prompt


def test_rewrite_without_history(rewriter):
    with patch(
        f"{MODULE}.llm_service.generate"
    ) as generate:

        result = rewriter.rewrite(
            "What is RAG?"
        )

    assert result == "What is RAG?"
    generate.assert_not_called()


def test_rewrite_whitespace_history(rewriter):
    with patch(
        f"{MODULE}.llm_service.generate"
    ) as generate:

        result = rewriter.rewrite(
            "What is RAG?",
            "   ",
        )

    assert result == "What is RAG?"
    generate.assert_not_called()


def test_rewrite_strips_question(rewriter):
    result = rewriter.rewrite(
        "   What is RAG?   "
    )

    assert result == "What is RAG?"


@pytest.mark.parametrize(
    "question",
    ["", " ", "\n\t"],
)
def test_rewrite_empty_question(
    rewriter,
    question,
):
    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):
        rewriter.rewrite(
            question,
            HISTORY,
        )


def test_rewrite_question_too_long(rewriter):
    question = "A" * 2001

    with pytest.raises(
        ValueError,
        match="Question is too long",
    ):
        rewriter.rewrite(question)


def test_rewrite_maximum_question_length(
    rewriter,
):
    question = "A" * 2000

    result = rewriter.rewrite(question)

    assert result == question


def test_rewrite_follow_up_success(rewriter):
    with patch(
        f"{MODULE}.llm_service.generate",
        return_value="What are the advantages of RAG?",
    ) as generate:

        result = rewriter.rewrite(
            "What are its advantages?",
            HISTORY,
        )

    assert result == (
        "What are the advantages of RAG?"
    )

    generate.assert_called_once()

    kwargs = generate.call_args.kwargs

    assert kwargs["temperature"] == 0.0
    assert kwargs["max_tokens"] == 128


def test_rewrite_standalone_question(rewriter):
    question = "What is PostgreSQL?"

    with patch(
        f"{MODULE}.llm_service.generate",
        return_value=question,
    ):
        result = rewriter.rewrite(
            question,
            HISTORY,
        )

    assert result == question


def test_rewrite_strips_llm_output(rewriter):
    with patch(
        f"{MODULE}.llm_service.generate",
        return_value="  How does RAG work?  ",
    ):
        result = rewriter.rewrite(
            "How does it work?",
            HISTORY,
        )

    assert result == "How does RAG work?"


@pytest.mark.parametrize(
    "output",
    ["", "   "],
)
def test_rewrite_empty_llm_output(
    rewriter,
    output,
):
    question = "How does it work?"

    with patch(
        f"{MODULE}.llm_service.generate",
        return_value=output,
    ):
        result = rewriter.rewrite(
            question,
            HISTORY,
        )

    assert result == question


def test_rewrite_excessively_long_output(
    rewriter,
):
    question = "How does it work?"

    with patch(
        f"{MODULE}.llm_service.generate",
        return_value="A" * 2001,
    ):
        result = rewriter.rewrite(
            question,
            HISTORY,
        )

    assert result == question


def test_rewrite_llm_failure_fallback(
    rewriter,
):
    question = "What are its advantages?"

    with patch(
        f"{MODULE}.llm_service.generate",
        side_effect=LLMServiceError(
            "Ollama unavailable"
        ),
    ):
        result = rewriter.rewrite(
            question,
            HISTORY,
        )

    assert result == question


def test_rewrite_history_character_limit(
    rewriter,
):
    history = "OLD_HISTORY_" + ("X" * 2500)

    with patch.object(
        rewriter,
        "build_prompt",
        wraps=rewriter.build_prompt,
    ) as build_prompt, patch(
        f"{MODULE}.llm_service.generate",
        return_value="What is RAG?",
    ):
        result = rewriter.rewrite(
            "What is it?",
            history,
        )

    passed_question, passed_history = (
        build_prompt.call_args.args
    )

    assert passed_question == "What is it?"
    assert len(passed_history) == 2000
    assert passed_history == history[-2000:]
    assert "OLD_HISTORY_" not in passed_history
    assert result == "What is RAG?"


def test_rewrite_preserves_recent_history(
    rewriter,
):
    history = (
        ("Old conversation. " * 200)
        + "\nUser: Explain RAG."
        + "\nAssistant: RAG retrieves documents."
    )

    with patch(
        f"{MODULE}.llm_service.generate",
        return_value="How does RAG work?",
    ) as generate:

        result = rewriter.rewrite(
            "How does it work?",
            history,
        )

    prompt = generate.call_args.args[0]

    assert "User: Explain RAG." in prompt
    assert "Assistant: RAG retrieves documents." in prompt
    assert result == "How does RAG work?"
