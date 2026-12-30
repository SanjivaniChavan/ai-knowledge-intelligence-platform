
import pytest

from backend.app.rag.context_builder import ContextBuilder


@pytest.fixture
def builder():
    return ContextBuilder()


@pytest.fixture
def sample_result():
    return {
        "chunk_id": "chunk-001",
        "document_id": "doc-001",
        "filename": "sample_ai.pdf",
        "page_number": 1,
        "content": "RAG combines retrieval with language models.",
        "similarity_score": 0.85,
    }


def test_build_context(builder, sample_result):
    result = builder.build_context([sample_result])

    assert result["total_sources"] == 1
    assert "RAG combines retrieval" in result["context"]
    assert "[Source 1]" in result["context"]


def test_empty_results(builder):
    result = builder.build_context([])

    assert result["context"] == ""
    assert result["sources"] == []
    assert result["total_sources"] == 0


def test_duplicate_content(builder, sample_result):
    duplicate = sample_result.copy()
    duplicate["chunk_id"] = "chunk-002"

    result = builder.build_context(
        [sample_result, duplicate]
    )

    assert result["total_sources"] == 1


def test_empty_content(builder, sample_result):
    sample_result["content"] = "   "

    result = builder.build_context([sample_result])

    assert result["total_sources"] == 0


def test_source_metadata(builder, sample_result):
    result = builder.build_context([sample_result])

    source = result["sources"][0]

    assert source["source_number"] == 1
    assert source["filename"] == "sample_ai.pdf"
    assert source["page_number"] == 1
    assert source["chunk_id"] == "chunk-001"
    assert source["document_id"] == "doc-001"
    assert source["similarity_score"] == 0.85


def test_multiple_sources(builder, sample_result):
    second_result = sample_result.copy()
    second_result["chunk_id"] = "chunk-002"
    second_result["content"] = "Vector databases store embeddings."

    result = builder.build_context(
        [sample_result, second_result]
    )

    assert result["total_sources"] == 2
    assert "[Source 1]" in result["context"]
    assert "[Source 2]" in result["context"]


def test_context_length_limit(builder, sample_result):
    sample_result["content"] = "A" * 10000

    result = builder.build_context([sample_result])

    assert len(result["context"]) <= builder.max_context_chars
    assert result["total_sources"] == 1


def test_build_prompt(builder):
    question = "What is RAG?"
    context = "RAG combines retrieval and generation."

    prompt = builder.build_prompt(question, context)

    assert question in prompt
    assert context in prompt
    assert "DOCUMENT CONTEXT" in prompt
    assert "USER QUESTION" in prompt
    assert "ANSWER:" in prompt


def test_empty_question(builder):
    with pytest.raises(ValueError):
        builder.build_prompt("", "Valid context")


def test_whitespace_question(builder):
    with pytest.raises(ValueError):
        builder.build_prompt("   ", "Valid context")


def test_empty_context(builder):
    with pytest.raises(ValueError):
        builder.build_prompt("What is AI?", "")


def test_whitespace_context(builder):
    with pytest.raises(ValueError):
        builder.build_prompt("What is AI?", "   ")
