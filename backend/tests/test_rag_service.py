
from unittest.mock import MagicMock, patch

import pytest

from backend.app.services.rag_service import RAGService


MODULE = "backend.app.services.rag_service"


@pytest.fixture
def service():
    return RAGService()


@pytest.fixture
def db():
    return MagicMock()


@pytest.fixture
def sample_chunk():
    return {
        "chunk_id": "chunk-1",
        "document_id": "document-1",
        "filename": "sample_ai.pdf",
        "chunk_index": 0,
        "page_number": 1,
        "content": "RAG combines retrieval and generation.",
        "similarity_score": 0.85,
    }


# Test 1: Successful answer generation
def test_successful_answer(service, db, sample_chunk):
    with patch(
        f"{MODULE}.vector_retriever.search",
        return_value=[sample_chunk],
    ), patch(
        f"{MODULE}.llm_service.generate",
        return_value="RAG combines retrieval and generation.",
    ) as mock_llm:

        result = service.generate_answer(db, "What is RAG?")

        assert result["status"] == "success"
        assert result["total_sources"] == 1
        assert result["answer"] == (
            "RAG combines retrieval and generation."
        )
        mock_llm.assert_called_once()


# Test 2: Empty question
def test_empty_question(service, db):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        service.generate_answer(db, "")


# Test 3: Whitespace-only question
def test_whitespace_question(service, db):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        service.generate_answer(db, "   ")


# Test 4 and 5: Invalid top_k values
@pytest.mark.parametrize("top_k", [0, 11])
def test_invalid_top_k(service, db, top_k):
    with pytest.raises(ValueError, match="top_k must be between"):
        service.generate_answer(
            db,
            "What is RAG?",
            top_k=top_k,
        )


# Test 6: No retrieved documents
def test_no_documents(service, db):
    with patch(
        f"{MODULE}.vector_retriever.search",
        return_value=[],
    ), patch(
        f"{MODULE}.llm_service.generate"
    ) as mock_llm:

        result = service.generate_answer(db, "What is RAG?")

        assert result["status"] == "no_context"
        assert result["sources"] == []
        assert result["total_sources"] == 0
        mock_llm.assert_not_called()


# Test 7: Irrelevant document filtering
def test_irrelevant_documents(service, db, sample_chunk):
    sample_chunk["similarity_score"] = 0.0134

    with patch(
        f"{MODULE}.vector_retriever.search",
        return_value=[sample_chunk],
    ), patch(
        f"{MODULE}.llm_service.generate"
    ) as mock_llm:

        result = service.generate_answer(
            db,
            "What is the capital of Japan?",
        )

        assert result["status"] == "no_context"
        assert result["sources"] == []
        assert result["total_sources"] == 0
        mock_llm.assert_not_called()


# Test 8: Mixed relevant and irrelevant chunks
def test_mixed_relevance(service, db, sample_chunk):
    irrelevant_chunk = {
        **sample_chunk,
        "chunk_id": "chunk-2",
        "content": "Unrelated information.",
        "similarity_score": 0.05,
    }

    with patch(
        f"{MODULE}.vector_retriever.search",
        return_value=[sample_chunk, irrelevant_chunk],
    ), patch(
        f"{MODULE}.llm_service.generate",
        return_value="RAG explanation.",
    ):

        result = service.generate_answer(db, "What is RAG?")

        assert result["status"] == "success"
        assert result["total_sources"] == 1
        assert result["sources"][0]["chunk_id"] == "chunk-1"


# Test 9: Similarity threshold boundary
def test_similarity_threshold(service, db, sample_chunk):
    sample_chunk["similarity_score"] = 0.25

    with patch(
        f"{MODULE}.vector_retriever.search",
        return_value=[sample_chunk],
    ), patch(
        f"{MODULE}.llm_service.generate",
        return_value="RAG explanation.",
    ):

        result = service.generate_answer(db, "What is RAG?")

        assert result["status"] == "success"
        assert result["total_sources"] == 1


# Test 10: Empty LLM response
def test_empty_llm_response(service, db, sample_chunk):
    with patch(
        f"{MODULE}.vector_retriever.search",
        return_value=[sample_chunk],
    ), patch(
        f"{MODULE}.llm_service.generate",
        return_value="",
    ):

        with pytest.raises(RuntimeError, match="empty answer"):
            service.generate_answer(db, "What is RAG?")


# Test 11: LLM execution failure
def test_llm_failure(service, db, sample_chunk):
    with patch(
        f"{MODULE}.vector_retriever.search",
        return_value=[sample_chunk],
    ), patch(
        f"{MODULE}.llm_service.generate",
        side_effect=RuntimeError("LLM unavailable"),
    ):

        with pytest.raises(RuntimeError, match="LLM unavailable"):
            service.generate_answer(db, "What is RAG?")


# Test 12: Retrieval failure
def test_retrieval_failure(service, db):
    with patch(
        f"{MODULE}.vector_retriever.search",
        side_effect=RuntimeError("Database unavailable"),
    ), patch(
        f"{MODULE}.llm_service.generate"
    ) as mock_llm:

        with pytest.raises(RuntimeError, match="Database unavailable"):
            service.generate_answer(db, "What is RAG?")

        mock_llm.assert_not_called()
