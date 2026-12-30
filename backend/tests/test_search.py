
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app


client = TestClient(app)

SEARCH_URL = "/api/v1/search"


@pytest.fixture
def sample_result():
    return {
        "chunk_id": str(uuid4()),
        "document_id": str(uuid4()),
        "filename": "sample_ai.pdf",
        "chunk_index": 0,
        "page_number": 1,
        "content": "RAG combines retrieval with generation.",
        "similarity_score": 0.85,
    }


def test_successful_search(sample_result):
    with patch(
        "backend.app.api.search.vector_retriever.search",
        return_value=[sample_result],
    ):
        response = client.post(
            SEARCH_URL,
            json={
                "query": "What is RAG?",
                "top_k": 5,
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["query"] == "What is RAG?"
    assert data["total_results"] == 1
    assert data["results"][0]["filename"] == "sample_ai.pdf"
    assert data["results"][0]["similarity_score"] == 0.85


def test_empty_query():
    response = client.post(
        SEARCH_URL,
        json={"query": "", "top_k": 5},
    )

    assert response.status_code == 422


def test_whitespace_query():
    response = client.post(
        SEARCH_URL,
        json={"query": "   ", "top_k": 5},
    )

    assert response.status_code == 422


def test_missing_query():
    response = client.post(
        SEARCH_URL,
        json={"top_k": 5},
    )

    assert response.status_code == 422


def test_invalid_top_k_zero():
    response = client.post(
        SEARCH_URL,
        json={"query": "Artificial Intelligence", "top_k": 0},
    )

    assert response.status_code == 422


def test_invalid_top_k_maximum():
    response = client.post(
        SEARCH_URL,
        json={"query": "Artificial Intelligence", "top_k": 101},
    )

    assert response.status_code == 422


def test_query_length_limit():
    response = client.post(
        SEARCH_URL,
        json={"query": "a" * 2001},
    )

    assert response.status_code == 422


def test_default_top_k():
    with patch(
        "backend.app.api.search.vector_retriever.search",
        return_value=[],
    ) as mock_search:

        response = client.post(
            SEARCH_URL,
            json={"query": "What is AI?"},
        )

    assert response.status_code == 200
    assert mock_search.call_args.kwargs["top_k"] == 5


def test_no_search_results():
    with patch(
        "backend.app.api.search.vector_retriever.search",
        return_value=[],
    ):
        response = client.post(
            SEARCH_URL,
            json={"query": "Unknown topic"},
        )

    assert response.status_code == 200
    assert response.json()["total_results"] == 0
    assert response.json()["results"] == []


def test_search_internal_error():
    with patch(
        "backend.app.api.search.vector_retriever.search",
        side_effect=RuntimeError("Search failure"),
    ):
        response = client.post(
            SEARCH_URL,
            json={"query": "What is AI?"},
        )

    assert response.status_code == 500
    assert response.json()["detail"] == "Semantic search failed."
