import math

import pytest

from backend.app.rag.embeddings import embedding_service


def test_single_embedding():
    embedding = embedding_service.generate_embedding(
        "Artificial Intelligence"
    )

    assert isinstance(embedding, list)
    assert len(embedding) == 384


def test_embedding_values():
    embedding = embedding_service.generate_embedding(
        "Python programming"
    )

    assert all(
        isinstance(value, float)
        and math.isfinite(value)
        for value in embedding
    )


def test_batch_embeddings():
    texts = [
        "Artificial Intelligence",
        "Machine Learning",
        "PostgreSQL database",
    ]

    embeddings = embedding_service.generate_embeddings(texts)

    assert len(embeddings) == 3
    assert all(len(vector) == 384 for vector in embeddings)


def test_normalized_embedding():
    embedding = embedding_service.generate_embedding(
        "Natural Language Processing"
    )

    magnitude = math.sqrt(
        sum(value ** 2 for value in embedding)
    )

    assert magnitude == pytest.approx(1.0, abs=1e-5)


def test_empty_text():
    with pytest.raises(ValueError):
        embedding_service.generate_embedding("")


def test_whitespace_text():
    with pytest.raises(ValueError):
        embedding_service.generate_embedding("   ")


def test_empty_batch():
    assert embedding_service.generate_embeddings([]) == []


def test_invalid_batch_text():
    with pytest.raises(ValueError):
        embedding_service.generate_embeddings(
            ["Valid text", ""]
        )


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        embedding_service.generate_embeddings(
            ["Python programming"],
            batch_size=0,
        )


def test_semantic_similarity():
    texts = [
        "Artificial intelligence enables automation.",
        "AI helps automate tasks.",
        "Bananas are yellow fruits.",
    ]

    first, similar, unrelated = (
        embedding_service.generate_embeddings(texts)
    )

    similar_score = sum(
        a * b for a, b in zip(first, similar)
    )

    unrelated_score = sum(
        a * b for a, b in zip(first, unrelated)
    )

    assert similar_score > unrelated_score