
import pytest

from backend.app.rag.chunking import TextChunker


def test_short_text():
    chunker = TextChunker()

    text = "Artificial Intelligence enables intelligent systems."

    assert chunker.chunk_text(text) == [text]


def test_empty_text():
    chunker = TextChunker()

    assert chunker.chunk_text("") == []
    assert chunker.chunk_text("   ") == []


def test_long_text_chunking():
    chunker = TextChunker(
        chunk_size=5,
        chunk_overlap=2,
    )

    text = "one two three four five six seven eight nine ten"

    chunks = chunker.chunk_text(text)

    assert len(chunks) == 3

    assert chunks[0] == "one two three four five"
    assert chunks[1] == "four five six seven eight"
    assert chunks[2] == "seven eight nine ten"


def test_chunk_size_limit():
    chunker = TextChunker(
        chunk_size=10,
        chunk_overlap=2,
    )

    text = " ".join(["AI"] * 100)

    chunks = chunker.chunk_text(text)

    assert all(
        len(chunk.split()) <= 10
        for chunk in chunks
    )


def test_chunk_overlap():
    chunker = TextChunker(
        chunk_size=5,
        chunk_overlap=2,
    )

    text = "one two three four five six seven eight"

    chunks = chunker.chunk_text(text)

    assert chunks[0].split()[-2:] == chunks[1].split()[:2]


def test_document_metadata():
    chunker = TextChunker(
        chunk_size=5,
        chunk_overlap=2,
    )

    sections = [
        {
            "content": "Artificial intelligence and machine learning",
            "page_number": 1,
        },
        {
            "content": "Python is used for backend development",
            "page_number": 2,
        },
    ]

    chunks = chunker.chunk_document(sections)

    assert len(chunks) == 3

    assert chunks[0]["page_number"] == 1
    assert chunks[1]["page_number"] == 2
    assert chunks[2]["page_number"] == 2

    assert [
        chunk["chunk_index"]
        for chunk in chunks
    ] == [0, 1, 2]


def test_empty_document():
    chunker = TextChunker()

    assert chunker.chunk_document([]) == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=0)


def test_invalid_chunk_overlap():
    with pytest.raises(ValueError):
        TextChunker(
            chunk_size=10,
            chunk_overlap=10,
        )


def test_negative_chunk_overlap():
    with pytest.raises(ValueError):
        TextChunker(
            chunk_size=10,
            chunk_overlap=-1,
        )


def test_zero_overlap():
    chunker = TextChunker(
        chunk_size=3,
        chunk_overlap=0,
    )

    chunks = chunker.chunk_text(
        "one two three four five six"
    )

    assert chunks == [
        "one two three",
        "four five six",
    ]
