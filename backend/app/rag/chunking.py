import logging

logger = logging.getLogger(__name__)


class TextChunker:
    """Split document text into overlapping chunks."""

    def __init__(
        self,
        chunk_size: int = 150,
        chunk_overlap: int = 30,
    ):
        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "Chunk overlap must be smaller than chunk size."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str) -> list[str]:
        """Split text into overlapping word-based chunks."""

        if not text or not text.strip():
            return []

        words = text.split()
        chunks = []

        step = self.chunk_size - self.chunk_overlap

        for start in range(0, len(words), step):
            end = start + self.chunk_size

            chunk = " ".join(words[start:end])

            if chunk:
                chunks.append(chunk)

            if end >= len(words):
                break

        return chunks

    def chunk_document(self, sections: list[dict]) -> list[dict]:
        """Generate chunks while preserving document metadata."""

        document_chunks = []
        chunk_index = 0

        for section in sections:
            content = section.get("content", "")
            page_number = section.get("page_number")

            chunks = self.chunk_text(content)

            for chunk in chunks:
                document_chunks.append(
                    {
                        "chunk_index": chunk_index,
                        "content": chunk,
                        "page_number": page_number,
                    }
                )

                chunk_index += 1

        logger.info(
            "Generated %d document chunks",
            len(document_chunks),
        )

        return document_chunks


text_chunker = TextChunker()