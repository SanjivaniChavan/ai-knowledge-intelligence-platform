import logging
from uuid import UUID, uuid4

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from backend.app.models.document_chunk import DocumentChunk


logger = logging.getLogger(__name__)


class ChunkRepository:
    """Manage document chunks and vector embeddings."""

    def create_chunks(
        self,
        db: Session,
        document_id: UUID,
        chunks: list[dict],
        embeddings: list[list[float]],
    ) -> list[DocumentChunk]:
        """Store document chunks with their embeddings."""

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunk and embedding counts must match."
            )

        if not chunks:
            return []

        records = []

        for chunk, embedding in zip(chunks, embeddings):

            if len(embedding) != 384:
                raise ValueError(
                    "Embedding must contain 384 dimensions."
                )

            record = DocumentChunk(
                id=uuid4(),
                document_id=document_id,
                chunk_index=chunk["chunk_index"],
                content=chunk["content"],
                page_number=chunk.get("page_number"),
                embedding=embedding,
            )

            records.append(record)

        db.add_all(records)
        db.flush()

        logger.info(
            "Prepared %d chunks for document %s",
            len(records),
            document_id,
        )

        return records

    def get_chunks_by_document(
        self,
        db: Session,
        document_id: UUID,
    ) -> list[DocumentChunk]:
        """Retrieve all chunks belonging to a document."""

        statement = (
            select(DocumentChunk)
            .where(
                DocumentChunk.document_id == document_id
            )
            .order_by(DocumentChunk.chunk_index)
        )

        return list(
            db.scalars(statement).all()
        )

    def delete_chunks_by_document(
        self,
        db: Session,
        document_id: UUID,
    ) -> int:
        """Delete all chunks belonging to a document."""

        statement = delete(DocumentChunk).where(
            DocumentChunk.document_id == document_id
        )

        result = db.execute(statement)
        db.flush()

        return result.rowcount


chunk_repository = ChunkRepository()