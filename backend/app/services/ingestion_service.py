import logging
from uuid import UUID

from sqlalchemy.orm import Session

from backend.app.services.document_service import document_service
from backend.app.rag.chunking import text_chunker
from backend.app.rag.embeddings import embedding_service
from backend.app.repositories.chunk_repository import chunk_repository


logger = logging.getLogger(__name__)


class IngestionService:
    """Coordinate document processing and vector indexing."""

    def process_document(
        self,
        file_path: str,
    ) -> dict:
        """Extract text, generate chunks and create embeddings."""

        logger.info("Starting document processing")

        sections = document_service.extract_text(file_path)

        if not sections:
            raise ValueError(
                "No readable text found in the document."
            )

        chunks = text_chunker.chunk_document(sections)

        if not chunks:
            raise ValueError(
                "No chunks generated from the document."
            )

        texts = [
            chunk["content"]
            for chunk in chunks
        ]

        embeddings = embedding_service.generate_embeddings(
            texts
        )

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunk and embedding counts do not match."
            )

        total_characters = sum(
            len(section["content"])
            for section in sections
        )

        logger.info(
            "Document processed: %d sections, %d chunks",
            len(sections),
            len(chunks),
        )

        return {
            "chunks": chunks,
            "embeddings": embeddings,
            "total_sections": len(sections),
            "total_chunks": len(chunks),
            "total_characters": total_characters,
        }

    def persist_chunks(
        self,
        db: Session,
        document_id: UUID,
        processed_document: dict,
    ) -> int:
        """Persist processed chunks and their embeddings."""

        records = chunk_repository.create_chunks(
            db=db,
            document_id=document_id,
            chunks=processed_document["chunks"],
            embeddings=processed_document["embeddings"],
        )

        logger.info(
            "Prepared %d chunks for document %s",
            len(records),
            document_id,
        )

        return len(records)


ingestion_service = IngestionService()