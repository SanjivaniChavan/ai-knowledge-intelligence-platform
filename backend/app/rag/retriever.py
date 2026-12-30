
import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models.document import Document
from backend.app.models.document_chunk import DocumentChunk
from backend.app.rag.embeddings import embedding_service


logger = logging.getLogger(__name__)


class VectorRetriever:
    """Retrieve relevant document chunks using vector similarity."""

    def search(
        self,
        db: Session,
        query: str,
        top_k: int = 5,
    ) -> list[dict]:
        """Perform semantic search using cosine similarity."""

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100.")

        query_embedding = embedding_service.generate_embedding(
            query.strip()
        )

        distance = DocumentChunk.embedding.cosine_distance(
            query_embedding
        )

        statement = (
            select(
                DocumentChunk,
                Document.filename,
                distance.label("distance"),
            )
            .join(
                Document,
                Document.id == DocumentChunk.document_id,
            )
            .where(Document.status == "indexed")
            .order_by(distance.asc())
            .limit(top_k)
        )

        results = db.execute(statement).all()

        retrieved_chunks = []

        for chunk, filename, cosine_distance in results:
            retrieved_chunks.append(
                {
                    "chunk_id": str(chunk.id),
                    "document_id": str(chunk.document_id),
                    "filename": filename,
                    "chunk_index": chunk.chunk_index,
                    "page_number": chunk.page_number,
                    "content": chunk.content,
                    "similarity_score": round(
                        1.0 - float(cosine_distance), 4
                    ),
                }
            )

        logger.info(
            "Retrieved %d relevant chunks",
            len(retrieved_chunks),
        )

        return retrieved_chunks


vector_retriever = VectorRetriever()
