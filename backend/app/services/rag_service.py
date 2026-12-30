
import logging

from sqlalchemy.orm import Session

from backend.app.rag.retriever import vector_retriever
from backend.app.rag.context_builder import context_builder
from backend.app.services.llm_service import llm_service


logger = logging.getLogger(__name__)


class RAGService:
    """Coordinate retrieval and grounded answer generation."""

    MIN_SIMILARITY_SCORE = 0.25

    def generate_answer(
        self,
        db: Session,
        question: str,
        top_k: int = 3,
    ) -> dict:
        """Generate an answer using relevant document context."""

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty.")

        if not 1 <= top_k <= 10:
            raise ValueError("top_k must be between 1 and 10.")

        logger.info("Starting RAG answer generation")

        # Step 1: Retrieve document chunks
        results = vector_retriever.search(
            db,
            question,
            top_k=top_k,
        )

        # Step 2: Filter chunks by semantic relevance
        relevant_results = [
            result
            for result in results
            if result["similarity_score"]
            >= self.MIN_SIMILARITY_SCORE
        ]

        logger.info(
            "Retrieved %d chunks; retained %d relevant chunks",
            len(results),
            len(relevant_results),
        )

        # Step 3: Build context using relevant chunks only
        context_data = context_builder.build_context(
            relevant_results
        )

        context = context_data["context"]
        sources = context_data["sources"]

        # Step 4: Handle missing or insufficient context
        if not context.strip():
            logger.info(
                "No relevant document context available. "
                "Skipping LLM generation."
            )

            return {
                "question": question,
                "answer": (
                    "I could not find sufficient information "
                    "in the uploaded documents to answer "
                    "your question."
                ),
                "sources": [],
                "total_sources": 0,
                "status": "no_context",
            }

        # Step 5: Construct grounded prompt
        prompt = context_builder.build_prompt(
            question,
            context,
        )

        # Step 6: Generate answer using local LLM
        answer = llm_service.generate(prompt)

        if not answer or not answer.strip():
            raise RuntimeError(
                "The language model returned an empty answer."
            )

        logger.info(
            "RAG answer generated using %d sources",
            len(sources),
        )

        # Step 7: Return answer with source references
        return {
            "question": question,
            "answer": answer.strip(),
            "sources": sources,
            "total_sources": len(sources),
            "status": "success",
        }


rag_service = RAGService()
