
import logging

from fastapi import APIRouter, HTTPException

from backend.app.db.database import SessionLocal
from backend.app.rag.retriever import vector_retriever
from backend.app.schemas.search import (
    SearchRequest,
    SearchResponse,
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/search",
    tags=["Semantic Search"],
)


@router.post(
    "",
    response_model=SearchResponse,
    status_code=200,
)
def search_documents(
    request: SearchRequest,
) -> SearchResponse:
    """Search indexed documents using semantic similarity."""

    try:
        with SessionLocal() as db:
            results = vector_retriever.search(
                db=db,
                query=request.query,
                top_k=request.top_k,
            )

        logger.info(
            "Semantic search returned %d results",
            len(results),
        )

        return SearchResponse(
            query=request.query,
            total_results=len(results),
            results=results,
        )

    except Exception as exc:
        logger.exception("Semantic search failed")

        raise HTTPException(
            status_code=500,
            detail="Semantic search failed.",
        ) from exc
