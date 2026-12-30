
import logging

from fastapi import APIRouter, HTTPException

from backend.app.db.database import SessionLocal
from backend.app.schemas.question import QuestionRequest
from backend.app.services.rag_service import rag_service


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/ask",
    tags=["Question Answering"],
)


@router.post("", status_code=200)
def ask_question(request: QuestionRequest):
    """Generate grounded answers from uploaded documents."""

    try:
        with SessionLocal() as db:
            result = rag_service.generate_answer(
                db=db,
                question=request.question,
                top_k=request.top_k,
            )

        return result

    except Exception as exc:
        logger.exception("Question answering failed")

        raise HTTPException(
            status_code=500,
            detail="Failed to generate an answer.",
        ) from exc
