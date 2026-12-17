import logging
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from backend.app.db.database import SessionLocal
from backend.app.repositories.document_repository import document_repository
from backend.app.services.file_service import file_service
from backend.app.services.document_service import document_service


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


def persist_document(metadata: dict) -> str:
    """Store document metadata in PostgreSQL."""

    with SessionLocal() as db:
        try:
            document = document_repository.create(
                db,
                filename=metadata["filename"],
                file_type=metadata["file_type"],
                file_size=metadata["file_size"],
                file_path=str(metadata["file_path"]),
                status="extracted",
            )

            document_id = str(document.id)

            db.commit()

            return document_id

        except Exception:
            db.rollback()
            raise


def cleanup_file(file_path: Path) -> None:
    """Remove a file after unsuccessful processing."""

    try:
        file_path.unlink(missing_ok=True)

    except OSError:
        logger.exception("Failed to clean up uploaded file")


@router.post("/upload", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
):
    """Upload, validate, extract and register a document."""

    metadata = await file_service.save_file(file)
    file_path = Path(metadata["file_path"])

    try:
        sections = await run_in_threadpool(
            document_service.extract_text,
            str(file_path),
        )

        total_characters = sum(
            len(section["content"])
            for section in sections
        )

    except ValueError as exc:
        cleanup_file(file_path)

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        cleanup_file(file_path)

        logger.exception("Document extraction failed")

        raise HTTPException(
            status_code=500,
            detail="Document processing failed.",
        ) from exc

    try:
        document_id = await run_in_threadpool(
            persist_document,
            metadata,
        )

    except Exception as exc:
        cleanup_file(file_path)

        logger.exception("Document database registration failed")

        raise HTTPException(
            status_code=500,
            detail="Failed to register document.",
        ) from exc

    logger.info(
        "Document registered successfully: %s",
        document_id,
    )

    return {
        "message": "Document processed successfully",
        "document_id": document_id,
        "filename": metadata["filename"],
        "stored_filename": metadata["stored_filename"],
        "file_type": metadata["file_type"],
        "file_size": metadata["file_size"],
        "status": "extracted",
        "total_sections": len(sections),
        "total_characters": total_characters,
    }