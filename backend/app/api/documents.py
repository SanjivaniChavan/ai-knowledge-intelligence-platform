
import logging
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from backend.app.db.database import SessionLocal
from backend.app.repositories.document_repository import document_repository
from backend.app.services.file_service import file_service
from backend.app.services.ingestion_service import ingestion_service


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


def persist_document(
    metadata: dict,
    processed_document: dict,
) -> tuple[str, int]:
    """Persist document metadata, chunks and embeddings."""

    with SessionLocal() as db:
        try:
            document = document_repository.create(
                db,
                filename=metadata["filename"],
                file_type=metadata["file_type"],
                file_size=metadata["file_size"],
                file_path=str(metadata["file_path"]),
                status="indexed",
            )

            document_id = document.id

            total_chunks = ingestion_service.persist_chunks(
                db=db,
                document_id=document_id,
                processed_document=processed_document,
            )

            db.commit()

            return str(document_id), total_chunks

        except Exception:
            db.rollback()
            raise


def cleanup_file(file_path: Path) -> None:
    """Remove a file after unsuccessful processing."""

    try:
        file_path.unlink(missing_ok=True)

    except OSError:
        logger.exception(
            "Failed to clean up uploaded file"
        )


@router.post("/upload", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
):
    """Upload, process and index a document."""

    metadata = await file_service.save_file(file)
    file_path = Path(metadata["file_path"])

    try:
        processed_document = await run_in_threadpool(
            ingestion_service.process_document,
            str(file_path),
        )

    except ValueError as exc:
        cleanup_file(file_path)

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        cleanup_file(file_path)

        logger.exception("Document processing failed")

        raise HTTPException(
            status_code=500,
            detail="Document processing failed.",
        ) from exc

    try:
        document_id, total_chunks = await run_in_threadpool(
            persist_document,
            metadata,
            processed_document,
        )

    except Exception as exc:
        cleanup_file(file_path)

        logger.exception("Document indexing failed")

        raise HTTPException(
            status_code=500,
            detail="Failed to index document.",
        ) from exc

    logger.info(
        "Document indexed successfully: %s, chunks: %d",
        document_id,
        total_chunks,
    )

    return {
        "message": "Document indexed successfully",
        "document_id": document_id,
        "filename": metadata["filename"],
        "stored_filename": metadata["stored_filename"],
        "file_type": metadata["file_type"],
        "file_size": metadata["file_size"],
        "status": "indexed",
        "total_sections": processed_document["total_sections"],
        "total_chunks": total_chunks,
        "total_characters": processed_document["total_characters"],
        "embedding_dimensions": len(
            processed_document["embeddings"][0]
        ),
    }
