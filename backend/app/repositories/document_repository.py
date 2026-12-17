from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models.document import Document


class DocumentRepository:

    def create(
        self,
        db: Session,
        *,
        filename: str,
        file_type: str,
        file_size: int,
        file_path: str,
        status: str = "extracted",
    ) -> Document:

        document = Document(
            filename=filename,
            file_type=file_type,
            file_size=file_size,
            file_path=file_path,
            status=status,
        )

        db.add(document)
        db.flush()
        db.refresh(document)

        return document

    def get_by_id(
        self,
        db: Session,
        document_id: UUID,
    ) -> Document | None:

        return db.get(Document, document_id)

    def get_all(
        self,
        db: Session,
        skip: int = 0,
        limit: int = 100,
    ) -> list[Document]:

        statement = (
            select(Document)
            .order_by(Document.created_at.desc())
            .offset(skip)
            .limit(limit)
        )

        return list(db.scalars(statement).all())


document_repository = DocumentRepository()