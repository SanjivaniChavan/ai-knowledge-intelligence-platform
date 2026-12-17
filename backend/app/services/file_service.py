
import uuid
from pathlib import Path

import aiofiles
from fastapi import UploadFile, HTTPException

from backend.app.core.config import settings


class FileService:
    """Handle document validation and local file storage."""

    def __init__(self):
        self.upload_dir = Path(settings.UPLOAD_DIR)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

        self.max_file_size = (
            settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        )

        self.allowed_extensions = {
            extension.lower()
            for extension in settings.ALLOWED_FILE_TYPES
        }

    def validate_file_extension(self, filename: str) -> str:
        """Validate the uploaded document extension."""

        extension = Path(filename).suffix.lower()

        if extension not in self.allowed_extensions:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported file format: {extension}",
            )

        return extension

    async def save_file(self, file: UploadFile) -> dict:
        """Validate and asynchronously store an uploaded file."""

        original_filename = (
            file.filename or ""
        ).replace("\\", "/").split("/")[-1]

        file_path = None
        created = False
        completed = False

        try:
            if not original_filename:
                raise HTTPException(
                    status_code=400,
                    detail="Filename is required.",
                )

            extension = self.validate_file_extension(
                original_filename
            )

            unique_filename = f"{uuid.uuid4()}{extension}"
            file_path = self.upload_dir / unique_filename

            file_size = 0
            await file.seek(0)

            async with aiofiles.open(file_path, "xb") as output:
                created = True

                while chunk := await file.read(1024 * 1024):
                    file_size += len(chunk)

                    if file_size > self.max_file_size:
                        raise HTTPException(
                            status_code=413,
                            detail=(
                                "File exceeds maximum size of "
                                f"{settings.MAX_UPLOAD_SIZE_MB} MB."
                            ),
                        )

                    await output.write(chunk)

            if file_size == 0:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded file is empty.",
                )

            completed = True

            return {
                "filename": original_filename,
                "stored_filename": unique_filename,
                "file_type": extension.lstrip("."),
                "file_size": file_size,
                "file_path": str(file_path),
            }

        finally:
            try:
                if created and not completed and file_path is not None:
                    file_path.unlink(missing_ok=True)
            finally:
                await file.close()


file_service = FileService()
