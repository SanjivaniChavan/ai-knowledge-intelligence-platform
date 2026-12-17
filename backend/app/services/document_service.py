
import logging
import re
from pathlib import Path

from pypdf import PdfReader
from docx import Document as WordDocument


logger = logging.getLogger(__name__)


class DocumentService:
    """Extract readable text from supported documents."""

    @staticmethod
    def clean_text(text: str) -> str:
        """Normalize unnecessary whitespace."""

        text = text.replace("\x00", "")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def extract_pdf(self, file_path: Path) -> list[dict]:
        """Extract PDF text with page-level metadata."""

        reader = PdfReader(file_path)
        pages = []

        if reader.is_encrypted:
            raise ValueError(
                "Encrypted PDF documents are not supported."
            )

        for page_number, page in enumerate(
            reader.pages, start=1
        ):
            content = self.clean_text(
                page.extract_text() or ""
            )

            if content:
                pages.append({
                    "page_number": page_number,
                    "content": content,
                })

        return pages

    def extract_docx(self, file_path: Path) -> list[dict]:
        """Extract text from Word documents."""

        document = WordDocument(file_path)

        paragraphs = [
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        for table in document.tables:
            for row in table.rows:
                row_text = " | ".join(
                    cell.text for cell in row.cells
                )

                if row_text.strip():
                    paragraphs.append(row_text)

        content = self.clean_text(
            "\n\n".join(paragraphs)
        )

        return [{
            "page_number": None,
            "content": content,
        }]

    def extract_txt(self, file_path: Path) -> list[dict]:
        """Extract text from plain text documents."""

        content = file_path.read_text(
            encoding="utf-8-sig"
        )

        return [{
            "page_number": None,
            "content": self.clean_text(content),
        }]

    def extract_text(self, file_path: str) -> list[dict]:
        """Route documents to the appropriate extractor."""

        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(
                "Document file does not exist."
            )

        extension = path.suffix.lower()

        extractors = {
            ".pdf": self.extract_pdf,
            ".docx": self.extract_docx,
            ".txt": self.extract_txt,
        }

        if extension not in extractors:
            raise ValueError(
                f"Unsupported document format: {extension}"
            )

        try:
            sections = extractors[extension](path)

            sections = [
                section
                for section in sections
                if section["content"].strip()
            ]

            if not sections:
                raise ValueError(
                    "No readable text found in the document."
                )

            logger.info(
                "Document extraction completed: %s",
                path.name,
            )

            return sections

        except Exception:
            logger.exception(
                "Document extraction failed: %s",
                path.name,
            )
            raise


document_service = DocumentService()
