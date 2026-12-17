
import pytest

from docx import Document
from pypdf import PdfWriter

from backend.app.services.document_service import document_service


def test_clean_text():
    text = "Artificial   Intelligence\n\n\nRAG"

    result = document_service.clean_text(text)

    assert result == "Artificial Intelligence\n\nRAG"


def test_extract_txt(tmp_path):
    file_path = tmp_path / "sample.txt"

    file_path.write_text(
        "Artificial Intelligence and RAG.",
        encoding="utf-8",
    )

    result = document_service.extract_text(str(file_path))

    assert len(result) == 1
    assert result[0]["page_number"] is None
    assert result[0]["content"] == "Artificial Intelligence and RAG."


def test_extract_docx(tmp_path):
    file_path = tmp_path / "sample.docx"

    document = Document()
    document.add_paragraph("AI Knowledge Intelligence Platform")
    document.save(file_path)

    result = document_service.extract_text(str(file_path))

    assert len(result) == 1
    assert "AI Knowledge Intelligence Platform" in result[0]["content"]


def test_empty_document(tmp_path):
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="No readable text"):
        document_service.extract_text(str(file_path))


def test_unsupported_format(tmp_path):
    file_path = tmp_path / "sample.csv"
    file_path.write_text("id,name", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported document format"):
        document_service.extract_text(str(file_path))


def test_missing_document(tmp_path):
    file_path = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError):
        document_service.extract_text(str(file_path))


def test_pdf_without_readable_text(tmp_path):
    file_path = tmp_path / "blank.pdf"

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)

    with file_path.open("wb") as output:
        writer.write(output)

    with pytest.raises(ValueError, match="No readable text"):
        document_service.extract_text(str(file_path))
