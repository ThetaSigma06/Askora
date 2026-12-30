from io import BytesIO

import pytest
from docx import Document as DocxDocument

from src.document_processing import (
    DocumentProcessingError,
    chunk_documents,
    extract_documents,
    is_supported_filename,
)


def test_supported_extensions_are_detected_case_insensitively():
    assert is_supported_filename("policy.PDF")
    assert is_supported_filename("handbook.docx")
    assert is_supported_filename("notes.md")
    assert is_supported_filename("faq.TXT")
    assert not is_supported_filename("image.png")


def test_plain_text_is_extracted_and_chunked():
    documents = extract_documents("policy.txt", b"Remote work is available two days each week.")
    chunks = chunk_documents(documents)

    assert len(documents) == 1
    assert len(chunks) == 1
    assert chunks[0].metadata["source"] == "policy.txt"
    assert chunks[0].metadata["chunk"] == 1


def test_markdown_preserves_section_breadcrumb_metadata():
    md = b"# Handbook\n\n## Remote Work\nEmployees may work remotely 3 days per week.\n"
    documents = extract_documents("handbook.md", md)

    assert len(documents) == 1
    assert documents[0].metadata["source"] == "handbook.md"
    assert "Handbook" in documents[0].metadata.get("section", "")
    assert "Remote Work" in documents[0].metadata.get("section", "")


def test_docx_preserves_paragraph_and_table_reading_order():
    doc = DocxDocument()
    doc.add_paragraph("Before table heading")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Tier"
    table.cell(0, 1).text = "Limit"
    table.cell(1, 0).text = "Domestic"
    table.cell(1, 1).text = "$75"
    doc.add_paragraph("After table note")

    buf = BytesIO()
    doc.save(buf)
    documents = extract_documents("expenses.docx", buf.getvalue())

    assert len(documents) == 1
    text = documents[0].page_content
    assert text.index("Before table heading") < text.index("Domestic | $75") < text.index("After table note")


def test_empty_file_is_rejected():
    with pytest.raises(DocumentProcessingError, match="empty"):
        extract_documents("empty.txt", b"")


def test_unsupported_file_is_rejected():
    with pytest.raises(DocumentProcessingError, match="unsupported"):
        extract_documents("data.csv", b"name,value")
