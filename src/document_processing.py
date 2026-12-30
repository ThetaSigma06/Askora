from __future__ import annotations

from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from pypdf import PdfReader

from src.config import get_settings

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

_MARKDOWN_HEADERS = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]


class DocumentProcessingError(ValueError):
    """Raised when an uploaded document cannot be converted into text."""


def is_supported_filename(filename: str) -> bool:
    return Path(filename).suffix.lower() in SUPPORTED_EXTENSIONS


def _iter_docx_blocks(document: DocxDocument) -> Iterator[Paragraph | Table]:
    """Yield paragraphs and tables in exact document reading order."""
    body = document.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


def _extract_pdf_pages(file_bytes: bytes, filename: str) -> list[Document]:
    reader = PdfReader(BytesIO(file_bytes))
    if reader.is_encrypted and reader.decrypt("") == 0:
        raise DocumentProcessingError(f"{filename} is encrypted and cannot be read.")

    documents: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            documents.append(
                Document(
                    page_content=text.strip(),
                    metadata={"source": filename, "page": page_number},
                )
            )
    return documents


def _extract_docx_text(file_bytes: bytes, filename: str) -> list[Document]:
    document = DocxDocument(BytesIO(file_bytes))
    blocks: list[str] = []
    for block in _iter_docx_blocks(document):
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if text:
                blocks.append(text)
        elif isinstance(block, Table):
            for row in block.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip()).strip()
                if row_text:
                    blocks.append(row_text)
    full_text = "\n".join(blocks).strip()
    return [Document(page_content=full_text, metadata={"source": filename})] if full_text else []


def _extract_markdown_documents(file_bytes: bytes, filename: str) -> list[Document]:
    text = file_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        return []

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=_MARKDOWN_HEADERS,
        strip_headers=False,
    )
    sections = header_splitter.split_text(text)
    if not sections:
        return [Document(page_content=text, metadata={"source": filename})]

    documents: list[Document] = []
    for section in sections:
        content = section.page_content.strip()
        if not content:
            continue
        breadcrumb = " > ".join(
            section.metadata[key] for key in ("h1", "h2", "h3") if key in section.metadata
        )
        metadata: dict[str, object] = {"source": filename}
        if breadcrumb:
            metadata["section"] = breadcrumb
        documents.append(Document(page_content=content, metadata=metadata))
    return documents


def _extract_plain_text(file_bytes: bytes, filename: str) -> list[Document]:
    text = file_bytes.decode("utf-8", errors="replace").strip()
    return [Document(page_content=text, metadata={"source": filename})] if text else []


def extract_documents(filename: str, file_bytes: bytes) -> list[Document]:
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentProcessingError(f"{filename} is unsupported. Use: {supported}.")
    if not file_bytes:
        raise DocumentProcessingError(f"{filename} is empty.")

    if extension == ".pdf":
        documents = _extract_pdf_pages(file_bytes, filename)
    elif extension == ".docx":
        documents = _extract_docx_text(file_bytes, filename)
    elif extension == ".md":
        documents = _extract_markdown_documents(file_bytes, filename)
    else:
        documents = _extract_plain_text(file_bytes, filename)

    if not documents:
        raise DocumentProcessingError(
            f"No readable text was found in {filename}. Scanned PDFs need OCR before upload."
        )
    return documents


def chunk_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    cfg = get_settings()
    resolved_size = chunk_size if chunk_size is not None else cfg.chunk_size
    resolved_overlap = chunk_overlap if chunk_overlap is not None else cfg.chunk_overlap

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=resolved_size,
        chunk_overlap=resolved_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for chunk_number, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk"] = chunk_number
    return chunks
