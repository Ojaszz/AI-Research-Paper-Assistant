"""PDF text extraction and document metadata handling."""

import fitz  # PyMuPDF
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Document:
    """Represents a processed research paper."""
    name: str
    pages: int
    text: str
    page_texts: List[str]
    error: Optional[str] = None


def extract_pdf_text(file_path: str) -> Document:
    """Extract text and metadata from a PDF file.

    Handles invalid PDFs, empty documents, and scanned PDFs gracefully.
    """
    try:
        doc = fitz.open(file_path)
    except Exception as exc:
        return Document(name="", pages=0, text="", page_texts=[],
                        error=f"Could not open PDF: {exc}")

    name = file_path.split("/")[-1].split("\\")[-1]
    page_texts: List[str] = []
    full_text_parts: List[str] = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        try:
            text = page.get_text()
        except Exception:
            text = ""
        page_texts.append(text or "")
        full_text_parts.append(text or "")

    full_text = "\n".join(full_text_parts).strip()
    doc.close()

    if not full_text:
        return Document(
            name=name,
            pages=len(page_texts),
            text="",
            page_texts=page_texts,
            error="No extractable text found. The PDF may be scanned or image-based.",
        )

    return Document(
        name=name,
        pages=len(page_texts),
        text=full_text,
        page_texts=page_texts,
        error=None,
    )


def validate_pdf(file_bytes: bytes) -> bool:
    """Return True if the bytes appear to be a valid PDF."""
    return file_bytes.startswith(b"%PDF")


def get_file_size_mb(file_bytes: bytes) -> float:
    """Return file size in megabytes."""
    return len(file_bytes) / (1024 * 1024)
