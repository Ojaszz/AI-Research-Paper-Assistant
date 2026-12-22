"""Split document text into manageable overlapping chunks."""

from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Chunk:
    """A single text chunk with its source page."""
    text: str
    page: int


def chunk_text(text: str, page_texts: List[str],
               chunk_size: int = 1000, overlap: int = 200) -> List[Chunk]:
    """Split full text into overlapping chunks.

    Attempts to keep each chunk within a single page by mapping character
    offsets back to page numbers using cumulative page lengths.
    """
    if not text or not page_texts:
        return []

    chunks: List[Chunk] = []
    start = 0
    text_len = len(text)

    # Build cumulative offsets so we can map any char index to a page.
    cumulative: List[int] = []
    offset = 0
    for page_idx, page_text in enumerate(page_texts):
        offset += len(page_text) + 1  # +1 for the joining newline
        cumulative.append(offset)

    def page_for_index(idx: int) -> int:
        for i, cum in enumerate(cumulative):
            if idx < cum:
                return i
        return len(cumulative) - 1

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk_text_slice = text[start:end]
        page = page_for_index(start)
        chunks.append(Chunk(text=chunk_text_slice, page=page + 1))
        if end >= text_len:
            break
        start = end - overlap
        if start < 0:
            start = 0

    return chunks


def chunk_documents(documents, chunk_size: int = 1000,
                    overlap: int = 200) -> List[Chunk]:
    """Chunk multiple Document objects into a flat list of Chunks."""
    all_chunks: List[Chunk] = []
    for doc in documents:
        if doc.error or not doc.text:
            continue
        all_chunks.extend(
            chunk_text(doc.text, doc.page_texts, chunk_size, overlap)
        )
    return all_chunks
