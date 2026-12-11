# src/ingestion.py
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pdfplumber


@dataclass
class DocumentChunk:
    text: str
    source: str          # filename
    page: Optional[int]
    chunk_index: int
    char_start: int
    char_end: int
    doc_id: str = field(init=False)

    def __post_init__(self):
        import hashlib
        self.doc_id = hashlib.md5(
            f"{self.source}_{self.chunk_index}".encode()
        ).hexdigest()[:12]


def load_pdf(path: str | Path) -> list[tuple[str, int]]:
    """Extract (text, page_number) tuples from a PDF."""
    pages = []
    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                pages.append((text, i))
    return pages


def load_text(path: str | Path) -> list[tuple[str, int]]:
    """Load a plain-text or markdown file as a single page."""
    text = Path(path).read_text(encoding="utf-8", errors="ignore").strip()
    return [(text, 1)] if text else []


def _split_long(text: str, max_len: int) -> list[str]:
    """
    Pecah teks yang lebih panjang dari max_len menjadi potongan <= max_len,
    berurutan mencoba batas: baris baru -> akhir kalimat -> spasi -> potong paksa.
    """
    if len(text) <= max_len:
        return [text]
    for pattern in (r"\n", r"(?<=[.!?])\s+", r" "):
        parts = [p for p in re.split(pattern, text) if p.strip()]
        if len(parts) > 1:
            pieces, current = [], ""
            for part in parts:
                candidate = f"{current} {part}".strip() if current else part
                if len(candidate) > max_len and current:
                    pieces.append(current)
                    current = part
                else:
                    current = candidate
            if current:
                pieces.append(current)
            # Potongan yang masih terlalu panjang dipecah lagi dengan batas berikutnya
            return [s for piece in pieces for s in _split_long(piece, max_len)]
    return [text[i : i + max_len] for i in range(0, len(text), max_len)]


def chunk_page(
    text: str,
    source: str,
    page: int,
    start_index: int = 0,
    chunk_size: int = 800,
    overlap: int = 100,
) -> list[DocumentChunk]:
    """Split a page's text into overlapping chunks."""
    chunks = []
    start = 0
    idx = start_index

    # Prefer paragraph boundaries. Teks PDF dari pdfplumber jarang punya baris
    # kosong ganda, jadi paragraf yang terlalu panjang dipecah lagi (lihat _split_long).
    paragraphs = [
        piece
        for p in re.split(r'\n{2,}', text) if p.strip()
        for piece in _split_long(p.strip(), chunk_size)
    ]

    current = ""
    current_start = 0

    for para in paragraphs:
        candidate = (current + "\n\n" + para).strip() if current else para
        if len(candidate) > chunk_size and current:
            chunks.append(DocumentChunk(
                text=current.strip(),
                source=source,
                page=page,
                chunk_index=idx,
                char_start=current_start,
                char_end=current_start + len(current),
            ))
            idx += 1
            # Start next chunk with overlap from end of current
            overlap_text = current[-overlap:] if len(current) > overlap else current
            current = (overlap_text + "\n\n" + para).strip()
            current_start += len(current) - len(overlap_text)
        else:
            current = candidate

    if current.strip():
        chunks.append(DocumentChunk(
            text=current.strip(),
            source=source,
            page=page,
            chunk_index=idx,
            char_start=current_start,
            char_end=current_start + len(current),
        ))

    return chunks


def ingest_file(path: str | Path, chunk_size: int = 800, overlap: int = 100) -> list[DocumentChunk]:
    """Load and chunk any supported file type."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        pages = load_pdf(path)
    elif suffix in (".txt", ".md"):
        pages = load_text(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}. Use .pdf, .txt, or .md")

    all_chunks: list[DocumentChunk] = []
    for text, page_num in pages:
        new_chunks = chunk_page(
            text=text,
            source=path.name,
            page=page_num,
            start_index=len(all_chunks),
            chunk_size=chunk_size,
            overlap=overlap,
        )
        all_chunks.extend(new_chunks)

    return all_chunks
