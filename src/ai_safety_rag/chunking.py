"""Split cleaned pages into overlapping word windows, one paper at a time.

A chunk may span a page break, so it records the first and last page it covers.
Chunks never cross papers because `chunk_paper` only ever sees one paper's pages.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby

from .ingest import Page


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    arxiv_id: str
    title: str
    short: str
    page_start: int
    page_end: int
    text: str

    @property
    def pages_label(self) -> str:
        if self.page_start == self.page_end:
            return f"p. {self.page_start}"
        return f"p. {self.page_start}-{self.page_end}"

    def metadata(self) -> dict[str, str | int]:
        return {
            "chunk_id": self.chunk_id,
            "arxiv_id": self.arxiv_id,
            "title": self.title,
            "short": self.short,
            "page_start": self.page_start,
            "page_end": self.page_end,
        }


def chunk_paper(pages: list[Page], size: int, overlap: int) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError(f"need 0 <= overlap < size, got size={size}, overlap={overlap}")
    if not pages:
        return []
    paper = pages[0].paper
    if any(p.paper != paper for p in pages):
        raise ValueError("chunk_paper got pages from more than one paper")

    words: list[str] = []
    word_pages: list[int] = []
    for page in pages:
        page_words = page.text.split()
        words += page_words
        word_pages += [page.number] * len(page_words)

    chunks: list[Chunk] = []
    step = size - overlap
    for i, start in enumerate(range(0, len(words), step)):
        end = min(start + size, len(words))
        chunks.append(
            Chunk(
                chunk_id=f"{paper.arxiv_id}-{size}-{overlap}-{i:04d}",
                arxiv_id=paper.arxiv_id,
                title=paper.title,
                short=paper.short,
                page_start=word_pages[start],
                page_end=word_pages[end - 1],
                text=" ".join(words[start:end]),
            )
        )
        if end == len(words):
            break
    return chunks


def chunk_pages(pages: list[Page], size: int, overlap: int) -> list[Chunk]:
    """Chunk pages from several papers, never mixing papers in one chunk."""
    return [
        chunk
        for _, paper_pages in groupby(pages, key=lambda p: p.paper.arxiv_id)
        for chunk in chunk_paper(list(paper_pages), size, overlap)
    ]
