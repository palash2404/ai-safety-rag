"""PDF -> cleaned text per page."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf

from .cleaning import clean_page, strip_references
from .papers import PAPERS, Paper


class MissingPapersError(RuntimeError):
    pass


@dataclass(frozen=True)
class Page:
    paper: Paper
    number: int  # 1-based PDF page number (matches the printed page number in these papers)
    text: str


def pdf_path(papers_dir: Path, paper: Paper) -> Path:
    return papers_dir / f"{paper.arxiv_id}.pdf"


def check_papers(papers_dir: Path) -> None:
    missing = [p.arxiv_id for p in PAPERS if not pdf_path(papers_dir, p).is_file()]
    if missing:
        raise MissingPapersError(
            f"Missing PDFs in {papers_dir}: {', '.join(missing)}. "
            "Run ./scripts/download_papers.sh first."
        )


def raw_pages(path: Path) -> list[str]:
    with pymupdf.open(path) as doc:
        return [page.get_text() for page in doc]


def load_paper(papers_dir: Path, paper: Paper) -> list[Page]:
    """Extract, strip references and clean every page. Empty pages are dropped."""
    pages = strip_references(raw_pages(pdf_path(papers_dir, paper)))
    cleaned = (Page(paper, i, clean_page(text)) for i, text in enumerate(pages, start=1))
    return [p for p in cleaned if p.text]


def load_all(papers_dir: Path) -> list[Page]:
    check_papers(papers_dir)
    return [page for paper in PAPERS for page in load_paper(papers_dir, paper)]
