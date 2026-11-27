import pytest

from ai_safety_rag.chunking import chunk_pages, chunk_paper
from ai_safety_rag.ingest import Page
from ai_safety_rag.papers import PAPERS

P1, P2 = PAPERS[0], PAPERS[1]


def make_pages(paper, words_per_page: list[int]) -> list[Page]:
    pages, n = [], 0
    for i, count in enumerate(words_per_page, start=1):
        pages.append(Page(paper, i, " ".join(f"w{n + j}" for j in range(count))))
        n += count
    return pages


def test_chunk_size_and_overlap():
    chunks = chunk_paper(make_pages(P1, [100, 100, 50]), size=100, overlap=20)
    sizes = [len(c.text.split()) for c in chunks]
    assert all(s <= 100 for s in sizes)
    assert sizes[:-1] == [100] * (len(sizes) - 1)
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-20:] == second[:20]


def test_covers_all_words_without_extra_chunk():
    chunks = chunk_paper(make_pages(P1, [250]), size=100, overlap=20)
    # starts at 0, 80, 160 -> last chunk reaches word 249 and stops
    assert len(chunks) == 3
    assert chunks[-1].text.split()[-1] == "w249"


def test_metadata_and_page_span():
    chunks = chunk_paper(make_pages(P1, [60, 60]), size=100, overlap=10)
    c = chunks[0]
    assert (c.arxiv_id, c.short, c.page_start, c.page_end) == (P1.arxiv_id, P1.short, 1, 2)
    assert c.pages_label == "p. 1-2"
    assert c.chunk_id == f"{P1.arxiv_id}-100-10-0000"
    assert set(c.metadata()) == {"chunk_id", "arxiv_id", "title", "short", "page_start", "page_end"}


def test_never_crosses_papers():
    pages = make_pages(P1, [30]) + make_pages(P2, [30])
    chunks = chunk_pages(pages, size=100, overlap=10)
    assert [c.arxiv_id for c in chunks] == [P1.arxiv_id, P2.arxiv_id]
    assert len({c.chunk_id for c in chunks}) == 2


def test_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_paper(make_pages(P1, [10]), size=50, overlap=50)
