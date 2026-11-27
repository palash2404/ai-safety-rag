from ai_safety_rag.evaluate import Row, hit_rank, summarize
from ai_safety_rag.index import Hit


def hit(aid: str, start: int, end: int) -> Hit:
    return Hit("...", {"arxiv_id": aid, "page_start": start, "page_end": end, "short": "X", "chunk_id": "c"}, 0.5)


def test_hit_rank_matches_paper_and_page_range():
    q = {"arxiv_id": "A", "pages": [5]}
    assert hit_rank(q, [hit("B", 5, 5), hit("A", 3, 4), hit("A", 4, 6)]) == 3
    assert hit_rank(q, [hit("A", 1, 2)]) is None


def test_summarize_counts_refusals():
    rows = [
        Row("a", "q", True, "", [], 1, refused=False, has_citation=True, all_citations_grounded=True),
        Row("b", "q", True, "", [], None, refused=True),
        Row("u", "q", False, "", [], None, refused=True),
    ]
    s = summarize(rows, k=4, retrieval_only=False)
    assert s["hit@4"] == "1/2 (50%)"
    assert s["false refusals (answerable)"] == "1/2 (50%)"
    assert s["refusal rate (unanswerable)"] == "1/1 (100%)"
    assert s["answers whose citations are all retrieved"] == "1/1 (100%)"
