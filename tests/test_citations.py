from ai_safety_rag.answer import (
    Citation,
    build_user_prompt,
    citation_in_hits,
    detect_language,
    is_refusal,
    parse_citations,
)
from ai_safety_rag.index import Hit


def hit(short: str, start: int, end: int) -> Hit:
    return Hit(text="...", metadata={"short": short, "page_start": start, "page_end": end, "chunk_id": "x"}, score=0.5)


def test_parse_single_and_range():
    text = "Models keep backdoors [Sleeper Agents, p. 4]. Critiques help [Constitutional AI, pp. 3-4]."
    assert parse_citations(text) == [
        Citation("Sleeper Agents", 4, 4),
        Citation("Constitutional AI", 3, 4),
    ]


def test_parse_multiple_in_one_bracket_and_case():
    text = "Both [concrete problems, p. 2; Alignment Faking, p. 10]."
    assert parse_citations(text) == [Citation("Concrete Problems", 2, 2), Citation("Alignment Faking", 10, 10)]


def test_ignores_unknown_papers_and_non_citations():
    assert parse_citations("See [1] and [Some Other Paper, p. 3] and [note].") == []


def test_citation_in_hits_uses_page_overlap():
    hits = [hit("Sleeper Agents", 4, 5)]
    assert citation_in_hits(Citation("Sleeper Agents", 5, 5), hits)
    assert not citation_in_hits(Citation("Sleeper Agents", 6, 6), hits)
    assert not citation_in_hits(Citation("Alignment Faking", 4, 4), hits)


def test_refusal_and_language():
    assert is_refusal("Not found in the sources.")
    assert is_refusal("Das steht nicht in den Quellen.")
    assert not is_refusal("The paper lists five problems [Concrete Problems, p. 1].")
    assert detect_language("Was ist reward hacking laut dem Paper?") == "de"
    assert detect_language("What is reward hacking?") == "en"


def test_prompt_contains_labels():
    prompt = build_user_prompt("What is reward hacking?", [hit("Concrete Problems", 7, 8)])
    assert "[Concrete Problems, p. 7-8]" in prompt
    assert "Question (English)" in prompt


def test_strip_thinking():
    from ai_safety_rag.llm import strip_thinking

    assert strip_thinking("Let me think...\n</think>\n\nThe answer [X, p. 1].") == "The answer [X, p. 1]."
    assert strip_thinking("Plain answer.") == "Plain answer."


def test_retrieval_query_translates_only_german(monkeypatch):
    import ai_safety_rag.answer as answer_mod

    calls = []
    monkeypatch.setattr(answer_mod, "chat", lambda system, user: calls.append(user) or "How many principles?")
    assert answer_mod.retrieval_query("How many principles were written?") == "How many principles were written?"
    assert calls == []
    assert answer_mod.retrieval_query("Wie viele Prinzipien wurden geschrieben?") == "How many principles?"
    assert calls == ["Wie viele Prinzipien wurden geschrieben?"]


def test_english_with_was_is_not_german():
    assert detect_language("What was the total training cost of the models?") == "en"
    assert detect_language("Wie viele Prinzipien wurden geschrieben?") == "de"
