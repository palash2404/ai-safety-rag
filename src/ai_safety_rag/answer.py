"""Prompting, answering and citation parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import SETTINGS
from .index import Hit, search
from .llm import chat
from .papers import BY_ID, BY_SHORT, PAPERS
from . import tracing

REFUSAL_EN = "Not found in the sources"
REFUSAL_DE = "Das steht nicht in den Quellen"

SYSTEM_PROMPT = f"""You answer questions about AI safety research papers.
Rules:
1. Use ONLY the sources given by the user. Do not use outside knowledge.
2. After every claim, cite its source with the label printed above it, e.g. [Sleeper Agents, p. 12].
   Never write "Source 1" or similar; always use the paper name and page.
3. If the sources do not contain the answer, reply only with "{REFUSAL_EN}." for English questions
   or "{REFUSAL_DE}." for German questions. Do not guess.
4. Answer in the language of the question. Keep the answer short (2 to 5 sentences)."""

GERMAN_HINTS = re.compile(
    r"[äöüß]|\b(was|wie|warum|welche[rsmn]?|wer|wann|wo|wofür|ist|sind|hat|haben|wurden?|wird|viele|der|die|das|dem|den|des|und|oder|nicht|eine?[mnr]?|im|beim|laut|von|mit|auf|zu|nach|bei)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Citation:
    paper: str  # short name, e.g. "Sleeper Agents"
    page_start: int
    page_end: int


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit]
    citations: list[Citation] = field(default_factory=list)

    @property
    def refused(self) -> bool:
        return is_refusal(self.text)


def detect_language(question: str) -> str:
    return "de" if len(GERMAN_HINTS.findall(question)) >= 2 else "en"


def is_refusal(text: str) -> bool:
    t = text.lower()
    return REFUSAL_EN.lower() in t or REFUSAL_DE.lower() in t


def build_user_prompt(question: str, hits: list[Hit]) -> str:
    sources = "\n\n".join(f"{h.label}\n{h.text}" for h in hits)
    lang = "German" if detect_language(question) == "de" else "English"
    return f"Sources:\n\n{sources}\n\nQuestion ({lang}): {question}\nAnswer:"


_BRACKET = re.compile(r"\[([^\[\]]+)\]")
_ONE_CITATION = re.compile(r"^\s*(.+?),\s*pp?\.\s*(\d+)(?:\s*[-–]\s*(\d+))?\s*$")


def _resolve_paper(name: str) -> str | None:
    key = name.strip().lower()
    if key in BY_SHORT:
        return BY_SHORT[key].short
    if key in BY_ID:
        return BY_ID[key].short
    for p in PAPERS:
        if key == p.title.lower() or key.startswith(p.short.lower()):
            return p.short
    return None


def parse_citations(text: str) -> list[Citation]:
    """Find citations like [Sleeper Agents, p. 4], [Constitutional AI, pp. 3-4] or [A, p. 1; B, p. 2]."""
    found: list[Citation] = []
    for group in _BRACKET.findall(text):
        for part in group.split(";"):
            m = _ONE_CITATION.match(part)
            if not m:
                continue
            paper = _resolve_paper(m.group(1))
            if paper is None:
                continue
            start = int(m.group(2))
            found.append(Citation(paper, start, int(m.group(3) or start)))
    return found


def citation_in_hits(c: Citation, hits: list[Hit]) -> bool:
    """A citation is grounded if some retrieved chunk is from that paper and overlaps the cited pages."""
    return any(
        h.metadata["short"] == c.paper
        and c.page_start <= h.metadata["page_end"]
        and c.page_end >= h.metadata["page_start"]
        for h in hits
    )


TRANSLATE_PROMPT = """Translate the user's question into English for a search engine over English research papers.
Keep paper titles, technical terms and quoted strings unchanged. Output only the translated question."""


def retrieval_query(question: str) -> str:
    """The query used for vector search. German questions are translated to English first,
    because the papers are English and nomic-embed-text matches across languages poorly."""
    if not SETTINGS.translate_queries or detect_language(question) != "de":
        return question
    with tracing.observe("translate-query", as_type="generation", input=question) as obs:
        english = chat(TRANSLATE_PROMPT, question).strip().strip('"')
        obs.update(output=english, model=SETTINGS.llm_model)
    return english or question


def answer(question: str, k: int | None = None, collection: str | None = None) -> Answer:
    with tracing.observe("rag-answer", input={"question": question}) as root:
        query = retrieval_query(question)
        with tracing.observe("retrieval", as_type="retriever", input={"query": query, "k": k}) as obs:
            hits = search(query, k=k, collection=collection)
            obs.update(output=[{"label": h.label, "score": h.score, "chunk_id": h.metadata["chunk_id"]} for h in hits])
        prompt = build_user_prompt(question, hits)
        with tracing.observe("generation", as_type="generation", input=prompt) as obs:
            text = chat(SYSTEM_PROMPT, prompt)
            obs.update(output=text, model=SETTINGS.llm_model)
        result = Answer(question, text, hits, parse_citations(text))
        root.update(output=text)
    return result
