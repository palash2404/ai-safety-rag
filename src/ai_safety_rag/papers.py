"""The fixed set of papers in the corpus."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Paper:
    arxiv_id: str
    title: str
    short: str  # name used in citations, e.g. [Sleeper Agents, p. 4]


PAPERS: list[Paper] = [
    Paper("1606.06565", "Concrete Problems in AI Safety", "Concrete Problems"),
    Paper("2212.08073", "Constitutional AI: Harmlessness from AI Feedback", "Constitutional AI"),
    Paper(
        "2401.05566",
        "Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training",
        "Sleeper Agents",
    ),
    Paper("2412.14093", "Alignment faking in large language models", "Alignment Faking"),
]

BY_ID = {p.arxiv_id: p for p in PAPERS}
BY_SHORT = {p.short.lower(): p for p in PAPERS}
