"""Text cleaning for PDF pages.

All functions here are pure (str in, str out) so they can be tested without PDFs.
Pipeline per page, see `clean_page`:

1. Unicode NFKC normalisation (ligatures like "ﬁ" -> "fi", non-breaking spaces).
2. Drop the arXiv stamp ("arXiv:1606.06565v2 [cs.AI] 25 Jul 2016"), bare page numbers and
   table-of-contents lines with dot leaders (". . . .").
3. Drop figure debris: lines without letters (axis ticks) and runs of many very short lines
   (axis labels, legends, author blocks).
4. Join words hyphenated at line ends ("atten-\\ntion" -> "attention"), but keep real
   hyphens before capitals ("RL-\\nCAI" -> "RL-CAI").
5. Join the remaining line breaks into spaces and collapse whitespace.

Reference lists are removed at document level in `strip_references`.
"""

from __future__ import annotations

import re
import unicodedata

ARXIV_STAMP = re.compile(r"^arXiv:\d{4}\.\d{4,5}v\d+\s+\[[\w.-]+\]\s+\d{1,2}\s+\w{3}\s+\d{4}$")
PAGE_NUMBER = re.compile(r"^\d{1,3}$")
HAS_LETTER = re.compile(r"[A-Za-z]")
TOC_LEADER = re.compile(r"(\. ){4,}")
REFERENCES_HEADING = re.compile(r"^(\d+\s+)?(References|REFERENCES|Bibliography)$")
APPENDIX_HEADING = re.compile(r"^(Appendix|APPENDIX|A\s+[A-Z][A-Za-z ,:()-]{3,})$")

SHORT_LINE_CHARS = 40
SHORT_LINE_WORDS = 5
SHORT_RUN_MIN = 4


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _is_short(line: str) -> bool:
    return len(line) < SHORT_LINE_CHARS and len(line.split()) <= SHORT_LINE_WORDS


def _is_noise(line: str) -> bool:
    return bool(
        ARXIV_STAMP.match(line)
        or PAGE_NUMBER.match(line)
        or not HAS_LETTER.search(line)
        or TOC_LEADER.search(line)
    )


def drop_noise_lines(lines: list[str]) -> list[str]:
    """Remove arXiv stamps, page numbers, letterless lines and runs of short lines."""
    kept = [ln for ln in (l.strip() for l in lines) if ln and not _is_noise(ln)]
    out: list[str] = []
    run: list[str] = []
    for ln in kept + [""]:  # sentinel flushes the last run
        if ln and _is_short(ln):
            run.append(ln)
            continue
        if len(run) < SHORT_RUN_MIN:
            out.extend(run)
        run = []
        if ln:
            out.append(ln)
    return out


def dehyphenate(text: str) -> str:
    """Join words split at line ends. Keeps the hyphen when the next part starts uppercase."""
    text = re.sub(r"([a-z])-\n([a-z])", r"\1\2", text)
    return re.sub(r"(\w)-\n(\w)", r"\1-\2", text)


def collapse_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def clean_page(raw: str) -> str:
    text = normalize_unicode(raw)
    lines = drop_noise_lines(text.splitlines())
    return collapse_whitespace(dehyphenate("\n".join(lines)))


def strip_references(pages: list[str]) -> list[str]:
    """Remove the reference list from a list of raw page texts.

    Everything after a "References" heading is dropped until an appendix heading
    ("Appendix", "A Datasets", or a lone "A" followed by an upper-case title line).
    Pages are kept in place (possibly emptied) so page numbers stay correct.
    """
    out: list[str] = []
    in_refs = False
    for raw in pages:
        lines = normalize_unicode(raw).splitlines()
        kept: list[str] = []
        for i, line in enumerate(lines):
            s = line.strip()
            if not in_refs and REFERENCES_HEADING.match(s):
                in_refs = True
                continue
            if in_refs and _is_appendix_start(s, lines[i + 1].strip() if i + 1 < len(lines) else ""):
                in_refs = False
            if not in_refs:
                kept.append(line)
        out.append("\n".join(kept))
    return out


def _is_appendix_start(line: str, next_line: str) -> bool:
    if APPENDIX_HEADING.match(line):
        return True
    # A lone "A" then a title line: "A" / "Sample critiques and revisions".
    # Reject reference-like lines (digits, commas, trailing period).
    return (
        line == "A"
        and 0 < len(next_line) < 80
        and next_line[0].isupper()
        and not re.search(r"[\d,]|\.$", next_line)
    )
