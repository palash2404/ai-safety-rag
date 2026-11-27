"""Check that every expected key phrase really appears on one of the expected pages.

Runs on the cleaned PDF text only (no Ollama). Use it after editing eval/questions.jsonl.
    python scripts/check_questions.py
"""

from __future__ import annotations

import json
import sys

from ai_safety_rag.config import SETTINGS
from ai_safety_rag.ingest import load_paper
from ai_safety_rag.papers import BY_ID


def main() -> int:
    questions = [json.loads(line) for line in open(SETTINGS.eval_dir / "questions.jsonl")]
    pages_cache: dict[str, dict[int, str]] = {}
    problems = 0
    for q in questions:
        if not q["answerable"]:
            continue
        aid = q["arxiv_id"]
        if aid not in pages_cache:
            pages_cache[aid] = {p.number: p.text.lower() for p in load_paper(SETTINGS.papers_dir, BY_ID[aid])}
        text = " ".join(pages_cache[aid].get(n, "") for n in q["pages"])
        missing = [kp for kp in q["key_phrases"] if kp.lower() not in text]
        status = "ok" if not missing else f"MISSING {missing}"
        problems += bool(missing)
        print(f"{q['id']:5} {BY_ID[aid].short:18} pages {q['pages']}: {status}")
    print(f"\n{problems} question(s) with problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
