"""Command line interface: ingest, ask, eval, experiment, lang-experiment."""

from __future__ import annotations

import argparse
import sys

from . import tracing
from .config import SETTINGS


def cmd_ingest(args: argparse.Namespace) -> None:
    from .index import build_index

    name, count = build_index(args.chunk_size, args.overlap)
    print(f"Index '{name}' has {count} chunks in {SETTINGS.chroma_dir}")


def cmd_ask(args: argparse.Namespace) -> None:
    from .answer import answer, citation_in_hits
    from .llm import check_ollama

    check_ollama(SETTINGS.embed_model, SETTINGS.llm_model)
    print(tracing.status_note(), file=sys.stderr)
    result = answer(args.question, k=args.k)
    print(result.text)
    print("\nRetrieved sources:")
    for h in result.hits:
        print(f"  {h.label:32} score={h.score:.3f}  {h.text[:80]}...")
    ungrounded = [c for c in result.citations if not citation_in_hits(c, result.hits)]
    if ungrounded:
        print(f"\nWarning: cited but not retrieved: {ungrounded}")
    tracing.flush()


def cmd_eval(args: argparse.Namespace) -> None:
    from .evaluate import run_eval

    run_eval(k=args.k, retrieval_only=args.retrieval_only)


def cmd_experiment(args: argparse.Namespace) -> None:
    from .evaluate import run_chunk_experiment

    run_chunk_experiment(sizes=args.sizes, k=args.k)


def cmd_lang_experiment(args: argparse.Namespace) -> None:
    from .evaluate import run_language_experiment

    run_language_experiment(k=args.k)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ai_safety_rag", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="extract, clean, chunk and embed the papers")
    p.add_argument("--chunk-size", type=int, default=None, help=f"words per chunk (default {SETTINGS.chunk_size})")
    p.add_argument("--overlap", type=int, default=None, help=f"overlap in words (default {SETTINGS.chunk_overlap})")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="answer a question from the papers")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=None, help=f"chunks to retrieve (default {SETTINGS.top_k})")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval", help="run the evaluation set and write eval/results.md")
    p.add_argument("-k", type=int, default=None)
    p.add_argument("--retrieval-only", action="store_true", help="skip the LLM, only compute hit@k")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("experiment", help="compare hit@k across chunk sizes")
    p.add_argument("--sizes", type=int, nargs="+", default=[200, 400, 800])
    p.add_argument("-k", type=int, default=None)
    p.set_defaults(func=cmd_experiment)

    p = sub.add_parser("lang-experiment", help="German questions: hit@k with and without query translation")
    p.add_argument("-k", type=int, default=None)
    p.set_defaults(func=cmd_lang_experiment)
    return parser


def main(argv: list[str] | None = None) -> int:
    from .ingest import MissingPapersError
    from .llm import OllamaError

    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (OllamaError, MissingPapersError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0
