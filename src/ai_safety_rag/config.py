"""All settings in one place. Values come from environment variables or a `.env` file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    embed_model: str = os.getenv("EMBED_MODEL", "nomic-embed-text")
    llm_model: str = os.getenv("LLM_MODEL", "qwen3:4b")
    chunk_size: int = _int("CHUNK_SIZE", 400)  # words
    chunk_overlap: int = _int("CHUNK_OVERLAP", 60)  # words
    top_k: int = _int("TOP_K", 4)
    translate_queries: bool = os.getenv("TRANSLATE_QUERIES", "1") != "0"  # German question -> English search query
    num_ctx: int = _int("NUM_CTX", 8192)  # Ollama's default context (4096) is too small for 4 chunks + reasoning
    papers_dir: Path = ROOT / "data" / "papers"
    chroma_dir: Path = ROOT / "data" / "chroma"
    eval_dir: Path = ROOT / "eval"

    def collection_name(self, chunk_size: int | None = None, overlap: int | None = None) -> str:
        """One Chroma collection per chunking setting, so experiments do not mix."""
        cs = chunk_size or self.chunk_size
        ov = self.chunk_overlap if overlap is None else overlap
        return f"papers_cs{cs}_ov{ov}"


SETTINGS = Settings()
