"""Embedding chunks into a persistent Chroma collection, and vector search over it."""

from __future__ import annotations

from dataclasses import dataclass

import chromadb

from .chunking import Chunk, chunk_pages
from .config import SETTINGS
from .ingest import load_all
from .llm import DOC_PREFIX, QUERY_PREFIX, check_ollama, embed

EMBED_BATCH = 32


@dataclass(frozen=True)
class Hit:
    text: str
    metadata: dict
    score: float  # cosine similarity, higher is better

    @property
    def label(self) -> str:
        m = self.metadata
        pages = m["page_start"] if m["page_start"] == m["page_end"] else f"{m['page_start']}-{m['page_end']}"
        return f"[{m['short']}, p. {pages}]"


def _collection(name: str, create: bool):
    db = chromadb.PersistentClient(path=str(SETTINGS.chroma_dir))
    if create:
        return db.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
    try:
        return db.get_collection(name)
    except Exception as exc:  # chromadb raises different types across versions
        raise RuntimeError(
            f"No index '{name}' in {SETTINGS.chroma_dir}. Run `python -m ai_safety_rag ingest` first."
        ) from exc


def build_index(chunk_size: int | None = None, overlap: int | None = None) -> tuple[str, int]:
    """Chunk all papers and upsert them. Safe to re-run: ids are deterministic and stale ids are deleted."""
    size = chunk_size or SETTINGS.chunk_size
    ov = SETTINGS.chunk_overlap if overlap is None else overlap
    check_ollama(SETTINGS.embed_model)
    chunks = chunk_pages(load_all(SETTINGS.papers_dir), size, ov)
    name = SETTINGS.collection_name(size, ov)
    col = _collection(name, create=True)

    existing = set(col.get(include=[])["ids"])
    new_ids = {c.chunk_id for c in chunks}
    if stale := sorted(existing - new_ids):
        col.delete(ids=stale)

    todo = [c for c in chunks if c.chunk_id not in existing]
    for i in range(0, len(todo), EMBED_BATCH):
        _upsert(col, todo[i : i + EMBED_BATCH])
        print(f"  embedded {min(i + EMBED_BATCH, len(todo))}/{len(todo)}", end="\r", flush=True)
    if todo:
        print()
    return name, col.count()


def _upsert(col, batch: list[Chunk]) -> None:
    col.upsert(
        ids=[c.chunk_id for c in batch],
        documents=[c.text for c in batch],
        metadatas=[c.metadata() for c in batch],
        embeddings=embed([c.text for c in batch], DOC_PREFIX),
    )


def search(query: str, k: int | None = None, collection: str | None = None) -> list[Hit]:
    col = _collection(collection or SETTINGS.collection_name(), create=False)
    res = col.query(
        query_embeddings=embed([query], QUERY_PREFIX),
        n_results=k or SETTINGS.top_k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        Hit(text=doc, metadata=meta, score=round(1 - dist, 4))
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]
