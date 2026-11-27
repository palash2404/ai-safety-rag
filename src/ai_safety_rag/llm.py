"""Thin wrapper around the Ollama client with clear error messages."""

from __future__ import annotations

from functools import lru_cache

import httpx
import ollama

from .config import SETTINGS

# nomic-embed-text was trained with task prefixes; using them improves retrieval.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


class OllamaError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def client() -> ollama.Client:
    return ollama.Client(host=SETTINGS.ollama_host)


def check_ollama(*models: str) -> None:
    """Fail early if Ollama is not running or a model is not pulled."""
    try:
        listed = client().list()
    except (httpx.ConnectError, ConnectionError) as exc:
        raise OllamaError(
            f"Cannot reach Ollama at {SETTINGS.ollama_host}. Start it with `ollama serve` "
            "(or open the Ollama app) and try again."
        ) from exc
    installed = {m.model for m in listed.models}
    installed |= {name.removesuffix(":latest") for name in installed}
    for model in models:
        if model not in installed:
            raise OllamaError(f"Model '{model}' is not installed. Run: ollama pull {model}")


def embed(texts: list[str], prefix: str) -> list[list[float]]:
    resp = client().embed(model=SETTINGS.embed_model, input=[prefix + t for t in texts])
    return [list(v) for v in resp.embeddings]


def strip_thinking(text: str) -> str:
    """Drop leaked reasoning: everything up to and including a closing </think> tag."""
    return text.rsplit("</think>", 1)[-1].strip()


def chat(system: str, user: str) -> str:
    # qwen3:4b (2507) always reasons and ignores think=False; that put the reasoning into
    # the answer text. With think=True Ollama returns it in a separate field, which we ignore.
    resp = client().chat(
        model=SETTINGS.llm_model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        think=True,
        options={"temperature": 0, "num_ctx": SETTINGS.num_ctx},
    )
    return strip_thinking(resp.message.content or "")
