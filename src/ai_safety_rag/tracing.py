"""Optional Langfuse tracing.

Enabled only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set. Without them every
helper here is a no-op, so the rest of the code never has to check.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Iterator


class _NoopObservation:
    def update(self, **_: Any) -> None:
        pass


@lru_cache(maxsize=1)
def _langfuse():
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    from langfuse import Langfuse

    return Langfuse(host=os.getenv("LANGFUSE_HOST"))


def enabled() -> bool:
    return _langfuse() is not None


def status_note() -> str:
    if enabled():
        return f"Langfuse tracing on ({os.getenv('LANGFUSE_HOST') or 'default host'})."
    return "Langfuse tracing off (set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY to enable)."


@contextmanager
def observe(name: str, as_type: str = "span", **kwargs: Any) -> Iterator[Any]:
    """Context manager yielding an observation with `.update(output=...)`."""
    lf = _langfuse()
    if lf is None:
        yield _NoopObservation()
        return
    with lf.start_as_current_observation(name=name, as_type=as_type, **kwargs) as obs:
        yield obs


def flush() -> None:
    lf = _langfuse()
    if lf is not None:
        lf.flush()
