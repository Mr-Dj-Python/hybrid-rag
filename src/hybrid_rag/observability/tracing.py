from functools import lru_cache
from typing import Any

from langfuse import Langfuse, observe

from hybrid_rag.config import get_settings

__all__ = ["observe", "get_langfuse_client", "start_root_span"]


@lru_cache
def get_langfuse_client() -> Langfuse:
    settings = get_settings()
    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )


def start_root_span(name: str, *, metadata: dict[str, Any] | None = None):
    """Context manager opening the root span for one request.

    Concurrent retrieval calls (asyncio.gather) must be scheduled from *inside*
    this context so their child spans attach to this trace — scheduling them
    before entering (e.g. via asyncio.create_task beforehand) detaches them
    into orphan traces instead.
    """
    client = get_langfuse_client()
    return client.start_as_current_observation(name=name, as_type="span", metadata=metadata)
