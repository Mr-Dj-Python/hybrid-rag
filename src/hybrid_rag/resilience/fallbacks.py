import contextvars
import functools
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from hybrid_rag.observability.metrics import degraded_mode_total
from hybrid_rag.observability.tracing import get_langfuse_client

T = TypeVar("T")

# A mutable list set once per request (new_degraded_tracker) and appended to
# from any gathered child task that degrades — safe because asyncio.gather's
# child tasks each get a *copy* of the context, but copies share the same
# referenced list object, so mutations are visible to the parent that reads
# it after gather() completes.
_degraded: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "degraded_components", default=None
)


def new_degraded_tracker() -> list[str]:
    tracker: list[str] = []
    _degraded.set(tracker)
    return tracker


def mark_degraded(component: str, reason: str = "unknown") -> None:
    tracker = _degraded.get()
    if tracker is not None and component not in tracker:
        tracker.append(component)
    degraded_mode_total.labels(component=component, reason=reason).inc()


def with_fallback(component: str, default: T | Callable[[], T]) -> Callable:
    """Decorator for retrieval sources that may be down without that being a
    request-wide failure (e.g. graph). Catches any exception, records
    degraded_mode on the active Langfuse span and the request-level degraded
    tracker, and returns `default` (or the result of calling it, if
    callable) instead of propagating.

    Not used for every failure mode in the system — only where the fallback
    value is static. The reranker's fallback (M2, retrieval/fusion.py) needs
    the already-computed RRF-merged list, not a fixed default, so it keeps its
    own local try/except, calling mark_degraded() directly instead of using
    this decorator.
    """

    def decorator(func: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            try:
                return await func(*args, **kwargs)
            except Exception as exc:
                get_langfuse_client().update_current_span(
                    metadata={
                        "degraded_mode": True,
                        "component": component,
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                )
                mark_degraded(component, reason=type(exc).__name__)
                return default() if callable(default) else default

        return wrapper

    return decorator
