from collections.abc import Sequence
from typing import Any

from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from starlette.applications import Starlette

# Fed from the same code paths that already set the corresponding Langfuse
# span attributes — one source of truth per event, mirrored into both
# systems. Langfuse answers "show me this one trace in detail"; these answer
# "is faithfulness trending down over the last 6 hours" — Grafana's job is
# the live, continuous signals Langfuse doesn't aggregate over time on its
# own.
cache_hit_total = Counter("cache_hit_total", "Cache hits", ["layer"])  # layer=semantic|kv
cost_usd_total = Counter("cost_usd_total", "Cumulative LLM spend", ["model"])
llm_input_tokens_total = Counter("llm_input_tokens_total", "Prompt tokens sent", ["model"])
llm_output_tokens_total = Counter("llm_output_tokens_total", "Completion tokens received", ["model"])
llm_cache_read_tokens_total = Counter(
    "llm_cache_read_tokens_total", "Prompt-cache tokens read (cheap replay)", ["model"]
)
llm_cache_write_tokens_total = Counter(
    "llm_cache_write_tokens_total", "Prompt-cache tokens written (one-time cost)", ["model"]
)
retrieval_latency_seconds = Histogram(
    "retrieval_latency_seconds", "Per-layer retrieval latency", ["layer"]
)  # layer=dense|sparse|graph
degraded_mode_total = Counter("degraded_mode_total", "Fallback triggers", ["component", "reason"])
faithfulness_score = Histogram(
    "faithfulness_score",
    "Live sampled faithfulness",
    buckets=(0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0),
)
hallucination_flag_total = Counter(
    "hallucination_flag_total", "Sampled answers below the hallucination threshold"
)
prompt_injection_flagged_total = Counter(
    "prompt_injection_flagged_total", "Heuristic injection matches", ["source"]
)  # source=query|retrieved_chunk
auth_failure_total = Counter("auth_failure_total", "Rejected requests", ["reason"])  # reason=missing_key|invalid_key


def instrument_app(app: Starlette, dependencies: Sequence[Any] = ()) -> None:
    """Adds free per-route request-count/latency histograms (instrumentator)
    plus exposes every metric above at GET /metrics.

    `dependencies` (e.g. [Depends(verify_metrics_token)]) gates that endpoint —
    passed in by the caller rather than imported here, since security.auth
    already imports this module (for auth_failure_total) and importing it
    back would be circular.
    """
    Instrumentator().instrument(app).expose(app, dependencies=list(dependencies))
