import asyncio
from functools import lru_cache

from sentence_transformers import CrossEncoder

from hybrid_rag.config import get_settings
from hybrid_rag.observability.tracing import observe
from hybrid_rag.resilience.fallbacks import mark_degraded

RRF_K = 60  # standard Reciprocal Rank Fusion damping constant


@lru_cache
def _get_reranker() -> CrossEncoder:
    settings = get_settings()
    return CrossEncoder(settings.reranker_model)


def _reciprocal_rank_fusion(*ranked_lists: list[dict]) -> list[dict]:
    """Merge already-ranked candidate lists keyed by chunk_id. Tolerates any
    list being empty — a source being down or returning nothing is not an
    error, just a zero contribution to that candidate's fused score."""
    scores: dict[str, float] = {}
    candidates: dict[str, dict] = {}
    for ranked_list in ranked_lists:
        for rank, candidate in enumerate(ranked_list):
            chunk_id = candidate["chunk_id"]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
            candidates.setdefault(chunk_id, candidate)
    return sorted(candidates.values(), key=lambda c: scores[c["chunk_id"]], reverse=True)


def _rerank_sync(question: str, candidates: list[dict]) -> list[float]:
    reranker = _get_reranker()
    pairs = [(question, candidate["content"]) for candidate in candidates]
    return list(reranker.predict(pairs))


@observe(name="rerank")
async def fuse(
    question: str,
    dense_results: list[dict],
    sparse_results: list[dict],
    graph_results: list[dict] | None = None,
    top_k: int = 5,
) -> list[dict]:
    merged = _reciprocal_rank_fusion(dense_results, sparse_results, graph_results or [])
    if not merged:
        return []
    try:
        scores = await asyncio.to_thread(_rerank_sync, question, merged)
        ranked = sorted(zip(merged, scores), key=lambda pair: pair[1], reverse=True)
        return [candidate for candidate, _ in ranked[:top_k]]
    except Exception as exc:
        # Reranker failed to load/score — degrade to RRF order rather than
        # failing the request outright (degraded relevance beats a 500).
        mark_degraded("reranker", reason=type(exc).__name__)
        return merged[:top_k]
