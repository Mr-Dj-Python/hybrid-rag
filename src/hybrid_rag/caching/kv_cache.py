import json
from functools import lru_cache

import redis.asyncio as redis
from qdrant_client.models import SparseVector

from hybrid_rag.caching.keys import chunk_key, chunkset_key
from hybrid_rag.config import get_settings
from hybrid_rag.observability.metrics import cache_hit_total


@lru_cache
def get_redis_client() -> redis.Redis:
    settings = get_settings()
    return redis.from_url(settings.redis_url, decode_responses=True)


async def get_cached_embeddings(
    doc_id: str, chunk_id: str, source_doc_version: int
) -> tuple[list[float], SparseVector] | None:
    """Exact-match cache for a chunk's already-computed dense+sparse vectors,
    skipping the embedding API calls entirely when the chunk's content hasn't
    changed since it was last ingested. No TTL — invalidated by version bump
    (invalidate_doc), not by expiry."""
    client = get_redis_client()
    raw = await client.get(chunk_key(doc_id, chunk_id))
    if raw is None:
        return None
    cached = json.loads(raw)
    if cached["source_doc_version"] != source_doc_version:
        return None
    sparse = SparseVector(indices=cached["sparse_indices"], values=cached["sparse_values"])
    cache_hit_total.labels(layer="kv").inc()
    return cached["dense_vector"], sparse


async def store_embeddings(
    doc_id: str,
    chunk_id: str,
    source_doc_version: int,
    dense_vector: list[float],
    sparse_vector: SparseVector,
) -> None:
    client = get_redis_client()
    payload = {
        "source_doc_version": source_doc_version,
        "dense_vector": dense_vector,
        "sparse_indices": list(sparse_vector.indices),
        "sparse_values": list(sparse_vector.values),
    }
    await client.set(chunk_key(doc_id, chunk_id), json.dumps(payload))
    await client.sadd(chunkset_key(doc_id), chunk_id)


async def invalidate_doc(doc_id: str) -> None:
    """Called when a document's computed version changes — actively deletes
    its cached chunk embeddings so re-ingestion re-embeds fresh content,
    rather than relying on expiry (there is none here)."""
    client = get_redis_client()
    chunk_ids = await client.smembers(chunkset_key(doc_id))
    if chunk_ids:
        await client.delete(*[chunk_key(doc_id, cid) for cid in chunk_ids])
    await client.delete(chunkset_key(doc_id))
