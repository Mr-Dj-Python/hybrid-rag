import time
import uuid

from qdrant_client.models import Distance, FieldCondition, Filter, MatchAny, PointStruct, VectorParams

from hybrid_rag.caching.keys import DOC_VERSIONS_KEY, cachemeta_key
from hybrid_rag.caching.kv_cache import get_redis_client
from hybrid_rag.config import get_settings
from hybrid_rag.ingestion.pipeline import get_qdrant_client
from hybrid_rag.llm import embed
from hybrid_rag.observability.metrics import cache_hit_total
from hybrid_rag.observability.tracing import observe

CACHE_COLLECTION_NAME = "query_cache"
EMBEDDING_DIM = 1536


async def _ensure_cache_collection() -> None:
    client = get_qdrant_client()
    collections = await client.get_collections()
    existing = {c.name for c in collections.collections}
    if CACHE_COLLECTION_NAME not in existing:
        await client.create_collection(
            collection_name=CACHE_COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )


@observe(name="cache.semantic_lookup")
async def get_cached_answer(query: str, allowed_scopes: list[str]) -> dict | None:
    """The correctness-critical step: every source doc cited by a candidate
    cache hit is checked against the current docversions registry at *read
    time* — a cached answer is only served if ALL of its citations are still
    current, not just the top-scoring match. Falls through to a miss (and
    evicts the stale entry) the moment any one of them has changed.

    Also enforced here, matching every other retrieval layer: a cache entry
    is tagged at write time with the scopes it was generated under, and is
    only served back to a caller whose allowed_scopes is a superset of that —
    an unscoped semantic cache would otherwise bypass the access_scope
    filtering every other layer (dense/sparse/graph) already applies.
    """
    settings = get_settings()
    client = get_qdrant_client()
    redis_client = get_redis_client()
    await _ensure_cache_collection()

    query_vector = await embed(query)
    results = await client.query_points(
        collection_name=CACHE_COLLECTION_NAME,
        query=query_vector,
        limit=1,
        score_threshold=settings.semantic_cache_threshold,
        # Qdrant does the coarse "any overlap" filter (same style as every
        # other layer); the strict subset check below is the real gate.
        query_filter=Filter(must=[FieldCondition(key="access_scopes", match=MatchAny(any=allowed_scopes))]),
    )
    if not results.points:
        return None

    hit = results.points[0]
    cached_scopes: list[str] = hit.payload.get("access_scopes", [])
    if not cached_scopes or not all(scope in allowed_scopes for scope in cached_scopes):
        return None

    cached_versions: dict[str, int] = hit.payload["source_doc_versions"]
    if not cached_versions:
        # Defensive: an entry with no versioned citations can never be
        # staleness-checked, so it should never have been written — treat it
        # as a miss (and evict) if one somehow exists.
        await client.delete(collection_name=CACHE_COLLECTION_NAME, points_selector=[hit.id])
        return None
    for doc_id, cached_version in cached_versions.items():
        current_version = await redis_client.hget(DOC_VERSIONS_KEY, doc_id)
        if current_version is None or int(current_version) != cached_version:
            await client.delete(collection_name=CACHE_COLLECTION_NAME, points_selector=[hit.id])
            await redis_client.delete(cachemeta_key(hit.id))
            return None

    # A missing cachemeta key means the TTL already expired — treat that as a
    # miss (and evict the now-orphaned Qdrant point) rather than silently
    # resurrecting it, which is what hincrby's auto-create would otherwise do.
    if not await redis_client.exists(cachemeta_key(hit.id)):
        await client.delete(collection_name=CACHE_COLLECTION_NAME, points_selector=[hit.id])
        return None

    await redis_client.hincrby(cachemeta_key(hit.id), "hit_count", 1)
    await redis_client.expire(cachemeta_key(hit.id), settings.cache_ttl_seconds)
    cache_hit_total.labels(layer="semantic").inc()
    return {"answer": hit.payload["answer"], "sources": hit.payload["sources"]}


async def current_versions(doc_ids: set[str]) -> dict[str, int]:
    """Looks up each cited doc's current version from the docversions
    registry, for tagging a cache entry at write time."""
    redis_client = get_redis_client()
    versions: dict[str, int] = {}
    for doc_id in doc_ids:
        value = await redis_client.hget(DOC_VERSIONS_KEY, doc_id)
        if value is not None:
            versions[doc_id] = int(value)
    return versions


@observe(name="cache.semantic_write")
async def store_answer(
    query: str,
    answer: str,
    sources: list[dict],
    doc_versions: dict[str, int],
    access_scopes: list[str],
) -> None:
    if not doc_versions:
        # Nothing to staleness-check later — don't write an entry that could
        # never be correctly invalidated.
        return

    settings = get_settings()
    client = get_qdrant_client()
    redis_client = get_redis_client()
    await _ensure_cache_collection()

    query_vector = await embed(query)
    point_id = str(uuid.uuid4())
    await client.upsert(
        collection_name=CACHE_COLLECTION_NAME,
        points=[
            PointStruct(
                id=point_id,
                vector=query_vector,
                payload={
                    "answer": answer,
                    "sources": sources,
                    "source_doc_versions": doc_versions,
                    # The scopes this answer was generated under — a cache
                    # hit is only ever served back to a caller whose own
                    # allowed_scopes is a superset of this (get_cached_answer).
                    "access_scopes": sorted(set(access_scopes)),
                },
            )
        ],
    )
    await redis_client.hset(cachemeta_key(point_id), mapping={"hit_count": 0, "created_at": int(time.time())})
    await redis_client.expire(cachemeta_key(point_id), settings.cache_ttl_seconds)
