import time

from qdrant_client.models import FieldCondition, Filter, MatchAny

from hybrid_rag.ingestion.pipeline import COLLECTION_NAME, get_qdrant_client
from hybrid_rag.observability.metrics import retrieval_latency_seconds
from hybrid_rag.observability.tracing import observe


@observe(name="retrieval.dense")
async def search(query_vector: list[float], allowed_scopes: list[str], top_k: int = 5) -> list[dict]:
    client = get_qdrant_client()
    started = time.perf_counter()
    results = await client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        using="dense",
        limit=top_k,
        query_filter=Filter(
            must=[FieldCondition(key="access_scope", match=MatchAny(any=allowed_scopes))]
        ),
    )
    retrieval_latency_seconds.labels(layer="dense").observe(time.perf_counter() - started)
    return [
        {
            "chunk_id": point.payload["chunk_id"],
            "doc_id": point.payload["doc_id"],
            "section": point.payload["section"],
            "fiscal_year": point.payload.get("fiscal_year"),
            "content": point.payload["content"],
            "score": point.score,
        }
        for point in results.points
    ]
