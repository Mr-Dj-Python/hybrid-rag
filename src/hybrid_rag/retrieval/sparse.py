import asyncio
import time
from functools import lru_cache

from fastembed import SparseTextEmbedding
from qdrant_client.models import FieldCondition, Filter, MatchAny, SparseVector

from hybrid_rag.ingestion.pipeline import COLLECTION_NAME, get_qdrant_client
from hybrid_rag.observability.metrics import retrieval_latency_seconds
from hybrid_rag.observability.tracing import observe

SPARSE_MODEL_NAME = "Qdrant/bm25"


@lru_cache
def _get_model() -> SparseTextEmbedding:
    return SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)


def _embed_passage_sync(text: str) -> SparseVector:
    embedding = next(iter(_get_model().passage_embed([text])))
    return SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())


def _embed_query_sync(text: str) -> SparseVector:
    embedding = next(iter(_get_model().query_embed([text])))
    return SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())


async def embed_passage(text: str) -> SparseVector:
    # fastembed's ONNX inference is blocking CPU work — keep it off the event loop.
    return await asyncio.to_thread(_embed_passage_sync, text)


async def embed_query(text: str) -> SparseVector:
    return await asyncio.to_thread(_embed_query_sync, text)


@observe(name="retrieval.sparse")
async def search(query_text: str, allowed_scopes: list[str], top_k: int = 5) -> list[dict]:
    client = get_qdrant_client()
    started = time.perf_counter()
    sparse_vector = await embed_query(query_text)
    results = await client.query_points(
        collection_name=COLLECTION_NAME,
        query=sparse_vector,
        using="sparse",
        limit=top_k,
        query_filter=Filter(
            must=[FieldCondition(key="access_scope", match=MatchAny(any=allowed_scopes))]
        ),
    )
    retrieval_latency_seconds.labels(layer="sparse").observe(time.perf_counter() - started)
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
