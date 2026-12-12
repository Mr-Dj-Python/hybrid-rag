import asyncio

from hybrid_rag.llm import embed
from hybrid_rag.observability.tracing import observe
from hybrid_rag.retrieval import dense, fusion, sparse


@observe(name="retrieve")
async def retrieve(question: str, allowed_scopes: list[str], top_k: int = 5) -> list[dict]:
    query_vector = await embed(question)
    # Scheduled inside this @observe()-decorated function so both child spans
    # attach to this trace — creating the tasks before entering would detach
    # them into orphan traces instead.
    dense_results, sparse_results = await asyncio.gather(
        dense.search(query_vector, allowed_scopes, top_k=top_k),
        sparse.search(question, allowed_scopes, top_k=top_k),
    )
    return await fusion.fuse(question, dense_results, sparse_results, top_k=top_k)
