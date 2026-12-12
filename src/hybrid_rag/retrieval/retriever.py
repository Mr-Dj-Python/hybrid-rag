import asyncio

from hybrid_rag.graph import query as graph
from hybrid_rag.llm import embed
from hybrid_rag.observability.tracing import observe
from hybrid_rag.resilience.fallbacks import new_degraded_tracker
from hybrid_rag.retrieval import dense, fusion, sparse


@observe(name="retrieve")
async def retrieve(question: str, allowed_scopes: list[str], top_k: int = 5) -> tuple[list[dict], list[str]]:
    degraded = new_degraded_tracker()
    query_vector = await embed(question)
    # Scheduled inside this @observe()-decorated function so all three child
    # spans attach to this trace — creating the tasks before entering would
    # detach them into orphan traces instead. Dense is the one true single
    # point of failure (PRD) and is allowed to raise; sparse/graph degrade to
    # an empty list on failure (sparse: fusion weights it at zero; graph: see
    # resilience.fallbacks) rather than failing the whole request.
    dense_results, sparse_results, graph_results = await asyncio.gather(
        dense.search(query_vector, allowed_scopes, top_k=top_k),
        sparse.search(question, allowed_scopes, top_k=top_k),
        graph.search(question, allowed_scopes, top_k=top_k),
    )
    fused = await fusion.fuse(question, dense_results, sparse_results, graph_results, top_k=top_k)
    return fused, degraded
