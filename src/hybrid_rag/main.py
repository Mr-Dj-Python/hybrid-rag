import uuid

from fastapi import BackgroundTasks, Depends, FastAPI

from hybrid_rag.caching.semantic_cache import current_versions, get_cached_answer, store_answer
from hybrid_rag.ingestion.pipeline import run_ingestion
from hybrid_rag.llm import generate
from hybrid_rag.models import IngestResponse, QueryRequest, QueryResponse, SourceChunk
from hybrid_rag.observability.live_eval import maybe_sample_faithfulness
from hybrid_rag.observability.metrics import instrument_app
from hybrid_rag.observability.tracing import get_langfuse_client, start_root_span
from hybrid_rag.retrieval.retriever import retrieve
from hybrid_rag.security.auth import AuthContext, get_auth_context, verify_metrics_token
from hybrid_rag.security.prompt_guard import build_prompt

app = FastAPI(title="Hybrid RAG")
instrument_app(app, dependencies=[Depends(verify_metrics_token)])


@app.post("/ingest", response_model=IngestResponse)
async def ingest(auth: AuthContext = Depends(get_auth_context)) -> IngestResponse:
    result = await run_ingestion()
    return IngestResponse(**result)


@app.post("/query", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    background_tasks: BackgroundTasks,
    auth: AuthContext = Depends(get_auth_context),
) -> QueryResponse:
    session_id = request.session_id or str(uuid.uuid4())

    with start_root_span("query", metadata={"session_id": session_id, "endpoint": "/query"}) as root_span:
        trace_id = get_langfuse_client().get_current_trace_id()

        cached = await get_cached_answer(request.question, auth.allowed_scopes)
        if cached is not None:
            root_span.update(output=cached["answer"], metadata={"cache_hit": True})
            return QueryResponse(
                answer=cached["answer"],
                sources=[SourceChunk(**source) for source in cached["sources"]],
                cache_hit=True,
                degraded_mode=[],
                trace_id=trace_id,
            )

        candidates, degraded_mode = await retrieve(request.question, auth.allowed_scopes)
        contexts = [candidate["content"] for candidate in candidates]
        system_prompt, user_message, injection_flagged = build_prompt(request.question, contexts)
        answer = await generate(system_prompt, user_message)

        root_span.update(
            output=answer,
            metadata={"injection_flagged": injection_flagged, "degraded_mode": degraded_mode, "cache_hit": False},
        )

        sources = [
            {
                "doc_id": candidate["doc_id"],
                "chunk_id": candidate["chunk_id"],
                "section": candidate["section"],
                "fiscal_year": candidate["fiscal_year"],
            }
            for candidate in candidates
        ]
        # Only cache answers built from a healthy, untampered-with retrieval:
        # a degraded-mode answer (e.g. graph down) shouldn't be memoized as if
        # complete, and a flagged-injection answer must never be persisted to
        # a shared cache where it could be served back to other callers.
        if not degraded_mode and not injection_flagged:
            doc_versions = await current_versions({source["doc_id"] for source in sources})
            await store_answer(request.question, answer, sources, doc_versions, auth.allowed_scopes)

    # Scheduled after the trace above is already closed and the response is
    # about to be returned — never adds user-facing latency (see
    # observability/live_eval.py for the sampling-rate and scope rationale).
    background_tasks.add_task(maybe_sample_faithfulness, trace_id, request.question, answer, contexts)

    return QueryResponse(
        answer=answer,
        sources=[SourceChunk(**source) for source in sources],
        cache_hit=False,
        degraded_mode=degraded_mode,
        trace_id=trace_id,
    )
