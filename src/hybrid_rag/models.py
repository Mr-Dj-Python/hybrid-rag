from pydantic import BaseModel


class IngestResponse(BaseModel):
    documents_ingested: int
    chunks_upserted: int
    versions: dict[str, int]


class SourceChunk(BaseModel):
    doc_id: str
    chunk_id: str
    section: str
    fiscal_year: int | None = None


class QueryRequest(BaseModel):
    question: str
    session_id: str | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    cache_hit: bool = False
    degraded_mode: list[str] = []
    trace_id: str | None = None
