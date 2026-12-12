import uuid
from functools import lru_cache
from pathlib import Path

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, PointStruct, SparseVectorParams, VectorParams

from hybrid_rag.config import get_settings
from hybrid_rag.graph.extract import extract_entities
from hybrid_rag.graph.store import upsert_company_graph
from hybrid_rag.ingestion.chunk import chunk_document
from hybrid_rag.ingestion.parse import parse_pdf
from hybrid_rag.llm import embed
from hybrid_rag.observability.tracing import observe

COLLECTION_NAME = "chunks"
EMBEDDING_DIM = 1536  # text-embedding-3-small

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "financial_pdfs"

# Stable per-chunk-id UUID5 namespace so re-ingesting a chunk overwrites the
# same Qdrant point instead of accumulating duplicates.
_POINT_ID_NAMESPACE = uuid.UUID("12345678-1234-5678-1234-567812345678")


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_POINT_ID_NAMESPACE, chunk_id))


@lru_cache
def get_qdrant_client() -> AsyncQdrantClient:
    settings = get_settings()
    return AsyncQdrantClient(url=settings.qdrant_url)


async def _ensure_collection(client: AsyncQdrantClient) -> None:
    collections = await client.get_collections()
    existing = {c.name for c in collections.collections}
    if COLLECTION_NAME in existing:
        info = await client.get_collection(COLLECTION_NAME)
        has_sparse = bool(info.config.params.sparse_vectors and "sparse" in info.config.params.sparse_vectors)
        if has_sparse:
            return
        # Schema predates sparse vectors (M1) — recreate. This is the local test
        # corpus only; re-ingestion fully repopulates it, so dropping is safe.
        await client.delete_collection(COLLECTION_NAME)

    await client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={"dense": VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE)},
        sparse_vectors_config={"sparse": SparseVectorParams()},
    )


@observe(name="ingest-pipeline")
async def run_ingestion() -> dict:
    # Deferred import: retrieval.sparse imports COLLECTION_NAME/get_qdrant_client
    # from this module, so importing it at module scope here would be circular.
    from hybrid_rag.retrieval.sparse import embed_passage as embed_sparse

    client = get_qdrant_client()
    await _ensure_collection(client)

    pdf_paths = sorted(DATA_DIR.glob("*.pdf"))
    total_chunks = 0
    versions: dict[str, int] = {}

    for path in pdf_paths:
        doc = parse_pdf(path)
        chunks = chunk_document(doc)
        points = []
        for chunk in chunks:
            dense_vector = await embed(chunk.content)
            sparse_vector = await embed_sparse(chunk.content)
            points.append(
                PointStruct(
                    id=_point_id(chunk.chunk_id),
                    vector={"dense": dense_vector, "sparse": sparse_vector},
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "company": chunk.company,
                        "section": chunk.section,
                        "content": chunk.content,
                        "fiscal_year": chunk.fiscal_year,
                        "source_doc_version": chunk.source_doc_version,
                        "access_scope": chunk.access_scope,
                    },
                )
            )
        await client.upsert(collection_name=COLLECTION_NAME, points=points)
        total_chunks += len(points)
        versions[doc.doc_id] = chunks[0].source_doc_version

        entities = await extract_entities(doc.overview_text)
        await upsert_company_graph(
            doc_id=doc.doc_id,
            company=doc.company,
            ceo_name=entities["ceo_name"],
            cfo_name=entities["cfo_name"],
            subsidiaries=entities["subsidiaries"],
            source_doc_version=chunks[0].source_doc_version,
            access_scope=chunks[0].access_scope,
        )

    return {
        "documents_ingested": len(pdf_paths),
        "chunks_upserted": total_chunks,
        "versions": versions,
    }
