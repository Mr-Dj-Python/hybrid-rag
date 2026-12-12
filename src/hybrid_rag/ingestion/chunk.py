from dataclasses import dataclass

from hybrid_rag.ingestion.parse import ParsedDocument

# access_scope is still hardcoded — multi-scope access control is future work
# beyond this single-tenant test corpus. source_doc_version is now computed
# per-document from content (ingestion/versioning.py) and passed in explicitly
# by chunk_document's caller (M4); this constant remains only as the fallback
# default for ad-hoc Chunk construction (e.g. in tests).
DEFAULT_SOURCE_DOC_VERSION = 1
DEFAULT_ACCESS_SCOPE = "public"


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    company: str
    section: str  # "overview" | "narrative" | "income_statement" | "balance_sheet"
    content: str
    fiscal_year: int | None = None
    source_doc_version: int = DEFAULT_SOURCE_DOC_VERSION
    access_scope: str = DEFAULT_ACCESS_SCOPE


def _table_to_text(title: str, company: str, rows: list[list[str]]) -> str:
    header, *data_rows = rows
    lines = [f"{title} (USD millions) for {company}:", " | ".join(header)]
    lines.extend(" | ".join(row) for row in data_rows)
    return "\n".join(lines)


def chunk_document(doc: ParsedDocument, source_doc_version: int = DEFAULT_SOURCE_DOC_VERSION) -> list[Chunk]:
    chunks = [
        Chunk(
            chunk_id=f"{doc.doc_id}-overview",
            doc_id=doc.doc_id,
            company=doc.company,
            section="overview",
            content=doc.overview_text,
            source_doc_version=source_doc_version,
        )
    ]
    # One chunk per fiscal-year narrative paragraph.
    for year, paragraph in sorted(doc.narrative_paragraphs.items()):
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}-narrative-{year}",
                doc_id=doc.doc_id,
                company=doc.company,
                section="narrative",
                content=paragraph,
                fiscal_year=year,
                source_doc_version=source_doc_version,
            )
        )
    # One chunk per table in its entirety — never split a table mid-row.
    chunks.append(
        Chunk(
            chunk_id=f"{doc.doc_id}-income-statement",
            doc_id=doc.doc_id,
            company=doc.company,
            section="income_statement",
            content=_table_to_text("Income Statement", doc.company, doc.income_statement_rows),
            source_doc_version=source_doc_version,
        )
    )
    chunks.append(
        Chunk(
            chunk_id=f"{doc.doc_id}-balance-sheet",
            doc_id=doc.doc_id,
            company=doc.company,
            section="balance_sheet",
            content=_table_to_text("Balance Sheet Summary", doc.company, doc.balance_sheet_rows),
            source_doc_version=source_doc_version,
        )
    )
    return chunks
