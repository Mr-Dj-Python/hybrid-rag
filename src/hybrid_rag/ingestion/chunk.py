from dataclasses import dataclass

from hybrid_rag.ingestion.parse import ParsedDocument

# Hardcoded for M1 — real version-tagging (sha256-of-source → bump on re-ingest)
# and multi-scope access control land in M4/future work. The fields exist now so
# every retrieval filter that depends on them doesn't need retrofitting later.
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


def chunk_document(doc: ParsedDocument) -> list[Chunk]:
    chunks = [
        Chunk(
            chunk_id=f"{doc.doc_id}-overview",
            doc_id=doc.doc_id,
            company=doc.company,
            section="overview",
            content=doc.overview_text,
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
        )
    )
    chunks.append(
        Chunk(
            chunk_id=f"{doc.doc_id}-balance-sheet",
            doc_id=doc.doc_id,
            company=doc.company,
            section="balance_sheet",
            content=_table_to_text("Balance Sheet Summary", doc.company, doc.balance_sheet_rows),
        )
    )
    return chunks
