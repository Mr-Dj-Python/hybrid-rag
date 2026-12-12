from hybrid_rag.ingestion.chunk import chunk_document
from hybrid_rag.ingestion.parse import ParsedDocument


def _sample_doc() -> ParsedDocument:
    return ParsedDocument(
        doc_id="TEST",
        company="Test Co.",
        overview_text="Test Co. was founded in 2000.",
        narrative_paragraphs={
            2021: "In fiscal year 2021, Test Co. reported revenue of $1.0M.",
            2022: "In fiscal year 2022, Test Co. reported revenue of $1.1M.",
        },
        income_statement_rows=[
            ["Year", "Revenue", "Net Income"],
            ["2021", "1.0", "0.1"],
            ["2022", "1.1", "0.2"],
        ],
        balance_sheet_rows=[
            ["Year", "Total Assets", "Total Liabilities"],
            ["2021", "5.0", "2.0"],
            ["2022", "5.5", "2.2"],
        ],
    )


def test_one_narrative_chunk_per_fiscal_year():
    chunks = chunk_document(_sample_doc())
    narrative_chunks = [c for c in chunks if c.section == "narrative"]
    assert {c.fiscal_year for c in narrative_chunks} == {2021, 2022}
    assert len(narrative_chunks) == 2


def test_one_overview_chunk():
    chunks = chunk_document(_sample_doc())
    overview_chunks = [c for c in chunks if c.section == "overview"]
    assert len(overview_chunks) == 1
    assert overview_chunks[0].fiscal_year is None


def test_tables_never_split_mid_row():
    chunks = chunk_document(_sample_doc())
    income_chunk = next(c for c in chunks if c.section == "income_statement")
    balance_chunk = next(c for c in chunks if c.section == "balance_sheet")

    # Every data row's cells must appear intact in the single table chunk —
    # none split across chunks or dropped.
    for row in [["2021", "1.0", "0.1"], ["2022", "1.1", "0.2"]]:
        assert " | ".join(row) in income_chunk.content
    for row in [["2021", "5.0", "2.0"], ["2022", "5.5", "2.2"]]:
        assert " | ".join(row) in balance_chunk.content

    assert sum(1 for c in chunks if c.section == "income_statement") == 1
    assert sum(1 for c in chunks if c.section == "balance_sheet") == 1


def test_every_chunk_carries_version_and_scope():
    chunks = chunk_document(_sample_doc())
    assert all(c.source_doc_version == 1 for c in chunks)
    assert all(c.access_scope == "public" for c in chunks)


def test_chunk_ids_are_unique():
    chunks = chunk_document(_sample_doc())
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
