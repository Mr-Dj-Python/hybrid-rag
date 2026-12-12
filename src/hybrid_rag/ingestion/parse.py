import re
from dataclasses import dataclass
from pathlib import Path

import pdfplumber

# Matches the title line produced by the test-corpus generator, e.g.
# "Meridian Fabrication Co. (MRDF)" -> company="Meridian Fabrication Co.", doc_id="MRDF"
TITLE_RE = re.compile(r"^(.+?)\s+\(([A-Z]+)\)\s*$")
YEAR_PARAGRAPH_RE = re.compile(r"(In fiscal year \d{4},.*?)(?=In fiscal year \d{4},|\Z)", re.DOTALL)
YEAR_RE = re.compile(r"In fiscal year (\d{4}),")


@dataclass
class ParsedDocument:
    doc_id: str
    company: str
    overview_text: str
    narrative_paragraphs: dict[int, str]
    income_statement_rows: list[list[str]]
    balance_sheet_rows: list[list[str]]


def _section_between(text: str, start_heading: str, end_heading: str) -> str:
    start = text.index(start_heading) + len(start_heading)
    end = text.index(end_heading, start)
    return text[start:end]


def _merge_tables(raw_tables: list[list[list[str]]]) -> list[list[list[str]]]:
    """Qdrant/pdfplumber split one logical table across a page break into two
    extract_tables() results — a header table and a headerless continuation.
    Merge continuation rows back into the preceding table rather than treating
    them as a separate (header-less) table.
    """
    merged: list[list[list[str]]] = []
    for table in raw_tables:
        if not table or not table[0]:
            continue
        is_header_row = table[0][0].strip().lower() == "year"
        if not is_header_row and merged and len(table[0]) == len(merged[-1][0]):
            merged[-1].extend(table)
        else:
            merged.append(list(table))
    return merged


def parse_pdf(path: Path) -> ParsedDocument:
    with pdfplumber.open(path) as pdf:
        full_text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        raw_tables = [table for page in pdf.pages for table in page.extract_tables()]

    first_line = full_text.splitlines()[0].strip()
    title_match = TITLE_RE.match(first_line)
    if not title_match:
        raise ValueError(f"Unrecognized title line in {path.name}: {first_line!r}")
    company, doc_id = title_match.group(1), title_match.group(2)

    overview_text = _section_between(full_text, "Company Overview", "Narrative Summary")
    narrative_text = _section_between(full_text, "Narrative Summary", "Income Statement")

    narrative_paragraphs: dict[int, str] = {}
    for paragraph in YEAR_PARAGRAPH_RE.findall(narrative_text):
        year_match = YEAR_RE.search(paragraph)
        if year_match:
            narrative_paragraphs[int(year_match.group(1))] = " ".join(paragraph.split())

    merged_tables = _merge_tables(raw_tables)
    income_statement_rows: list[list[str]] | None = None
    balance_sheet_rows: list[list[str]] | None = None
    for table in merged_tables:
        header = [cell.strip().lower() for cell in table[0]]
        if "revenue" in header:
            income_statement_rows = table
        elif "total assets" in header:
            balance_sheet_rows = table

    if income_statement_rows is None or balance_sheet_rows is None:
        raise ValueError(f"Could not locate both financial tables in {path.name}")

    return ParsedDocument(
        doc_id=doc_id,
        company=company,
        overview_text=" ".join(overview_text.split()),
        narrative_paragraphs=narrative_paragraphs,
        income_statement_rows=income_statement_rows,
        balance_sheet_rows=balance_sheet_rows,
    )
