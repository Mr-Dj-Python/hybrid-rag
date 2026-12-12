import time

from hybrid_rag.graph.store import get_neo4j_driver
from hybrid_rag.observability.metrics import retrieval_latency_seconds
from hybrid_rag.observability.tracing import observe
from hybrid_rag.resilience.fallbacks import with_fallback


async def _known_companies(allowed_scopes: list[str]) -> list[dict]:
    driver = get_neo4j_driver()
    async with driver.session() as session:
        result = await session.run(
            "MATCH (c:Company) WHERE c.access_scope IN $allowed_scopes "
            "RETURN c.ticker AS ticker, c.name AS name",
            allowed_scopes=allowed_scopes,
        )
        return [record.data() async for record in result]


def _match_company(question: str, companies: list[dict]) -> dict | None:
    lowered = question.lower()
    for company in companies:
        if company["ticker"].lower() in lowered or company["name"].lower() in lowered:
            return company
    # Looser fallback: a distinctive first word of the company name (e.g. "Meridian").
    for company in companies:
        first_word = company["name"].split()[0].lower()
        if len(first_word) > 3 and first_word in lowered:
            return company
    return None


async def _traverse(ticker: str, allowed_scopes: list[str]) -> dict | None:
    driver = get_neo4j_driver()
    async with driver.session() as session:
        result = await session.run(
            "MATCH (c:Company {ticker: $ticker}) WHERE c.access_scope IN $allowed_scopes "
            "OPTIONAL MATCH (ceo:Person)-[:CEO_OF]->(c) "
            "OPTIONAL MATCH (cfo:Person)-[:CFO_OF]->(c) "
            "OPTIONAL MATCH (c)-[acq:ACQUIRED]->(sub:Subsidiary) "
            "RETURN c.name AS company, ceo.name AS ceo, cfo.name AS cfo, "
            "collect({name: sub.name, year: acq.year}) AS subsidiaries",
            ticker=ticker,
            allowed_scopes=allowed_scopes,
        )
        record = await result.single()
    return record.data() if record is not None else None


def _facts_to_context(record: dict) -> str:
    facts = []
    if record.get("ceo"):
        facts.append(f"{record['company']}'s CEO is {record['ceo']}.")
    if record.get("cfo"):
        facts.append(f"{record['company']}'s CFO is {record['cfo']}.")
    for sub in record.get("subsidiaries") or []:
        if sub.get("name"):
            year_part = f" (acquired in {sub['year']})" if sub.get("year") else ""
            facts.append(f"{record['company']} owns subsidiary {sub['name']}{year_part}.")
    return " ".join(facts)


@observe(name="retrieval.graph")
@with_fallback(component="graph", default=list)
async def search(question: str, allowed_scopes: list[str], top_k: int = 5) -> list[dict]:
    started = time.perf_counter()
    try:
        companies = await _known_companies(allowed_scopes)
        matched = _match_company(question, companies)
        if matched is None:
            return []

        record = await _traverse(matched["ticker"], allowed_scopes)
        if record is None:
            return []

        content = _facts_to_context(record)
        if not content:
            return []

        return [
            {
                "chunk_id": f"{matched['ticker']}-graph",
                "doc_id": matched["ticker"],
                "section": "graph",
                "fiscal_year": None,
                "content": content,
                "score": 1.0,
            }
        ][:top_k]
    finally:
        retrieval_latency_seconds.labels(layer="graph").observe(time.perf_counter() - started)
