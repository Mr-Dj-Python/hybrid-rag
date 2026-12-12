from functools import lru_cache

from neo4j import AsyncDriver, AsyncGraphDatabase

from hybrid_rag.config import get_settings


@lru_cache
def get_neo4j_driver() -> AsyncDriver:
    settings = get_settings()
    return AsyncGraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))


async def upsert_company_graph(
    *,
    doc_id: str,
    company: str,
    ceo_name: str | None,
    cfo_name: str | None,
    subsidiaries: list[dict],
    source_doc_version: int,
    access_scope: str,
) -> None:
    """Every statement below uses the driver's native parameter binding —
    never f-string/.format() interpolation — per the project's standing rule
    against Cypher injection via free-text (e.g. LLM-extracted) values."""
    driver = get_neo4j_driver()
    async with driver.session() as session:
        await session.run(
            "MERGE (c:Company {ticker: $ticker}) "
            "SET c.name = $company, c.source_doc_version = $source_doc_version, c.access_scope = $access_scope",
            ticker=doc_id,
            company=company,
            source_doc_version=source_doc_version,
            access_scope=access_scope,
        )

        if ceo_name:
            await session.run(
                "MATCH (c:Company {ticker: $ticker}) "
                "MERGE (p:Person {name: $name}) "
                "MERGE (p)-[r:CEO_OF]->(c) "
                "SET r.source_doc_version = $source_doc_version",
                ticker=doc_id,
                name=ceo_name,
                source_doc_version=source_doc_version,
            )

        if cfo_name:
            await session.run(
                "MATCH (c:Company {ticker: $ticker}) "
                "MERGE (p:Person {name: $name}) "
                "MERGE (p)-[r:CFO_OF]->(c) "
                "SET r.source_doc_version = $source_doc_version",
                ticker=doc_id,
                name=cfo_name,
                source_doc_version=source_doc_version,
            )

        for sub in subsidiaries:
            name = sub.get("name")
            if not name:
                continue
            await session.run(
                "MATCH (c:Company {ticker: $ticker}) "
                "MERGE (s:Subsidiary {name: $name}) "
                "MERGE (c)-[r:ACQUIRED]->(s) "
                "SET r.year = $year, r.source_doc_version = $source_doc_version",
                ticker=doc_id,
                name=name,
                year=sub.get("acquired_year"),
                source_doc_version=source_doc_version,
            )
