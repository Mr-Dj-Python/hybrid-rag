"""Deterministic Redis key builders. Centralized here so every cache module
agrees on the naming scheme — never use KEYS pattern-matching against these
in production (SMEMBERS on chunkset_key exists precisely to avoid that)."""

DOC_VERSIONS_KEY = "docversions"


def chunk_key(doc_id: str, chunk_id: str) -> str:
    return f"chunk:{doc_id}:{chunk_id}"


def chunkset_key(doc_id: str) -> str:
    return f"chunkset:{doc_id}"


def cachemeta_key(point_id: str) -> str:
    return f"cachemeta:{point_id}"


def normalize_question(question: str) -> str:
    return " ".join(question.strip().lower().split())
