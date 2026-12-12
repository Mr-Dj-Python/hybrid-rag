from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str = ""
    openai_api_key: str = ""
    llm_model: str = "anthropic/claude-sonnet-5"
    llm_fallback_model: str = "openai/gpt-4o-mini"
    embedding_model: str = "openai/text-embedding-3-small"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    qdrant_url: str = "http://localhost:6333"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "changeme"
    redis_url: str = "redis://localhost:6380/0"

    langfuse_host: str = "http://localhost:3001"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""

    semantic_cache_threshold: float = 0.95
    cache_ttl_seconds: int = 86400
    live_faithfulness_sample_rate: float = 0.2
    hallucination_threshold: float = 0.7

    api_key: str = ""
    # Separate from api_key on purpose: least-privilege — the Prometheus
    # scraper only needs read access to /metrics, not the ability to call
    # /ingest or /query.
    metrics_api_key: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
