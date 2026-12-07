# High-Level Design — Hybrid RAG System

## 1. Goals & Non-Goals

**Goals** (see `PRD.md` §2 for full detail):
- Answer natural-language questions over an ingested document corpus with high faithfulness — answers grounded in retrieved source, not hallucinated.
- Correctly answer relationship / multi-hop questions ("how is X related to Y"), not just single-chunk similarity lookups.
- Keep p95 latency and per-query cost bounded and observable in production.
- Catch retrieval/prompt/model regressions automatically, nightly, before they reach users.

**Non-goals** (v1):
- Not a general-purpose agent framework — scope is RAG only.
- Not multi-tenant SaaS — single corpus, single local deployment (Docker Compose, no cloud/K8s).
- Not full GraphRAG (community summarization, hierarchical clustering) — a focused entity/relationship extraction layer only.

## 2. Architecture Overview

```mermaid
flowchart LR
    Client -->|Bearer API key| API[FastAPI]
    subgraph API[FastAPI /query]
        Auth[Auth + access_scope] --> Guard[Prompt-guard template]
        Guard --> Cache{Semantic cache?}
        Cache -- hit --> Resp[Response]
        Cache -- miss --> Retrieve[Retrieve: dense + sparse + graph, parallel]
        Retrieve --> Rerank[Rerank]
        Rerank --> Generate[Generate, prompt-cached]
        Generate --> Resp
    end
    Retrieve --> Qdrant[(Qdrant)]
    Retrieve --> Neo4j[(Neo4j)]
    API --> Redis[(Redis: KV cache + semantic-cache metadata)]
    API --> Langfuse[[Langfuse: per-trace detail]]
    API --> Prometheus[[Prometheus]] --> Grafana[[Grafana: live dashboards + alerts]]
```

Ingestion (`POST /ingest`) is the same shape in reverse: parse PDFs → chunk → embed → upsert to Qdrant (dense + sparse vectors) → extract entities/relationships via an LLM pass → upsert to Neo4j — all tagged with a `source_doc_version` and `access_scope` that every later read filters on.

## 3. Major Components

| Component | Responsibility |
|---|---|
| **Ingestion** | Parse PDF text + tables, chunk (one per fiscal-year narrative, one per whole table — never split mid-row), embed, upsert dense+sparse vectors and graph triples, version-tag everything |
| **Retrieval** | 3-way fusion: Qdrant dense + Qdrant sparse (BM25-style) + Neo4j graph traversal, combined via a local cross-encoder reranker; tolerant of any single source being empty or unavailable |
| **Caching** | Three layers: app-level semantic cache (Qdrant `query_cache` + Redis metadata), Redis exact-match KV cache for chunk lookups, and LLM-provider prompt caching (Anthropic `cache_control`) on the stable system-prompt prefix |
| **Graph** | LLM-driven entity/relationship extraction at ingestion; Neo4j stores and serves multi-hop traversal queries |
| **Observability** | Langfuse traces every span (latency/tokens/cost/cache-hit) per request; Prometheus + Grafana give live operational dashboards and drift/hallucination-rate alerting |
| **Security** | API-key auth, mandatory `access_scope` filter enforced at every retrieval layer, prompt-injection containment + heuristic flagging, parameterized Cypher/Qdrant queries only |
| **Eval** | RAGAS (faithfulness, answer relevancy, context precision/recall) against a golden QA set, run nightly in CI against both cache-hit and cache-miss paths |

## 4. Technology Choices

| Choice | Rationale |
|---|---|
| LiteLLM | Unified Anthropic/OpenAI/Ollama client, per-call cost accounting, built-in model fallback |
| Qdrant | One store for both dense and sparse vectors — avoids running a separate BM25 engine alongside the vector DB |
| Neo4j | Mature graph store with parameterized Cypher, used for relationship/multi-hop retrieval |
| Redis | KV cache + semantic-cache metadata (TTL/eviction/hit-count) |
| Langfuse (self-hosted) | Per-trace LLM observability purpose-built for this; also hosts the nightly eval dataset-run scores |
| Prometheus + Grafana | Live, continuous operational signals (cost/token burn, cache hit rate, latency, hallucination-rate drift) that Langfuse doesn't aggregate over time on its own |
| RAGAS | Standard faithfulness/relevancy/precision/recall metrics — not hand-rolled |
| FastAPI | `/ingest` + `/query`, async-friendly, minimal boilerplate |
| `uv` | Dependency management (already installed locally, no `poetry`) |
| Docker Compose | Local-only v1 deployment — no cloud/K8s complexity until actually needed |

## 5. Non-Functional Requirements (summary — full detail in `PRD.md` and the implementation plan)

**SLOs** (internal targets): cache-miss p95 ≤3.5s / p50 ≤1.8s; cache-hit p95 ≤300ms; nightly faithfulness ≥0.85; live hallucination rate <5%; `/query` availability 99.9%/month.

**SLA** (external commitment, looser margin, activates once there's a real external consumer): cache-miss p95 ≤5s; faithfulness ≥0.80; availability 99.5%/month.

**Security posture:** API-key auth on every route; `access_scope` + `source_doc_version` as mandatory filters at every retrieval layer (dense, sparse, graph, semantic cache); all backing services bound to `127.0.0.1` only; prompt-injection containment via context-delimiting plus a lightweight heuristic flag (not a full ML classifier — not justified at this corpus scale); all Cypher/Qdrant queries parameterized, never string-built.

**Cost model (estimated):** ≈$0.006–0.007 per cache-miss query, <$0.0001 on a cache hit, landing around $3–7 per 1,000 queries depending on measured cache-hit rate; nightly eval ≈$18/month; ingestion a one-time ≈$0.05.

## 6. Out of Scope / Future Work

- PR-gating eval thresholds (nightly-only in v1).
- GraphRAG-style community summarization, if simple triples prove insufficient for complex multi-hop questions.
- Multi-tenant corpus isolation, per-user JWT auth (v1 uses one shared API key — there's no multi-user requirement yet).
- Cloud/Kubernetes deployment.
