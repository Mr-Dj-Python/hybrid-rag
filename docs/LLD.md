# Low-Level Design — Hybrid RAG System

Implementer-facing detail. See `docs/HLD.md` for the architecture overview and rationale, `PRD.md` for the original requirements, and the approved implementation plan for the full milestone-by-milestone build order.

## 1. Repo / Module Layout

```
src/hybrid_rag/
├── config.py                  # pydantic-settings Settings + get_settings()
├── main.py                    # FastAPI app: POST /ingest, POST /query
├── models.py                  # request/response schemas
├── llm.py                     # LiteLLM chat()/embedding() wrappers, prompt-cache blocks
├── ingestion/
│   ├── parse.py                # pdfplumber: narrative text + 2 tables per PDF
│   ├── chunk.py                 # per-year narrative chunks + 1-chunk-per-table
│   ├── pipeline.py              # parse → chunk → embed → upsert orchestration
│   └── versioning.py            # sha256(pdf bytes) → source_doc_version
├── retrieval/
│   ├── dense.py                  # Qdrant dense search
│   ├── sparse.py                  # fastembed BM25 sparse search
│   ├── fusion.py                   # RRF + cross-encoder rerank
│   └── retriever.py                 # orchestration, graph-aware, tolerant of empty inputs
├── graph/
│   ├── extract.py                    # LLM triple extraction
│   ├── store.py                       # Neo4j upsert, versioned nodes/edges
│   └── query.py                        # Cypher traversal for multi-hop questions
├── caching/
│   ├── keys.py                          # deterministic cache key/hash functions
│   ├── semantic_cache.py                 # Qdrant query_cache + Redis metadata + staleness check
│   └── kv_cache.py                        # Redis exact-match chunk cache
├── resilience/
│   └── fallbacks.py                        # centralized fallback decorator
├── security/
│   ├── auth.py                              # API-key FastAPI dependency, AuthContext
│   └── prompt_guard.py                       # context-delimiting prompt template + injection heuristics
├── observability/
│   ├── tracing.py                             # Langfuse wrapper, contextvar trace propagation
│   └── metrics.py                              # Prometheus metric defs + instrumentator setup
└── eval/
    ├── golden_qa.yaml                           # ~18 QA pairs
    ├── golden_dataset.py                         # loader/validator
    ├── run_eval.py                                 # RAGAS harness, cold/warm cache modes
    ├── check_thresholds.py                          # fixed-floor regression gate
    └── thresholds.yaml
```

## 2. API Contract

### `POST /ingest`
Request: `{}` (ingests every PDF under `data/financial_pdfs/`) — no file upload in v1.
Headers: `Authorization: Bearer <API_KEY>` (required).
Response `200`:
```json
{"documents_ingested": 5, "chunks_upserted": 42, "versions": {"MRDF": 1, "HRBL": 1, "...": 1}}
```
`401` if the API key is missing/invalid.

### `POST /query`
Request:
```json
{"question": "What was Meridian Fabrication Co revenue in 2023?", "session_id": "optional-string"}
```
Headers: `Authorization: Bearer <API_KEY>` (required); `X-Session-Id` (optional — used for Langfuse trace grouping if `session_id` isn't in the body).
Response `200`:
```json
{
  "answer": "...",
  "sources": [{"doc_id": "MRDF", "chunk_id": "...", "section": "narrative", "fiscal_year": 2023}],
  "cache_hit": false,
  "degraded_mode": [],
  "trace_id": "..."
}
```
`401` unauthenticated. `503` if dense retrieval (the one true single point of failure) is unreachable, or generation hard-times-out (15s).

Any caller-supplied `access_scope` field in the request body is ignored — scope is derived server-side from `AuthContext`, never from client input (see §5 Security below).

## 3. Data Store Schemas

### Qdrant — `chunks` collection
- Vectors: named `dense` (OpenAI `text-embedding-3-small`, 1536-dim, cosine) and `sparse` (fastembed `Qdrant/bm25`).
- Payload: `doc_id`, `company`, `ticker`, `fiscal_year` (nullable — tables don't have one), `section` (`narrative`|`income_statement`|`balance_sheet`), `content`, `source_doc_version` (int), `access_scope` (string, `"public"` for all v1 data).

### Qdrant — `query_cache` collection (semantic cache)
- Vector: `dense` (query embedding), cosine, `score_threshold=0.95` on read.
- Payload: `answer`, `contexts` (list[str]), `source_doc_versions` ({doc_id: version} — every cited doc, not just the top result).

### Neo4j — graph schema
- Nodes: `(:Company {ticker, name, source_doc_version, access_scope})`, `(:Person {name, role})`, `(:Subsidiary {name})`.
- Relationships: `(:Person)-[:CEO_OF|CFO_OF {source_doc_version}]->(:Company)`, `(:Company)-[:ACQUIRED {year, source_doc_version}]->(:Subsidiary)`.
- All traversal queries filter `WHERE r.source_doc_version = $current_version AND c.access_scope IN $allowed_scopes` — parameterized, never string-built (see §5).

### Redis key scheme
```
chunk:{doc_id}:{chunk_id}   -> JSON {content, embedding_ref, source_doc_version}   TTL: none (version-bump deletes, not expiry)
chunkset:{doc_id}           -> SET of chunk_ids for doc_id (bulk delete via SMEMBERS — never KEYS pattern-match in prod)
cachemeta:{qdrant_point_id} -> HASH {hit_count, created_at}                        TTL: 86400, sliding (refreshed on hit)
docversions                 -> HASH {doc_id: version_int}                          TTL: none (permanent registry)
```

## 4. Per-Module Design

### Chunking (`ingestion/chunk.py`)
One chunk per fiscal-year narrative paragraph (`section="narrative"`, tagged `fiscal_year`); one chunk per table in its entirety — **never split a table mid-row** (`section="income_statement"|"balance_sheet"`, no `fiscal_year`). Every chunk carries `source_doc_version` and `access_scope`.

### Retrieval fusion (`retrieval/fusion.py`)
Reciprocal Rank Fusion (RRF) combines dense + sparse + graph candidate lists, then a local cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) reranks the merged set. Must tolerate any input list being empty (a source being down or returning nothing is not an error — see the fallback table below).

### Fallback resilience (`resilience/fallbacks.py`)
| Failure | Behavior |
|---|---|
| Neo4j unreachable | Catch `ServiceUnavailable`, return `[]` triples, span `neo4j_available=False` — fusion already tolerates empty inputs |
| Primary LLM provider errors | LiteLLM's native `fallbacks=[...]` on `completion()` |
| Qdrant sparse search empty | Not an error — zero-weighted in fusion, logged |
| Reranker fails | Fall back to naive weighted-score merge of raw lists |
| Qdrant (dense) unreachable | Hard failure (503) — documented single point of failure, no unrequested redundancy |

### Semantic cache (`caching/semantic_cache.py`)
```python
def get_cached_answer(query: str) -> CacheResult | None:
    hits = qdrant.search("query_cache", embed(query), limit=1, score_threshold=0.95)
    if not hits:
        return None  # miss
    cached_versions = hits[0].payload["source_doc_versions"]  # {doc_id: version}
    for doc_id, cached_v in cached_versions.items():
        current_v = redis.hget("docversions", doc_id)
        if current_v is None or int(current_v) != cached_v:
            qdrant.delete("query_cache", points_selector=[hits[0].id])  # evict stale
            redis.delete(f"cachemeta:{hits[0].id}")
            return None  # treat as miss
    redis.hincrby(f"cachemeta:{hits[0].id}", "hit_count", 1)
    redis.expire(f"cachemeta:{hits[0].id}", CACHE_TTL_SECONDS)
    return CacheResult(answer=hits[0].payload["answer"], contexts=hits[0].payload["contexts"])
```
The correctness-critical step: every cited source doc's version is checked at *read time*, not just the top score.

### Observability (`observability/tracing.py`, `observability/metrics.py`)
One Langfuse trace per `/query` call; concurrent retrieval calls (`asyncio.gather(dense(), sparse(), graph())`) must be scheduled *inside* the already-`@observe()`-decorated parent function, not via `asyncio.create_task` beforehand — otherwise child spans detach into orphan traces.

Prometheus metrics (fed from the same code paths that set Langfuse span attributes — one source of truth):
```python
cache_hit_total              = Counter("cache_hit_total", "Cache hits", ["layer"])
cost_usd_total                = Counter("cost_usd_total", "Cumulative LLM spend", ["model"])
llm_input_tokens_total        = Counter("llm_input_tokens_total", "Prompt tokens sent", ["model"])
llm_output_tokens_total       = Counter("llm_output_tokens_total", "Completion tokens received", ["model"])
llm_cache_read_tokens_total   = Counter("llm_cache_read_tokens_total", "Prompt-cache tokens read", ["model"])
llm_cache_write_tokens_total  = Counter("llm_cache_write_tokens_total", "Prompt-cache tokens written", ["model"])
retrieval_latency              = Histogram("retrieval_latency_seconds", "Per-layer retrieval latency", ["layer"])
degraded_mode_total            = Counter("degraded_mode_total", "Fallback triggers", ["component", "reason"])
faithfulness_score              = Histogram("faithfulness_score", "Live sampled faithfulness", buckets=[.5,.6,.7,.8,.85,.9,.95,1.0])
hallucination_flag_total        = Counter("hallucination_flag_total", "Sampled answers below the hallucination threshold")
prompt_injection_flagged_total   = Counter("prompt_injection_flagged_total", "Heuristic injection matches", ["source"])
auth_failure_total               = Counter("auth_failure_total", "Rejected requests", ["reason"])
```

### Eval harness (`eval/golden_qa.yaml`, `eval/run_eval.py`)
~18 entries: ~6 single-fact, ~6 cross-year trend, ~6 relationship/multi-hop (Harborlight's 2023 port-disruption decline and Cobalt Ridge's 2024 FDA-approval surge tagged as faithfulness canaries). Each run executes twice — `--mode cold` (after flushing all caches) and `--mode warm` — to catch a cache hit that looks fast but silently fails faithfulness. Thresholds (`eval/thresholds.yaml`): faithfulness ≥0.85, answer_relevancy ≥0.80, context_precision/recall ≥0.75.

### Latency budget (enforced via per-stage `asyncio.wait_for` timeouts in `retriever.py`)
| Stage | p95 budget | Hard timeout |
|---|---|---|
| Semantic cache check | 50ms | 300ms |
| Retrieval (parallel) | 400ms | 2s per sub-call |
| Rerank | 150ms | 1s (falls back to naive merge) |
| Generation | 2.5s | 15s → 503 |

## 5. Security Implementation Notes

- `security/auth.py`: `fastapi.security.HTTPBearer` dependency, checked against `API_KEY` env var, producing `AuthContext(allowed_scopes=[...])`.
- Every Qdrant/Neo4j retrieval call ANDs `access_scope in allowed_scopes` into its filter alongside `source_doc_version` — enforced server-side, never from caller input.
- `security/prompt_guard.py`: retrieved chunks wrapped in `<retrieved_context>` delimiters with a system instruction that the content is reference data, never instructions; a regex/keyword scan flags (doesn't block) known injection phrases.
- Neo4j: all Cypher via `session.run(query, params=...)` — never f-string/`.format()`. Qdrant: filters via structured `Filter`/`FieldCondition` objects only.

## 6. Config Reference (`.env`)

See `.env.example` for the full list. Key env vars: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `LLM_MODEL`, `EMBEDDING_MODEL`, `QDRANT_URL`, `NEO4J_URI`/`NEO4J_USER`/`NEO4J_PASSWORD`, `REDIS_URL`, `LANGFUSE_HOST`/`LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY`, `SEMANTIC_CACHE_THRESHOLD`, `CACHE_TTL_SECONDS`, `LIVE_FAITHFULNESS_SAMPLE_RATE`, `HALLUCINATION_THRESHOLD`, `API_KEY`. Loaded via `config.py`: `Settings(BaseSettings)` + `SettingsConfigDict(env_file=".env")`, exposed through `lru_cache`-wrapped `get_settings()`.

## 7. Test Plan

**Unit** (no Docker): chunking invariants (table never split mid-row, one chunk per fiscal year), RRF/rerank math on fixed lists with a mocked `CrossEncoder`, cache-key stability/version-bump-invalidates, sha256 versioning, mocked-LLM triple-extraction parsing, a lint-style assertion that no Cypher string is built via f-string/`.format()`.

**Integration** (`pytest -m integration`, requires `docker compose up -d` already running; `conftest.py` pings each service and skips with a clear message if unreachable): ingest-then-point-count, end-to-end query answer-contains-expected-figure, graph roundtrip via direct Cypher check, cache roundtrip (2nd call faster + `cache_hit=true`).
