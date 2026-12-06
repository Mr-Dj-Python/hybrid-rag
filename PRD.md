# Hybrid RAG System — Product Requirements Document

## 1. Summary

A production-ready Retrieval-Augmented Generation system combining dense vector
search, sparse (BM25) search, and graph-based relationship retrieval, with
full observability, automated faithfulness evaluation, and multi-layer
caching for cost and latency control.

## 2. Goals

- Answer natural-language questions over an ingested document corpus with
  high faithfulness (answers grounded in retrieved source, not hallucinated).
- Correctly answer relationship/multi-hop questions ("how is X related to Y"),
  not just single-chunk similarity lookups.
- Keep p95 latency and per-query cost bounded and observable in production.
- Catch retrieval/prompt/model regressions automatically, on a nightly cadence,
  before they reach users.

## 3. Non-Goals

- Not building a general-purpose agent framework — scope is RAG only.
- Not targeting multi-tenant SaaS in v1 — single corpus, single deployment.
- Not implementing full GraphRAG (community summarization, hierarchical
  clustering) — a focused entity/relationship extraction layer only.

## 4. Architecture

### 4.1 Model layer
- **LiteLLM** as the unified client over Anthropic, OpenAI, and
  self-hosted models (Ollama/vLLM). Per-call token/cost accounting built in.

### 4.2 Retrieval (hybrid, 3-way fusion)
- **Dense semantic search** — Qdrant, embeddings via the configured provider.
- **Sparse search (BM25-style)** — Qdrant sparse vectors, same store as dense.
- **Graph/relationship retrieval** — Neo4j. Ingestion runs an LLM extraction
  pass producing entity/relationship triples, stored as graph nodes/edges.
  Queried for relationship and multi-hop questions, fused with vector results
  via a reranker (cross-encoder, local).

### 4.3 Caching (3 layers)
- **Semantic cache** — Qdrant collection (`query_cache`) storing
  query-embedding → answer + context, cosine-threshold hit (>0.95). Redis
  holds TTL/eviction/hit-count metadata.
- **KV cache (retrieval)** — Redis, exact-match cache for chunk-id →
  content/embedding lookups in front of Qdrant.
- **LLM prompt caching (KV cache, model layer)** — stable prefix structure
  (system prompt + retrieved context) using Anthropic `cache_control` /
  OpenAI automatic prompt caching, to avoid reprocessing static context.

### 4.4 Cache & graph invalidation (correctness-critical)
Every cache entry and graph node is tagged with `source_doc_version`. On
re-ingestion of a document, its version is bumped; stale cache entries and
graph nodes referencing the old version are invalidated rather than served.
This prevents confidently-wrong answers after source documents change.

### 4.5 Observability
- **Langfuse** (self-hosted) — traces every retrieval + generation span:
  latency, tokens, cost, and cache hit/miss as a span attribute per layer
  (semantic cache, KV cache, prompt cache).
- Dashboards: p50/p95/p99 latency per stage, cost per query, cache hit rates,
  faithfulness score trend.

### 4.6 Evaluation / CI
- **RAGAS** scores: faithfulness, answer relevancy, context precision,
  context recall — against a golden Q&A dataset.
- Nightly scheduled job (GitHub Actions cron) runs the full eval suite
  against both cache-hit and cache-miss paths (a stale cache hit can look
  fast while silently failing faithfulness), logs scores to Langfuse,
  alerts on regression threshold. Not PR-gating in v1.

## 5. Production Concerns

| Concern | Approach |
|---|---|
| Latency budget | Per-stage timeout (retrieval, graph lookup, rerank, generation); streaming generation |
| Cost | LiteLLM cost accounting + semantic cache to cut redundant LLM calls |
| Correctness | Cache/graph invalidation on re-ingestion; nightly faithfulness eval |
| Failure handling | Fallback to dense-only retrieval if graph/sparse layer errors; fallback model if primary provider errors |

## 6. Open Questions / Future Work

- PR-gating eval thresholds (deferred — nightly only for v1).
- GraphRAG-style community summarization if simple triples prove
  insufficient for complex multi-hop questions.
- Multi-tenant corpus isolation.

## 7. Test Data

`data/financial_pdfs/` — 5 synthetic (fictional) companies, 5 years of
financial records each, mixed narrative text + tables, used as the
ingestion/eval corpus for retrieval and relationship-extraction testing.
These are fabricated for testing purposes only and do not represent any
real company.
