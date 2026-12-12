from unittest.mock import patch

from hybrid_rag.retrieval.fusion import _reciprocal_rank_fusion, fuse


def _candidate(chunk_id: str, content: str = "some content") -> dict:
    return {"chunk_id": chunk_id, "content": content, "doc_id": "X", "section": "narrative", "fiscal_year": 2021}


def test_rrf_favors_items_ranked_highly_in_both_lists():
    dense = [_candidate("a"), _candidate("b"), _candidate("c")]
    sparse = [_candidate("b"), _candidate("a"), _candidate("c")]
    merged = _reciprocal_rank_fusion(dense, sparse)
    merged_ids = [c["chunk_id"] for c in merged]
    # "a" and "b" each appear in the top two of both lists -> should outrank "c".
    assert merged_ids.index("c") == 2


def test_rrf_tolerates_one_empty_list():
    dense = [_candidate("a"), _candidate("b")]
    merged = _reciprocal_rank_fusion(dense, [])
    assert [c["chunk_id"] for c in merged] == ["a", "b"]


def test_rrf_tolerates_both_empty():
    assert _reciprocal_rank_fusion([], []) == []


async def test_fuse_reranks_using_cross_encoder():
    dense = [_candidate("a", "irrelevant text"), _candidate("b", "highly relevant text")]
    sparse = []

    with patch("hybrid_rag.retrieval.fusion._rerank_sync", return_value=[0.1, 0.9]):
        result = await fuse("question", dense, sparse, top_k=5)

    assert [c["chunk_id"] for c in result] == ["b", "a"]


async def test_fuse_falls_back_to_rrf_order_when_reranker_fails():
    dense = [_candidate("a"), _candidate("b")]
    sparse = []

    with patch("hybrid_rag.retrieval.fusion._rerank_sync", side_effect=RuntimeError("model load failed")):
        result = await fuse("question", dense, sparse, top_k=5)

    assert [c["chunk_id"] for c in result] == ["a", "b"]


async def test_fuse_returns_empty_when_no_candidates():
    assert await fuse("question", [], [], top_k=5) == []
