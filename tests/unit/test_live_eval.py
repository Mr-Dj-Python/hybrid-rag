from unittest.mock import AsyncMock, MagicMock, patch

from hybrid_rag.observability.live_eval import maybe_sample_faithfulness


async def test_skips_when_no_contexts():
    with patch("hybrid_rag.observability.live_eval.Faithfulness") as mock_faithfulness:
        await maybe_sample_faithfulness("trace-1", "question", "answer", [])
    mock_faithfulness.assert_not_called()


async def test_skips_when_not_sampled():
    with (
        patch("hybrid_rag.observability.live_eval.random.random", return_value=0.99),
        patch("hybrid_rag.observability.live_eval.Faithfulness") as mock_faithfulness,
    ):
        await maybe_sample_faithfulness("trace-1", "question", "answer", ["some context"])
    mock_faithfulness.assert_not_called()


async def test_scores_and_records_metrics_when_sampled():
    mock_result = MagicMock(value=0.42)
    mock_instance = MagicMock()
    mock_instance.ascore = AsyncMock(return_value=mock_result)

    with (
        patch("hybrid_rag.observability.live_eval.random.random", return_value=0.0),
        patch("hybrid_rag.observability.live_eval.Faithfulness", return_value=mock_instance),
        patch("hybrid_rag.observability.live_eval.faithfulness_score") as mock_hist,
        patch("hybrid_rag.observability.live_eval.hallucination_flag_total") as mock_counter,
        patch("hybrid_rag.observability.live_eval.get_langfuse_client") as mock_client_getter,
    ):
        mock_client = MagicMock()
        mock_client_getter.return_value = mock_client

        await maybe_sample_faithfulness("trace-1", "question", "answer", ["some context"])

    mock_instance.ascore.assert_awaited_once_with(
        user_input="question", response="answer", retrieved_contexts=["some context"]
    )
    mock_hist.observe.assert_called_once_with(0.42)
    mock_counter.inc.assert_called_once()  # 0.42 < default hallucination_threshold (0.7)
    mock_client.create_score.assert_called_once_with(name="faithfulness", value=0.42, trace_id="trace-1")
