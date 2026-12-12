import random
from functools import lru_cache

import instructor
import litellm
from ragas.llms.litellm_llm import LiteLLMStructuredLLM
from ragas.metrics.collections import Faithfulness

from hybrid_rag.config import get_settings
from hybrid_rag.observability.metrics import faithfulness_score, hallucination_flag_total
from hybrid_rag.observability.tracing import get_langfuse_client


@lru_cache
def _build_ragas_llm() -> LiteLLMStructuredLLM:
    settings = get_settings()
    client = instructor.from_litellm(litellm.acompletion)
    return LiteLLMStructuredLLM(
        client=client,
        model=settings.llm_model,
        provider="anthropic",
        api_key=settings.anthropic_api_key,
    )


async def maybe_sample_faithfulness(trace_id: str, question: str, answer: str, contexts: list[str]) -> None:
    """Fire-and-forget background task (main.py's BackgroundTasks) — runs
    after the response is already sent, so it never adds user-facing latency.

    Samples at LIVE_FAITHFULNESS_SAMPLE_RATE (default 20%): one extra judge
    call for a single metric, not the full RAGAS suite, as a live drift
    *signal* — the nightly eval (M6) is the authoritative 100%-coverage
    measurement against the golden set. Scoped to the cache-miss path only:
    a cache hit's original contexts aren't retained in the cache payload,
    and that answer was already eligible for sampling when first generated.
    """
    settings = get_settings()
    if not contexts or random.random() >= settings.live_faithfulness_sample_rate:
        return

    faithfulness = Faithfulness(llm=_build_ragas_llm())
    result = await faithfulness.ascore(user_input=question, response=answer, retrieved_contexts=contexts)
    score = result.value

    faithfulness_score.observe(score)
    if score < settings.hallucination_threshold:
        hallucination_flag_total.inc()

    get_langfuse_client().create_score(name="faithfulness", value=score, trace_id=trace_id)
