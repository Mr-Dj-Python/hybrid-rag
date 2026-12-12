import litellm

from hybrid_rag.config import get_settings
from hybrid_rag.observability.metrics import (
    cost_usd_total,
    llm_cache_read_tokens_total,
    llm_cache_write_tokens_total,
    llm_input_tokens_total,
    llm_output_tokens_total,
)
from hybrid_rag.observability.tracing import get_langfuse_client


async def embed(text: str) -> list[float]:
    settings = get_settings()
    response = await litellm.aembedding(
        model=settings.embedding_model,
        input=[text],
        api_key=settings.openai_api_key,
    )
    return response.data[0]["embedding"]


async def generate(system_prompt: str, user_message: str) -> str:
    settings = get_settings()
    client = get_langfuse_client()
    messages = [
        # cache_control marks this block as the cacheable prefix (Anthropic
        # prompt caching). system_prompt is the fixed instruction block
        # (security/prompt_guard.py) — stable byte-for-byte across every
        # request. Below Anthropic's ~1024-token minimum cacheable prefix,
        # this silently doesn't cache (no error, just cache_creation=0) —
        # harmless now, and ready to start paying off if the instructions
        # block grows (few-shot examples, tool defs, etc.).
        {
            "role": "system",
            "content": [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}],
        },
        {"role": "user", "content": user_message},
    ]
    with client.start_as_current_observation(
        name="generate",
        as_type="generation",
        model=settings.llm_model,
        input=messages,
    ) as generation:
        response = await litellm.acompletion(
            model=settings.llm_model,
            messages=messages,
            api_key=settings.anthropic_api_key,
            # Native LiteLLM fallback, not custom retry code — if the primary
            # provider errors, this one secondary model/key pair is tried before
            # giving up.
            fallbacks=[{"model": settings.llm_fallback_model, "api_key": settings.openai_api_key}],
        )
        answer = response.choices[0].message.content
        usage = response.get("usage") or {}
        fallback_used = response.model != settings.llm_model.split("/")[-1] and settings.llm_fallback_model.split("/")[-1] in (response.model or "")
        cost = litellm.completion_cost(completion_response=response)
        generation.update(
            output=answer,
            metadata={"fallback_used": fallback_used},
            usage_details={
                "input": usage.get("prompt_tokens", 0),
                "output": usage.get("completion_tokens", 0),
                "cache_read_input_tokens": usage.get("cache_read_input_tokens", 0),
                "cache_creation_input_tokens": usage.get("cache_creation_input_tokens", 0),
            },
            cost_details={"total": cost},
        )

        # Mirrored into Prometheus for live cost/token trend dashboards
        # (Grafana) — the actual model used (response.model), which differs
        # from settings.llm_model if the fallback was triggered.
        model_label = response.model or settings.llm_model
        llm_input_tokens_total.labels(model=model_label).inc(usage.get("prompt_tokens", 0))
        llm_output_tokens_total.labels(model=model_label).inc(usage.get("completion_tokens", 0))
        llm_cache_read_tokens_total.labels(model=model_label).inc(usage.get("cache_read_input_tokens", 0))
        llm_cache_write_tokens_total.labels(model=model_label).inc(usage.get("cache_creation_input_tokens", 0))
        cost_usd_total.labels(model=model_label).inc(cost)

        return answer
