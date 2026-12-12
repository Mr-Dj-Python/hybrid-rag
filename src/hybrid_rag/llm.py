import litellm

from hybrid_rag.config import get_settings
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
        {"role": "system", "content": system_prompt},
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
        )
        answer = response.choices[0].message.content
        usage = response.get("usage") or {}
        generation.update(
            output=answer,
            usage_details={
                "input": usage.get("prompt_tokens", 0),
                "output": usage.get("completion_tokens", 0),
            },
            cost_details={"total": litellm.completion_cost(completion_response=response)},
        )
        return answer
