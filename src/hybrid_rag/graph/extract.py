import json
import re

import litellm

from hybrid_rag.config import get_settings
from hybrid_rag.observability.tracing import observe

EXTRACTION_PROMPT = """Extract structured data from the company overview text below. Respond with ONLY a JSON object (no markdown fences, no commentary) matching this exact shape:

{{
  "ceo_name": "<full name or null>",
  "cfo_name": "<full name or null>",
  "subsidiaries": [{{"name": "<subsidiary name>", "acquired_year": <year as integer or null>}}]
}}

Overview text:
{overview_text}"""

EMPTY_RESULT = {"ceo_name": None, "cfo_name": None, "subsidiaries": []}


def _parse_json_response(text: str) -> dict:
    # Strip markdown code fences if the model added them despite instructions.
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    return json.loads(cleaned)


@observe(name="graph.extract")
async def extract_entities(overview_text: str) -> dict:
    settings = get_settings()
    response = await litellm.acompletion(
        model=settings.llm_model,
        messages=[{"role": "user", "content": EXTRACTION_PROMPT.format(overview_text=overview_text)}],
        api_key=settings.anthropic_api_key,
    )
    raw = response.choices[0].message.content
    try:
        parsed = _parse_json_response(raw)
    except (json.JSONDecodeError, ValueError):
        return dict(EMPTY_RESULT)

    return {
        "ceo_name": parsed.get("ceo_name"),
        "cfo_name": parsed.get("cfo_name"),
        "subsidiaries": parsed.get("subsidiaries") or [],
    }
