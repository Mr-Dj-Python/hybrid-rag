import ast
import inspect
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from hybrid_rag.graph import query as graph_query
from hybrid_rag.graph import store as graph_store
from hybrid_rag.graph.extract import EMPTY_RESULT, extract_entities


def _mock_litellm_response(content: str):
    message = MagicMock()
    message.content = content
    choice = MagicMock()
    choice.message = message
    response = MagicMock()
    response.choices = [choice]
    return response


async def test_extract_entities_parses_well_formed_json():
    raw = """{
      "ceo_name": "Elena Fontaine",
      "cfo_name": "Rajiv Patel",
      "subsidiaries": [{"name": "Meridian Logistics Arm", "acquired_year": 2021}]
    }"""
    mock = AsyncMock(return_value=_mock_litellm_response(raw))
    with patch("hybrid_rag.graph.extract.litellm.acompletion", new=mock):
        result = await extract_entities("some overview text")

    assert result["ceo_name"] == "Elena Fontaine"
    assert result["cfo_name"] == "Rajiv Patel"
    assert result["subsidiaries"] == [{"name": "Meridian Logistics Arm", "acquired_year": 2021}]


async def test_extract_entities_strips_markdown_code_fences():
    raw = '```json\n{"ceo_name": "Jane Doe", "cfo_name": null, "subsidiaries": []}\n```'
    mock = AsyncMock(return_value=_mock_litellm_response(raw))
    with patch("hybrid_rag.graph.extract.litellm.acompletion", new=mock):
        result = await extract_entities("some overview text")

    assert result["ceo_name"] == "Jane Doe"
    assert result["cfo_name"] is None
    assert result["subsidiaries"] == []


async def test_extract_entities_falls_back_to_empty_on_malformed_json():
    mock = AsyncMock(return_value=_mock_litellm_response("not json at all"))
    with patch("hybrid_rag.graph.extract.litellm.acompletion", new=mock):
        result = await extract_entities("some overview text")

    assert result == EMPTY_RESULT


def _assert_run_calls_use_plain_string_literals(module) -> None:
    """Lint-style guard: every `*.run(...)` call (session.run, the Cypher entry
    point) must pass a plain string literal as its first argument — never an
    f-string, .format() result, or %-formatted string. Dynamic values must
    flow through parameter kwargs instead. This is the project's standing
    rule against Cypher injection via free-text (e.g. LLM-extracted) values.
    """
    source = inspect.getsource(module)
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "run":
            if not node.args:
                continue
            first_arg = node.args[0]
            if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                continue
            pytest.fail(
                f"{module.__name__}: a *.run() call at line {node.lineno} does not pass a plain "
                "string literal as its query — Cypher must be parameterized, never built via "
                "f-string/.format()/%-formatting"
            )


def test_store_module_cypher_is_parameterized():
    _assert_run_calls_use_plain_string_literals(graph_store)


def test_query_module_cypher_is_parameterized():
    _assert_run_calls_use_plain_string_literals(graph_query)
