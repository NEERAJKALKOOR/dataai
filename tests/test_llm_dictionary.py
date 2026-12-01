import json

import pytest

from analyst_agent import llm as llm_mod
from analyst_agent.dictionary import build_dictionary, heuristic_dictionary
from analyst_agent.llm import AnthropicLLM, LLMError, MockLLM, OpenAICompatLLM, extract_json, get_llm
from analyst_agent.llm.base import LLM, LLMResponse
from analyst_agent.loaders import load
from analyst_agent.profiler import profile


class Fixed(LLM):
    name = "fixed"

    def __init__(self, text):
        self.text = text

    def chat(self, messages, tools=None, temperature=0.0, json_mode=False):
        return LLMResponse(text=self.text)


@pytest.fixture(scope="module")
def sales_profile(sample_dir):
    return profile(load(sample_dir / "sales.csv")).to_dict()


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure!\n```json\n{"a": [1, 2,]}\n```\nbye') == {"a": [1, 2]}
    assert extract_json('text {"a": 1} text') == {"a": 1}
    for bad in ("", "no json", "{broken", None):
        with pytest.raises(ValueError):
            extract_json(bad)


def test_heuristic_roles(sales_profile):
    d = heuristic_dictionary(sales_profile, "sales")
    assert d.topic.startswith("sales")
    assert d.role("sales", "order_id") == "key"
    assert d.role("sales", "order_date") == "timestamp"
    assert d.role("sales", "region") == "dimension"
    assert "unit_price" in d.columns_by_role("sales", "measure")


@pytest.mark.parametrize("text", ["not json at all", "[]", '{"topic": "x"}', '{"topic": "x", "tables": {}}',
                                  '{"tables": {"sales": {"columns": {"region": {"meaning": "r", "role": "bogus"}}}}}'])
def test_malformed_llm_json_is_handled(sales_profile, text):
    d = build_dictionary(sales_profile, Fixed(text), "sales")
    assert d.tables["sales"].columns["order_id"].role == "key"
    assert set(d.tables["sales"].columns) == {c["name"] for c in sales_profile["tables"][0]["columns"]}
    if text.startswith('{"tables"'):
        assert d.tables["sales"].columns["region"].role == "dimension"


def test_llm_error_falls_back(sales_profile):
    class Boom(Fixed):
        def chat(self, *a, **k):
            raise LLMError("down")
    d = build_dictionary(sales_profile, Boom(""), "sales")
    assert d.source == "heuristic" and d.warnings


def test_mock_dictionary_roundtrip(sales_profile):
    d = build_dictionary(sales_profile, MockLLM(), "sales")
    assert d.source in ("llm", "llm+heuristic") and d.tables["sales"].columns["region"].role == "dimension"


def test_get_llm(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL", "ANALYST_LLM"):
        monkeypatch.delenv(k, raising=False)
    assert get_llm().name == "mock"
    assert isinstance(get_llm("ollama"), OpenAICompatLLM)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert isinstance(get_llm(), AnthropicLLM)
    with pytest.raises(ValueError):
        get_llm("nope")


class FakeResp:
    def __init__(self, data, status=200):
        self._d, self.status_code, self.text = data, status, json.dumps(data)

    def json(self):
        return self._d


def test_openai_compat_parsing(monkeypatch):
    seen = {}

    def post(url, headers=None, json=None, timeout=None):
        seen.update(url=url, headers=headers, body=json)
        return FakeResp({"choices": [{"message": {"content": "hi", "tool_calls": [
            {"id": "1", "function": {"name": "run", "arguments": '{"x": 1}'}}]}}]})
    monkeypatch.setattr("analyst_agent.llm.openai_compat.requests.post", post)
    c = OpenAICompatLLM(model="m", base_url="http://localhost:11434/v1/", api_key="k")
    r = c.chat([{"role": "user", "content": "x"}], tools=[{"name": "run", "parameters": {"type": "object"}}])
    assert r.text == "hi" and r.tool_calls[0].arguments == {"x": 1}
    assert seen["url"] == "http://localhost:11434/v1/chat/completions"
    assert seen["body"]["tools"][0]["function"]["name"] == "run"


def test_openai_http_error(monkeypatch):
    monkeypatch.setattr("analyst_agent.llm.openai_compat.requests.post", lambda *a, **k: FakeResp({"e": 1}, 401))
    with pytest.raises(LLMError):
        OpenAICompatLLM(api_key="k").chat([{"role": "user", "content": "x"}])


def test_anthropic_parsing(monkeypatch):
    seen = {}

    def post(url, headers=None, json=None, timeout=None):
        seen.update(body=json, headers=headers)
        return FakeResp({"content": [{"type": "text", "text": "hello"},
                                     {"type": "tool_use", "id": "t", "name": "run", "input": {"a": 2}}]})
    monkeypatch.setattr("analyst_agent.llm.anthropic.requests.post", post)
    r = AnthropicLLM(api_key="k").chat([{"role": "system", "content": "s"}, {"role": "user", "content": "x"}])
    assert r.text == "hello" and r.tool_calls[0].arguments == {"a": 2}
    assert seen["body"]["system"] == "s" and seen["body"]["messages"] == [{"role": "user", "content": "x"}]
