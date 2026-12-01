"""Anthropic Messages API client. Env vars: ANTHROPIC_API_KEY, ANALYST_MODEL."""
from __future__ import annotations

import os
import time

import requests

from .base import LLM, LLMError, LLMResponse, ToolCall


class AnthropicLLM(LLM):
    name = "anthropic"

    def __init__(self, model: str | None = None, api_key: str | None = None, base_url: str | None = None,
                 timeout: float = 120.0, max_retries: int = 3, max_tokens: int = 4096):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY") or ""
        self.base_url = (base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").rstrip("/")
        self.model = model or os.environ.get("ANALYST_MODEL") or "claude-3-5-haiku-latest"
        self.timeout, self.max_retries, self.max_tokens = timeout, max_retries, max_tokens

    def chat(self, messages, tools=None, temperature=0.0, json_mode=False) -> LLMResponse:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        convo = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        body: dict = {"model": self.model, "max_tokens": self.max_tokens, "temperature": temperature,
                      "messages": convo}
        if system:
            body["system"] = system
        if tools:
            body["tools"] = [{"name": t["name"], "description": t.get("description", ""),
                              "input_schema": t.get("parameters", {"type": "object", "properties": {}})}
                             for t in tools]
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        last = None
        for attempt in range(self.max_retries):
            try:
                r = requests.post(f"{self.base_url}/v1/messages", headers=headers, json=body, timeout=self.timeout)
            except requests.RequestException as e:
                last = LLMError(f"request failed: {e}")
                continue
            if r.status_code in (429, 500, 502, 503, 504, 529) and attempt < self.max_retries - 1:
                last = LLMError(f"HTTP {r.status_code}: {r.text[:200]}")
                time.sleep(min(2 ** attempt, 8))
                continue
            if r.status_code >= 400:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
            return self._parse(r.json())
        raise last or LLMError("request failed")

    @staticmethod
    def _parse(data: dict) -> LLMResponse:
        if not isinstance(data, dict) or "content" not in data:
            raise LLMError(f"unexpected response shape: {str(data)[:300]}")
        text, calls = [], []
        for block in data["content"]:
            if block.get("type") == "text":
                text.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                calls.append(ToolCall(block.get("name", ""), block.get("input") or {}, block.get("id", "")))
        return LLMResponse(text="".join(text), tool_calls=calls, raw=data)
