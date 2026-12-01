"""OpenAI-compatible chat completions (OpenAI, Ollama, vLLM, LM Studio, Groq, ...).

Env vars: OPENAI_API_KEY, OPENAI_BASE_URL (default https://api.openai.com/v1; Ollama is
http://localhost:11434/v1), ANALYST_MODEL.
"""
from __future__ import annotations

import json
import os

import requests

from .base import LLM, LLMError, LLMResponse, ToolCall


class OpenAICompatLLM(LLM):
    name = "openai"

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None,
                 timeout: float = 120.0, max_retries: int = 3):
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or ""
        self.model = model or os.environ.get("ANALYST_MODEL") or "gpt-4o-mini"
        self.timeout, self.max_retries = timeout, max_retries

    def chat(self, messages, tools=None, temperature=0.0, json_mode=False) -> LLMResponse:
        body: dict = {"model": self.model, "messages": messages, "temperature": temperature}
        if tools:
            body["tools"] = [{"type": "function", "function": {
                "name": t["name"], "description": t.get("description", ""),
                "parameters": t.get("parameters", {"type": "object", "properties": {}})}} for t in tools]
        if json_mode and not tools:
            body["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last = None
        for attempt in range(self.max_retries):
            try:
                r = requests.post(f"{self.base_url}/chat/completions", headers=headers, json=body,
                                  timeout=self.timeout)
            except requests.RequestException as e:
                last = LLMError(f"request failed: {e}")
                continue
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                last = LLMError(f"HTTP {r.status_code}: {r.text[:200]}")
                import time
                time.sleep(min(2 ** attempt, 8))
                continue
            if r.status_code >= 400:
                if json_mode and "response_format" in body:  # server without json mode support
                    body.pop("response_format")
                    continue
                raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
            return self._parse(r.json())
        raise last or LLMError("request failed")

    @staticmethod
    def _parse(data: dict) -> LLMResponse:
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected response shape: {str(data)[:300]}") from e
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            args = fn.get("arguments") or "{}"
            try:
                args = json.loads(args) if isinstance(args, str) else dict(args)
            except json.JSONDecodeError:
                args = {"_raw": args}
            calls.append(ToolCall(fn.get("name", ""), args, tc.get("id", "")))
        return LLMResponse(text=msg.get("content") or "", tool_calls=calls, raw=data)
