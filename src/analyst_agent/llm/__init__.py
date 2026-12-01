"""LLM providers. ``get_llm("mock" | "openai" | "ollama" | "anthropic" | "auto")``."""
from __future__ import annotations

import os

from .anthropic import AnthropicLLM
from .base import LLM, LLMError, LLMResponse, ToolCall, extract_json
from .mock import MockLLM
from .openai_compat import OpenAICompatLLM

__all__ = ["LLM", "LLMError", "LLMResponse", "ToolCall", "extract_json", "MockLLM", "OpenAICompatLLM",
           "AnthropicLLM", "get_llm"]


def get_llm(provider: str | None = None, model: str | None = None, base_url: str | None = None) -> LLM:
    """Build a provider. ``auto`` picks Anthropic or OpenAI from env keys, else the offline mock."""
    p = (provider or os.environ.get("ANALYST_LLM") or "auto").lower()
    if p == "auto":
        if os.environ.get("ANTHROPIC_API_KEY"):
            p = "anthropic"
        elif os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_BASE_URL"):
            p = "openai"
        else:
            p = "mock"
    if p == "mock":
        return MockLLM()
    if p == "openai":
        return OpenAICompatLLM(model=model, base_url=base_url)
    if p == "ollama":
        return OpenAICompatLLM(model=model or os.environ.get("ANALYST_MODEL") or "llama3.1",
                               base_url=base_url or os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434/v1",
                               api_key="ollama")
    if p == "anthropic":
        return AnthropicLLM(model=model, base_url=base_url)
    raise ValueError(f"unknown LLM provider {provider!r} (use mock, openai, ollama, anthropic or auto)")
