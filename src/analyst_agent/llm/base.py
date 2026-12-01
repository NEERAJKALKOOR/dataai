"""Provider-agnostic chat interface with optional tool calling."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = ""


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None


class LLMError(RuntimeError):
    """Raised when the provider call fails (network, auth, bad response)."""


class LLM:
    """Subclasses implement ``chat``.

    ``messages`` is a list of {"role": "system"|"user"|"assistant", "content": str}.
    ``tools`` is an optional list of {"name", "description", "parameters": JSON schema}.
    The agent labels each request with a ``TASK: <name>`` line at the top of the last user
    message; real models ignore that, the offline mock uses it to route.
    """
    name = "base"

    def chat(self, messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0,
             json_mode: bool = False) -> LLMResponse:
        raise NotImplementedError


_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)


def extract_json(text: str) -> Any:
    """Parse JSON from model output, tolerating code fences and surrounding prose.
    Raises ValueError when nothing parseable is found."""
    if text is None:
        raise ValueError("empty response")
    candidates = [text.strip()]
    candidates += [m.strip() for m in _FENCE.findall(text)]
    for c in list(candidates):
        for open_c, close_c in (("{", "}"), ("[", "]")):
            i, j = c.find(open_c), c.rfind(close_c)
            if 0 <= i < j:
                candidates.append(c[i:j + 1])
    for c in candidates:
        for variant in (c, re.sub(r",\s*([}\]])", r"\1", c)):  # trailing commas
            try:
                return json.loads(variant)
            except (json.JSONDecodeError, TypeError):
                continue
    raise ValueError("no valid JSON found in model output")
