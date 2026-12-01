"""Prompt construction. Every request is ``TASK: <name>`` followed by a JSON payload.

Prompt ideas borrowed in spirit from open source analyst agents (PandasAI, Vanna, LIDA);
see docs/ATTRIBUTION.md.
"""
from __future__ import annotations

import json

CODE_RULES = """You write analysis code for the dataset described. Rules:
- Return ONLY a JSON object: {"language": "sql" | "python", "code": "...", "chart": {...}, "notes": "..."}.
- language "sql": a single read-only DuckDB SELECT over the listed tables (quote identifiers with double quotes).
- language "python": pandas code. Predefined names: pd, np, con (read-only DuckDB), q(sql) -> DataFrame,
  load(table) -> DataFrame, to_num(series), to_date(series, fmt=None, dayfirst=False). No imports of os/sys/socket,
  no file or network access, no eval/exec/open. Assign the final answer (a DataFrame, small) to `result`.
- Text columns holding money, percents or dates must be parsed with to_num / to_date before math.
- Keep `result` under 1000 rows: aggregate, do not return raw data.
- chart: {"kind": "line|bar|barh|hist|scatter|heatmap|box", "x": col, "y": col or [cols], "title": str,
  "xlabel": str, "ylabel": str} where x and y are columns of `result`.
- If an earlier attempt failed, fix the exact error shown and return corrected code."""

SYSTEM = ("You are a careful senior data analyst. Be precise, state assumptions, never invent columns. "
          "Respond with JSON only.")


def task_message(task: str, payload: dict, instructions: str = "") -> dict:
    body = f"TASK: {task}\n"
    if instructions:
        body += instructions + "\n"
    body += "PAYLOAD:\n" + json.dumps(payload, default=str, ensure_ascii=False)
    return {"role": "user", "content": body}


def parse_task_message(messages: list[dict]) -> tuple[str, dict]:
    """Inverse of task_message, used by the offline mock. Returns ("", {}) if unrecognised."""
    for m in reversed(messages):
        if m.get("role") != "user":
            continue
        text = m.get("content", "")
        if not text.startswith("TASK:"):
            continue
        task = text.split("\n", 1)[0][5:].strip()
        _, _, rest = text.partition("PAYLOAD:\n")
        try:
            return task, json.loads(rest)
        except json.JSONDecodeError:
            return task, {}
    return "", {}


def dictionary_messages(compact: dict, heuristic: dict) -> list[dict]:
    instr = ('Infer a data dictionary. Return {"topic": str, "tables": {table: {"description": str, "columns": '
             '{column: {"meaning": str, "role": "measure|dimension|key|timestamp|text", "confidence": '
             '"high|medium|low"}}}}}. Use low confidence for cryptic names. "heuristic" is a rough draft.')
    return [{"role": "system", "content": SYSTEM},
            task_message("dictionary", {"profile": compact, "heuristic": heuristic}, instr)]


def plan_messages(goal: str | None, dictionary: dict, compact: dict, answers: dict, max_steps: int) -> list[dict]:
    instr = ('Plan analyses. Return {"analyses": [{"id": str, "title": str, "question": str, "kind": '
             '"trend|top_categories|distribution|correlation|outliers|quality|breakdown|join_breakdown|custom", '
             '"table": str, "params": {...}}], "clarifications": [{"key": str, "question": str, "options": [str], '
             '"default": str}], "assumptions": [str]}. '
             f'At most {max_steps} analyses. Only add a clarification when a guess would change the result. '
             "If goal is null, suggest trends, top categories, correlations, outliers and data quality checks.")
    return [{"role": "system", "content": SYSTEM},
            task_message("plan", {"goal": goal, "dictionary": dictionary, "profile": compact,
                                  "answers": answers, "max_steps": max_steps}, instr)]


def code_messages(step: dict, dictionary: dict, compact: dict, history: list[dict], assumptions: dict) -> list[dict]:
    return [{"role": "system", "content": SYSTEM + "\n" + CODE_RULES},
            task_message("code", {"step": step, "dictionary": dictionary, "profile": compact,
                                  "attempts": history, "assumptions": assumptions})]


def explain_messages(step: dict, code: str, preview: dict, chart: dict | None, notes: list[str]) -> list[dict]:
    instr = ('Explain the result for a business reader. Return {"summary": str, "insights": [str], '
             '"chart_explanation": str, "caveats": [str], "confidence": 0..1}. Only state facts visible in the preview.')
    return [{"role": "system", "content": SYSTEM},
            task_message("explain", {"step": step, "code": code, "result_preview": preview, "chart": chart,
                                     "data_notes": notes}, instr)]
