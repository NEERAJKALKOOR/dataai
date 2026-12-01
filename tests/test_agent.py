import json
from pathlib import Path

import pandas as pd
import pytest

from analyst_agent.agent import Agent
from analyst_agent.llm import MockLLM
from analyst_agent.llm.base import LLM, LLMResponse
from analyst_agent.prompts import parse_task_message

ROOT = Path(__file__).resolve().parents[1]
ALL_SAMPLES = sorted(p.name for p in (ROOT / "sample_data").iterdir()) if (ROOT / "sample_data").exists() else []


class Wrapper(LLM):
    """Delegates to the mock but lets a test tamper with answers per task."""
    name = "wrapped"

    def __init__(self, tamper):
        self.inner, self.tamper, self.code_calls = MockLLM(), tamper, 0

    def chat(self, messages, tools=None, temperature=0.0, json_mode=False):
        task, _ = parse_task_message(messages)
        if task == "code":
            self.code_calls += 1
        out = self.tamper(task, self.code_calls, self.inner.chat(messages))
        return out


@pytest.mark.parametrize("name", ALL_SAMPLES or ["sales.csv"])
def test_end_to_end_every_sample(sample_dir, tmp_path, name):
    res = Agent(llm="mock", timeout=60).analyze(sample_dir / name, out_dir=tmp_path / "o")
    assert Path(res.report_path).exists() and Path(res.html_path).exists() and Path(res.json_path).exists()
    assert res.chart_paths and all(Path(p).stat().st_size > 1000 for p in res.chart_paths)
    assert all(s.status == "ok" for s in res.steps), [(s.title, s.notes) for s in res.steps if s.status != "ok"]
    md = Path(res.report_path).read_text()
    assert "## Data dictionary" in md and "![" in md
    json.loads(Path(res.json_path).read_text())


def test_retry_loop_fixes_failing_snippet(sample_dir, tmp_path):
    def tamper(task, n, resp):
        if task == "code" and n <= 2:  # first two calls (step 1 attempts) return broken code
            data = json.loads(resp.text)
            data["code"] = "result = df_that_does_not_exist" if n == 1 else "result = 1 +"
            return LLMResponse(text=json.dumps(data))
        return resp
    res = Agent(llm=Wrapper(tamper)).analyze(sample_dir / "sales.csv", out_dir=tmp_path)
    s = res.steps[0]
    assert s.status == "ok" and s.retries == 2 and len(s.attempts) == 3
    assert "NameError" in s.attempts[0]["error"] and "SyntaxError" in s.attempts[1]["error"]
    assert s.confidence < 0.9


def test_error_text_is_fed_back(sample_dir, tmp_path):
    seen = []

    def tamper(task, n, resp):
        return resp
    w = Wrapper(tamper)
    orig = w.inner.chat

    def spy(messages, **k):
        t, payload = parse_task_message(messages)
        if t == "code":
            seen.append(payload["attempts"])
        return orig(messages, **k)
    w.inner.chat = spy

    def tamper2(task, n, resp):
        if task == "code" and n == 1:
            return LLMResponse(text=json.dumps({"language": "python", "code": "result = nope"}))
        return resp
    w.tamper = tamper2
    Agent(llm=w, max_steps=1).analyze(sample_dir / "sales.csv", out_dir=tmp_path)
    assert any(a and "NameError" in a[-1]["error"] for a in seen)


def test_step_fails_cleanly_after_max_retries(sample_dir, tmp_path):
    def tamper(task, n, resp):
        if task == "code":
            return LLMResponse(text=json.dumps({"language": "python", "code": "result = boom"}))
        return resp
    res = Agent(llm=Wrapper(tamper), max_retries=2, max_steps=2).analyze(sample_dir / "sales.csv", out_dir=tmp_path)
    assert all(s.status in ("ok", "failed") for s in res.steps)
    # real (non-mock) model failing: the last attempt uses built-in template code and recovers
    assert all(s.status == "ok" for s in res.steps)
    assert any("template" in " ".join(s.flags) for s in res.steps)


def test_garbage_llm_still_produces_report(sample_dir, tmp_path):
    class Garbage(LLM):
        name = "garbage"

        def chat(self, *a, **k):
            return LLMResponse(text="I am sorry, I cannot do that. ```not json```")
    res = Agent(llm=Garbage(), max_retries=1).analyze(sample_dir / "sales.csv", out_dir=tmp_path)
    assert Path(res.report_path).exists() and res.steps
    assert all(s.status == "ok" for s in res.steps)  # built-in fallbacks took over
    assert res.dictionary.source == "heuristic"


def test_unsafe_code_is_rejected_and_retried(sample_dir, tmp_path):
    def tamper(task, n, resp):
        if task == "code" and n == 1:
            return LLMResponse(text=json.dumps({"language": "python", "code": "import os\nresult = os.listdir('/')"}))
        return resp
    res = Agent(llm=Wrapper(tamper), max_steps=1).analyze(sample_dir / "sales.csv", out_dir=tmp_path)
    assert res.steps[0].attempts[0]["error"].startswith("UnsafeCode")
    assert res.steps[0].status == "ok"


def test_goal_drives_plan(sample_dir, tmp_path):
    res = Agent(llm="mock").analyze(sample_dir / "sales.csv", goal="show the trend of unit_price over time",
                                    out_dir=tmp_path)
    assert res.steps[0].kind == "trend"
    assert any("unit_price" in a for a in res.assumptions)
    res = Agent(llm="mock").analyze(sample_dir / "sales.csv", goal="find outliers", out_dir=tmp_path / "b")
    assert res.steps[0].kind == "outliers"


def test_vague_goal_asks_clarification(sample_dir, tmp_path):
    asked = []

    def clarify(q, options, default):
        asked.append((q, options, default))
        return options[-1]
    res = Agent(llm="mock", clarify=clarify).analyze(sample_dir / "sales.csv", goal="make it better", out_dir=tmp_path)
    assert asked and res.clarifications[0]["interactive"]
    assert any("You answered" in a for a in res.assumptions)


def test_non_interactive_states_assumption(sample_dir, tmp_path):
    res = Agent(llm="mock").analyze(sample_dir / "sales.csv", goal="make it better", out_dir=tmp_path)
    assert res.clarifications and not res.clarifications[0]["interactive"]
    assert any(a.startswith("Assumed") for a in res.assumptions)


def test_ambiguous_dates_clarified(tmp_path):
    p = tmp_path / "amb.csv"
    pd.DataFrame({"d": [f"0{i % 9 + 1}/0{(i * 2) % 9 + 1}/2023" for i in range(40)], "v": range(40)}).to_csv(p, index=False)
    res = Agent(llm="mock", clarify=lambda q, o, d: "month-first").analyze(p, out_dir=tmp_path / "o")
    assert any("dayfirst" in c["key"] for c in res.clarifications)
    assert all(s.status == "ok" for s in res.steps)


def test_low_confidence_flagged_in_report(sample_dir, tmp_path):
    res = Agent(llm="mock").analyze(sample_dir / "zero_bytes.csv", out_dir=tmp_path)
    md = Path(res.report_path).read_text()
    assert "LOW CONFIDENCE" in md
    assert Path(res.html_path).read_text().count("<img") >= 1


def test_large_sampled_file_notes_assumption(sample_dir, tmp_path):
    res = Agent(llm="mock").analyze(sample_dir / "big_1m.csv", out_dir=tmp_path)
    assert any("random sample" in a for a in res.assumptions)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        Agent(llm="mock").analyze(tmp_path / "nope.csv")


def test_html_escapes_content(tmp_path):
    p = tmp_path / "x.csv"
    pd.DataFrame({"<script>alert(1)</script>": ["a", "b", "c"] * 5, "v": range(15)}).to_csv(p, index=False)
    res = Agent(llm="mock").analyze(p, out_dir=tmp_path / "o")
    assert "<script>alert" not in Path(res.html_path).read_text()
