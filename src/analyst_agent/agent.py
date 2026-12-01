"""The analyst agent: load, profile, build a dictionary, plan, write and run code, explain, report.

    from analyst_agent.agent import Agent
    result = Agent().analyze("sales.csv", goal="which region sells most?")
    print(result.report_path, result.chart_paths)
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

from . import charts, report
from .dictionary import DataDictionary, build_dictionary, compact_profile
from .llm import LLM, LLMError, MockLLM, extract_json, get_llm
from .loaders import Dataset, load
from .profiler import Profile, profile as make_profile
from .prompts import code_messages, explain_messages, plan_messages
from .sandbox import Sandbox

LOW_CONFIDENCE = 0.6
KINDS = {"trend", "top_categories", "distribution", "correlation", "outliers", "quality", "breakdown",
         "join_breakdown", "custom"}

ClarifyFn = Callable[[str, list, str], "str | None"]
ProgressFn = Callable[[str, str], None]


@dataclass
class StepResult:
    id: str
    title: str
    question: str
    kind: str
    table: str
    params: dict
    status: str = "pending"          # ok / failed
    language: str = ""
    code: str = ""
    attempts: list[dict] = field(default_factory=list)   # one entry per try: {n, ok, error, language}
    frame: pd.DataFrame | None = None
    total_rows: int = 0
    truncated: bool = False
    chart_path: str | None = None
    chart_spec: dict | None = None
    explanation: dict = field(default_factory=dict)
    confidence: float = 0.0
    flags: list[str] = field(default_factory=list)
    notes: str = ""

    @property
    def retries(self) -> int:
        return max(0, len(self.attempts) - 1)

    @property
    def low_confidence(self) -> bool:
        return self.confidence < LOW_CONFIDENCE

    def to_dict(self, preview_rows: int = 20) -> dict:
        prev = None
        if self.frame is not None:
            prev = json.loads(self.frame.head(preview_rows).to_json(orient="split", date_format="iso", default_handler=str))
        return {"id": self.id, "title": self.title, "question": self.question, "kind": self.kind, "table": self.table,
                "params": self.params, "status": self.status, "language": self.language, "code": self.code,
                "attempts": self.attempts, "total_rows": self.total_rows, "truncated": self.truncated,
                "chart_path": self.chart_path, "chart_spec": self.chart_spec, "explanation": self.explanation,
                "confidence": round(self.confidence, 2), "flags": self.flags, "notes": self.notes, "preview": prev}


@dataclass
class AnalysisResult:
    source: str
    goal: str | None
    out_dir: str
    report_path: str = ""
    html_path: str = ""
    json_path: str = ""
    chart_paths: list[str] = field(default_factory=list)
    steps: list[StepResult] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    clarifications: list[dict] = field(default_factory=list)
    dictionary: DataDictionary | None = None
    profile: Profile | None = None
    warnings: list[str] = field(default_factory=list)
    llm_name: str = ""
    elapsed: float = 0.0

    @property
    def confidence(self) -> float:
        ok = [s.confidence for s in self.steps if s.status == "ok"]
        return round(sum(ok) / len(ok), 2) if ok else 0.0

    @property
    def low_confidence_steps(self) -> list[StepResult]:
        return [s for s in self.steps if s.status != "ok" or s.low_confidence]

    def to_dict(self) -> dict:
        return {"source": self.source, "goal": self.goal, "llm": self.llm_name, "elapsed_s": round(self.elapsed, 2),
                "confidence": self.confidence, "report_path": self.report_path, "html_path": self.html_path,
                "chart_paths": self.chart_paths, "assumptions": self.assumptions,
                "clarifications": self.clarifications, "warnings": self.warnings,
                "dictionary": self.dictionary.to_dict() if self.dictionary else None,
                "profile": self.profile.to_dict() if self.profile else None,
                "steps": [s.to_dict() for s in self.steps]}


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_") or "analysis"


class Agent:
    """Orchestrates one analysis run.

    llm        LLM instance, provider name, or None (auto: API keys in env, else offline mock)
    clarify    callback ``(question, options, default) -> answer | None``; None answers use the default
    max_steps  analyses per run;  max_retries  fix-and-retry attempts per step (so up to 1 + 4 tries)
    """

    def __init__(self, llm: LLM | str | None = None, clarify: ClarifyFn | None = None, max_steps: int = 6,
                 max_retries: int = 4, timeout: float = 30.0, progress: ProgressFn | None = None):
        self.llm = llm if isinstance(llm, LLM) else get_llm(llm)
        self.clarify, self.max_steps, self.max_retries = clarify, max(1, max_steps), max(0, max_retries)
        self.timeout, self._progress = timeout, progress
        self._fallback = MockLLM()

    def _say(self, stage: str, msg: str) -> None:
        if self._progress:
            try:
                self._progress(stage, msg)
            except Exception:  # noqa: BLE001 - progress UI must never break a run
                pass

    # ---------------------------------------------------------------- public
    def analyze(self, path: str | Path, goal: str | None = None, out_dir: str | Path | None = None) -> AnalysisResult:
        t0 = time.time()
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"no such file: {path}")
        goal = (goal or "").strip() or None
        out = Path(out_dir) if out_dir else Path("analyst_output") / _slug(path.stem)
        (out / "charts").mkdir(parents=True, exist_ok=True)
        res = AnalysisResult(source=str(path), goal=goal, out_dir=str(out), llm_name=self.llm.name)

        self._say("load", f"Loading {path.name}")
        dataset = load(path)
        self._say("profile", "Profiling data (no LLM)")
        prof = make_profile(dataset)
        res.profile, res.warnings = prof, list(prof.warnings)
        compact = compact_profile(prof.to_dict())
        self._say("dictionary", "Building data dictionary")
        dd = build_dictionary(prof.to_dict(), self.llm, dataset.name)
        res.dictionary = dd
        res.warnings += dd.warnings
        self._note_dataset(dataset, res)

        overview = charts.overview_chart({t: dataset.row_counts.get(t, len(df)) for t, df in dataset.tables.items()},
                                         out / "charts" / "overview.png")
        res.chart_paths.append(str(overview))

        self._say("plan", "Planning analyses" + (f" for goal: {goal}" if goal else ""))
        analyses, assumptions, answers = self._plan(goal, dd, compact, res)
        res.assumptions += assumptions

        with Sandbox(dataset, timeout=self.timeout) as sb:
            if sb.skipped:
                res.warnings.append(f"tables not available to analysis code: {sb.skipped}")
            for i, a in enumerate(analyses, 1):
                self._say("step", f"[{i}/{len(analyses)}] {a['title']}")
                step = self._run_step(a, sb, dd, compact, dataset, answers, out / "charts")
                res.steps.append(step)
                if step.chart_path:
                    res.chart_paths.append(step.chart_path)
        if not analyses:
            res.warnings.append("no analyses could be planned for this dataset")

        res.elapsed = time.time() - t0
        self._say("report", "Writing report")
        paths = report.write_report(res, out)
        res.report_path, res.html_path, res.json_path = paths["md"], paths["html"], paths["json"]
        return res

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _note_dataset(dataset: Dataset, res: AnalysisResult) -> None:
        for t, df in dataset.tables.items():
            total = dataset.row_counts.get(t, len(df))
            if total > len(df):
                res.assumptions.append(f"Table '{t}' is large ({total:,} rows); analysis ran on a random sample of "
                                       f"{len(df):,} rows, so totals are not full-file totals.")

    def _plan(self, goal, dd: DataDictionary, compact: dict, res: AnalysisResult):
        answers: dict = {}
        plan = self._call_json("plan", plan_messages(goal, dd.to_dict(), compact, answers, self.max_steps), _valid_plan)
        if plan is None:
            res.warnings.append("LLM plan unusable; used the built-in offline planner")
            plan = self._fallback_json("plan", plan_messages(goal, dd.to_dict(), compact, answers, self.max_steps))
        assumptions = [str(x) for x in plan.get("assumptions", []) if isinstance(x, str)]
        asked = []
        for c in plan.get("clarifications", []) or []:
            if not isinstance(c, dict) or not c.get("key") or not c.get("question"):
                continue
            default = str(c.get("default") or (c.get("options") or [""])[0])
            options = [str(o) for o in c.get("options") or []]
            ans = None
            if self.clarify:
                try:
                    ans = self.clarify(str(c["question"]), options, default)
                except Exception:  # noqa: BLE001 - a broken UI callback means "use the default"
                    ans = None
            if ans:
                answers[c["key"]] = str(ans)
                assumptions.append(f"You answered '{ans}' to: {c['question']}")
            else:
                answers[c["key"]] = default
                assumptions.append(f"Assumed '{default}' (not asked, non-interactive) for: {c['question']}")
            asked.append({"key": c["key"], "question": c["question"], "answer": answers[c["key"]],
                          "interactive": bool(ans)})
        res.clarifications = asked
        if answers:  # re-plan with the answers applied
            plan2 = self._call_json("plan", plan_messages(goal, dd.to_dict(), compact, answers, self.max_steps), _valid_plan)
            if plan2 is None:
                plan2 = self._fallback_json("plan", plan_messages(goal, dd.to_dict(), compact, answers, self.max_steps))
            plan = {**plan2, "assumptions": plan2.get("assumptions", [])}
            assumptions += [a for a in plan["assumptions"] if isinstance(a, str) and a not in assumptions]
        tables = set(dd.tables)
        analyses = []
        for i, a in enumerate(plan["analyses"], 1):
            if not isinstance(a, dict):
                continue
            kind = a.get("kind") if a.get("kind") in KINDS else "custom"
            table = a.get("table") if a.get("table") in tables or a.get("table") == "*" else (next(iter(tables), "*"))
            analyses.append({"id": str(a.get("id") or f"A{i}"), "title": str(a.get("title") or kind),
                             "question": str(a.get("question") or a.get("title") or kind), "kind": kind,
                             "table": table, "params": a.get("params") if isinstance(a.get("params"), dict) else {}})
        return analyses[: self.max_steps], assumptions, answers

    def _call_json(self, task: str, messages: list[dict], validator):
        for _ in range(2):
            try:
                resp = self.llm.chat(messages, json_mode=True)
                data = extract_json(resp.text)
                if validator(data):
                    return data
            except (ValueError, LLMError):
                continue
        return None

    def _fallback_json(self, task: str, messages: list[dict]) -> dict:
        return extract_json(self._fallback.chat(messages).text)

    # ------------------------------------------------------------------ step
    def _run_step(self, a: dict, sb: Sandbox, dd: DataDictionary, compact: dict, dataset: Dataset,
                  answers: dict, chart_dir: Path) -> StepResult:
        step = StepResult(a["id"], a["title"], a["question"], a["kind"], a["table"], a["params"])
        history: list[dict] = []
        final = None
        for n in range(self.max_retries + 1):
            last_try = n == self.max_retries
            use_fallback = last_try and self.max_retries > 0 and self.llm.name != "mock" and history
            llm = self._fallback if use_fallback else self.llm
            msgs = code_messages(a, dd.to_dict(), compact, history, answers)
            entry = {"n": n + 1, "ok": False, "language": None, "error": None, "llm": llm.name}
            try:
                data = extract_json(llm.chat(msgs, json_mode=True).text)
                lang = str(data.get("language", "python")).lower()
                code = data.get("code")
                if lang not in ("python", "sql") or not isinstance(code, str) or not code.strip():
                    raise ValueError("response needs a 'language' of python or sql and a non-empty 'code' string")
            except (ValueError, LLMError, AttributeError) as e:
                entry["error"] = f"bad model response: {e}"
                step.attempts.append(entry)
                history.append({"attempt": n + 1, "error": entry["error"]})
                continue
            entry["language"], step.language, step.code = lang, lang, code
            res = sb.run(code, lang)
            if res.ok:
                entry["ok"] = True
                step.attempts.append(entry)
                final = (res, data)
                break
            entry["error"] = res.error_text()
            step.attempts.append(entry)
            history.append({"attempt": n + 1, "language": lang, "code": code, "error": entry["error"],
                            "stdout": res.stdout[:500]})
        if final is None:
            step.status = "failed"
            step.flags.append("step failed after all retries")
            step.notes = step.attempts[-1]["error"] if step.attempts else "no attempts"
            return step
        res, data = final
        step.status, step.frame = "ok", res.frame
        step.total_rows, step.truncated = res.total_rows, res.truncated
        if step.attempts[-1].get("llm") == "mock" and self.llm.name != "mock":
            step.flags.append("used the built-in template code after the model's attempts failed")
        step.notes = str(data.get("notes") or "")
        spec = data.get("chart") if isinstance(data.get("chart"), dict) else None
        try:
            norm = charts.normalize_spec(step.frame, spec)
            p = charts.render_chart(step.frame, spec, chart_dir / f"{_slug(step.id)}.png", step.title)
            if p:
                step.chart_path, step.chart_spec = str(p), norm
            else:
                step.flags.append("no chart: result had nothing to plot")
        except Exception as e:  # noqa: BLE001 - chart failure must not lose the analysis
            step.flags.append(f"chart failed: {type(e).__name__}: {e}")
        self._explain(step, dataset)
        return step

    def _explain(self, step: StepResult, dataset: Dataset) -> None:
        notes, penalties = self._data_notes(step, dataset)
        frame = step.frame
        preview = {"columns": [str(c) for c in frame.columns], "total_rows": step.total_rows,
                   "truncated": step.truncated,
                   "rows": json.loads(frame.head(20).to_json(orient="values", date_format="iso", default_handler=str))}
        msgs = explain_messages({"id": step.id, "title": step.title, "question": step.question, "kind": step.kind,
                                 "table": step.table, "params": step.params}, step.code, preview, step.chart_spec, notes)
        exp = self._call_json("explain", msgs, lambda d: isinstance(d, dict) and isinstance(d.get("summary"), str))
        if exp is None:
            step.flags.append("explanation from the model was unusable; used the built-in explainer")
            exp = self._fallback_json("explain", msgs)
        exp["insights"] = [str(x) for x in exp.get("insights", []) if isinstance(x, (str, int, float))]
        exp["caveats"] = [str(x) for x in exp.get("caveats", []) if isinstance(x, (str, int, float))]
        step.explanation = exp
        try:
            conf = float(exp.get("confidence", 0.7))
        except (TypeError, ValueError):
            conf = 0.7
        conf = min(max(conf, 0.0), 1.0)
        conf -= 0.1 * step.retries
        if step.total_rows == 0:
            conf = min(conf, 0.3)
            step.flags.append("empty result")
        conf -= 0.1 * penalties
        step.confidence = max(0.05, round(conf, 2))
        if step.low_confidence:
            step.flags.append("LOW CONFIDENCE")

    @staticmethod
    def _data_notes(step: StepResult, dataset: Dataset) -> tuple[list[str], int]:
        """Caveats about the data behind a step, plus the number of confidence penalties."""
        notes: list[str] = []
        penalties = 0
        df = dataset.tables.get(step.table)
        if df is not None:
            total = dataset.row_counts.get(step.table, len(df))
            if total > len(df):
                penalties += 1
                notes.append(f"Computed on a {len(df):,}-row sample of {total:,} rows.")
            used = {v for v in step.params.values() if isinstance(v, str)}
            for v in step.params.values():
                if isinstance(v, list):
                    used |= {x for x in v if isinstance(x, str)}
            for c in used & set(map(str, df.columns)):
                nr = float(df[c].isna().mean()) if len(df) else 0.0
                if nr >= 0.3:
                    penalties += 1
                    notes.append(f"Column '{c}' is {nr * 100:.0f}% null.")
            if "dayfirst" in step.params:
                notes.append(f"Date order was set to {'day-first' if step.params['dayfirst'] else 'month-first'}.")
        return notes, penalties


def _valid_plan(d) -> bool:
    return isinstance(d, dict) and isinstance(d.get("analyses"), list)
