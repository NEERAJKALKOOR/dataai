"""Markdown, HTML and JSON reports from an AnalysisResult."""
from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:  # avoid a circular import; only attribute access is used
    from .agent import AnalysisResult, StepResult

PREVIEW_ROWS = 10


def _cell(v) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return ""
    if isinstance(v, float):
        return f"{v:,.4g}" if abs(v) < 1e15 else str(v)
    return str(v)


def _md_cell(v) -> str:
    return _cell(v).replace("|", "\\|").replace("\n", " ")[:60]


def _md_table(df: pd.DataFrame, rows: int = PREVIEW_ROWS) -> str:
    if df is None or df.shape[1] == 0:
        return "_no data_"
    head = df.head(rows)
    cols = [str(c) for c in head.columns]
    lines = ["| " + " | ".join(c.replace("|", "\\|") for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in head.itertuples(index=False):
        lines.append("| " + " | ".join(_md_cell(v) for v in r) + " |")
    if len(df) > rows:
        lines.append(f"\n_showing {rows} of {len(df)} rows_")
    return "\n".join(lines)


def _rel(path: str, base: Path) -> str:
    try:
        return os.path.relpath(path, base).replace(os.sep, "/")
    except ValueError:
        return path


def _badge(step: "StepResult") -> str:
    if step.status != "ok":
        return "FAILED"
    return f"{step.confidence:.2f}" + (" LOW CONFIDENCE" if step.low_confidence else "")


def _dict_rows(res: "AnalysisResult"):
    for t in res.dictionary.tables.values():
        for c in t.columns.values():
            yield t.name, c


def to_markdown(res: "AnalysisResult", base: Path) -> str:
    L: list[str] = []
    name = Path(res.source).name
    L += [f"# Data analysis report: {name}", ""]
    if res.goal:
        L += [f"**Goal:** {res.goal}", ""]
    L += [f"**Topic (inferred):** {res.dictionary.topic}  ", f"**Overall confidence:** {res.confidence:.2f}  ",
          f"**Model:** {res.llm_name}  ", f"**Run time:** {res.elapsed:.1f}s", ""]

    ok = [s for s in res.steps if s.status == "ok"]
    L += ["## Summary", ""]
    if ok:
        for s in ok:
            first = s.explanation.get("summary", "")
            L.append(f"- **{s.title}**: {first}" + (" (low confidence)" if s.low_confidence else ""))
    else:
        L.append("No analysis completed successfully. See the data overview and warnings below.")
    L.append("")

    L += ["## Dataset overview", ""]
    if res.chart_paths:
        L += [f"![Rows per table]({_rel(res.chart_paths[0], base)})", ""]
    for t in res.profile.tables:
        samp = f" (profiled {t['profiled_rows']:,} sampled rows)" if t["sampled"] else ""
        L.append(f"- **{t['name']}**: {t['rows']:,} rows, {t['n_columns']} columns{samp}")
    L.append("")

    if res.assumptions or res.clarifications:
        L += ["## Assumptions", ""]
        L += [f"- {a}" for a in res.assumptions] or ["- none"]
        L.append("")

    L += ["## Data quality and warnings", ""]
    items = list(dict.fromkeys(res.warnings))
    for t in res.profile.tables:
        items += [f"{t['name']}: {w['message']}" for w in t["warnings"]]
    L += [f"- {w}" for w in items] or ["- no issues detected"]
    L.append("")

    L += ["## Data dictionary", "", f"Source: {res.dictionary.source}", ""]
    for t in res.dictionary.tables.values():
        L += [f"### {t.name}", "", t.description, "", "| Column | Role | Type | Meaning | Confidence |", "|---|---|---|---|---|"]
        for c in t.columns.values():
            L.append(f"| {_md_cell(c.name)} | {c.role} | {c.logical_type} | {_md_cell(c.meaning)} | {c.confidence} |")
        L.append("")

    L += ["## Analyses", ""]
    if not res.steps:
        L += ["_No analyses were run._", ""]
    for i, s in enumerate(res.steps, 1):
        L += [f"### {i}. {s.title}", "", f"**Question:** {s.question}  ", f"**Confidence:** {_badge(s)}"
              + (f"  (retries: {s.retries})" if s.retries else ""), ""]
        if s.status != "ok":
            L += [f"This step failed after {len(s.attempts)} attempts. Last error: `{s.notes}`", ""]
            continue
        exp = s.explanation
        L += [exp.get("summary", ""), ""]
        if s.chart_path:
            L += [f"![{s.title}]({_rel(s.chart_path, base)})", ""]
            if exp.get("chart_explanation"):
                L += [f"*Chart:* {exp['chart_explanation']}", ""]
        if exp.get("insights"):
            L += ["**Insights**", ""] + [f"- {x}" for x in exp["insights"]] + [""]
        if exp.get("caveats"):
            L += ["**Caveats**", ""] + [f"- {x}" for x in exp["caveats"]] + [""]
        if s.flags:
            L += [f"**Flags:** {'; '.join(s.flags)}", ""]
        if s.frame is not None:
            L += [_md_table(s.frame), ""]
        L += [f"<details><summary>Code ({s.language})</summary>", "", f"```{'sql' if s.language == 'sql' else 'python'}",
              s.code, "```", "</details>", ""]
    low = res.low_confidence_steps
    if low:
        L += ["## Low confidence items", ""] + [f"- {s.title}: {_badge(s)}" for s in low] + [""]
    return "\n".join(L).rstrip() + "\n"


_CSS = """body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#222;line-height:1.5}
table{border-collapse:collapse;margin:.5rem 0;font-size:.9rem}th,td{border:1px solid #ccc;padding:.25rem .5rem;text-align:left}
th{background:#f3f3f3}img{max-width:100%}pre{background:#f6f8fa;padding:.75rem;overflow:auto}
.low{color:#b00020;font-weight:bold}.ok{color:#1b7f3b}.flag{background:#fff3cd;padding:.1rem .4rem;border-radius:3px}"""


def _h(s) -> str:
    return html.escape(str(s))


def _html_table(df: pd.DataFrame, rows: int = PREVIEW_ROWS) -> str:
    if df is None or df.shape[1] == 0:
        return "<p><em>no data</em></p>"
    out = ["<table><tr>" + "".join(f"<th>{_h(c)}</th>" for c in df.columns) + "</tr>"]
    for r in df.head(rows).itertuples(index=False):
        out.append("<tr>" + "".join(f"<td>{_h(_cell(v)[:80])}</td>" for v in r) + "</tr>")
    out.append("</table>")
    if len(df) > rows:
        out.append(f"<p><em>showing {rows} of {len(df)} rows</em></p>")
    return "\n".join(out)


def to_html(res: "AnalysisResult", base: Path) -> str:
    P: list[str] = [f"<!doctype html><html><head><meta charset='utf-8'><title>Report: {_h(Path(res.source).name)}</title>"
                    f"<style>{_CSS}</style></head><body>", f"<h1>Data analysis report: {_h(Path(res.source).name)}</h1>"]
    if res.goal:
        P.append(f"<p><strong>Goal:</strong> {_h(res.goal)}</p>")
    P.append(f"<p><strong>Topic:</strong> {_h(res.dictionary.topic)} | <strong>Overall confidence:</strong> "
             f"{res.confidence:.2f} | <strong>Model:</strong> {_h(res.llm_name)}</p>")
    P.append("<h2>Summary</h2><ul>")
    for s in res.steps:
        if s.status == "ok":
            cls = " <span class='low'>(low confidence)</span>" if s.low_confidence else ""
            P.append(f"<li><strong>{_h(s.title)}</strong>: {_h(s.explanation.get('summary', ''))}{cls}</li>")
    P.append("</ul><h2>Dataset overview</h2>")
    if res.chart_paths:
        P.append(f"<img src='{_h(_rel(res.chart_paths[0], base))}' alt='rows per table'>")
    P.append("<ul>" + "".join(f"<li><strong>{_h(t['name'])}</strong>: {t['rows']:,} rows, {t['n_columns']} columns</li>"
                              for t in res.profile.tables) + "</ul>")
    if res.assumptions:
        P.append("<h2>Assumptions</h2><ul>" + "".join(f"<li>{_h(a)}</li>" for a in res.assumptions) + "</ul>")
    items = list(dict.fromkeys(res.warnings))
    for t in res.profile.tables:
        items += [f"{t['name']}: {w['message']}" for w in t["warnings"]]
    P.append("<h2>Data quality and warnings</h2><ul>" + ("".join(f"<li>{_h(w)}</li>" for w in items)
                                                         or "<li>no issues detected</li>") + "</ul>")
    P.append(f"<h2>Data dictionary</h2><p>Source: {_h(res.dictionary.source)}</p>")
    for t in res.dictionary.tables.values():
        P.append(f"<h3>{_h(t.name)}</h3><p>{_h(t.description)}</p><table><tr><th>Column</th><th>Role</th><th>Type</th>"
                 "<th>Meaning</th><th>Confidence</th></tr>")
        for c in t.columns.values():
            P.append(f"<tr><td>{_h(c.name)}</td><td>{_h(c.role)}</td><td>{_h(c.logical_type)}</td>"
                     f"<td>{_h(c.meaning)}</td><td>{_h(c.confidence)}</td></tr>")
        P.append("</table>")
    P.append("<h2>Analyses</h2>")
    for i, s in enumerate(res.steps, 1):
        cls = "low" if (s.status != "ok" or s.low_confidence) else "ok"
        P.append(f"<h3>{i}. {_h(s.title)}</h3><p><strong>Question:</strong> {_h(s.question)}<br>"
                 f"<strong>Confidence:</strong> <span class='{cls}'>{_h(_badge(s))}</span></p>")
        if s.status != "ok":
            P.append(f"<p>This step failed after {len(s.attempts)} attempts. Last error: <code>{_h(s.notes)}</code></p>")
            continue
        exp = s.explanation
        P.append(f"<p>{_h(exp.get('summary', ''))}</p>")
        if s.chart_path:
            P.append(f"<img src='{_h(_rel(s.chart_path, base))}' alt='{_h(s.title)}'>")
            if exp.get("chart_explanation"):
                P.append(f"<p><em>Chart:</em> {_h(exp['chart_explanation'])}</p>")
        for key, label in (("insights", "Insights"), ("caveats", "Caveats")):
            if exp.get(key):
                P.append(f"<p><strong>{label}</strong></p><ul>" + "".join(f"<li>{_h(x)}</li>" for x in exp[key]) + "</ul>")
        if s.flags:
            P.append("<p>" + " ".join(f"<span class='flag'>{_h(f)}</span>" for f in s.flags) + "</p>")
        if s.frame is not None:
            P.append(_html_table(s.frame))
        P.append(f"<details><summary>Code ({_h(s.language)})</summary><pre>{_h(s.code)}</pre></details>")
    P.append("</body></html>")
    return "\n".join(P)


def write_report(res: "AnalysisResult", out_dir: Path) -> dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md, ht, js = out_dir / "report.md", out_dir / "report.html", out_dir / "analysis.json"
    md.write_text(to_markdown(res, out_dir), encoding="utf-8")
    ht.write_text(to_html(res, out_dir), encoding="utf-8")
    js.write_text(json.dumps(res.to_dict(), indent=2, default=str), encoding="utf-8")
    return {"md": str(md), "html": str(ht), "json": str(js)}
