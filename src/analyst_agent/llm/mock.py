"""Deterministic offline "LLM".

It reads the same ``TASK:`` prompts a real model gets and answers with valid JSON built from
profile heuristics, so the whole agent loop (dictionary, plan, code, retry, explain) can be
exercised without network access or API keys. It is also a usable no-key fallback.
"""
from __future__ import annotations

import json
import re

from ..prompts import parse_task_message
from .base import LLM, LLMResponse

NUMERIC = {"integer", "float", "currency", "numeric_text", "percentage"}
NATIVE_NUM = {"integer", "float"}
MEAN_RE = re.compile(r"price|rate|avg|average|temp|score|age|pct|percent|ratio|level|humidity|bmi|pressure|"
                     r"bp$|_bp|satisfaction|battery|salary|discount|fee|cost|rating|duration|ms$", re.I)
MONEY_RE = re.compile(r"revenue|amount|sales|total|price|salary|value|cost|income|profit|spend|balance", re.I)


def _q(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _agg_for(name: str) -> str:
    return "mean" if MEAN_RE.search(name) else "sum"


def _words(s: str) -> set[str]:
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(s))
    return {w for w in re.split(r"[^a-z0-9]+", s.lower()) if len(w) > 1}


class MockLLM(LLM):
    name = "mock"

    def __init__(self):
        self.calls: list[str] = []

    def chat(self, messages, tools=None, temperature=0.0, json_mode=False) -> LLMResponse:
        task, payload = parse_task_message(messages)
        self.calls.append(task)
        handler = {"dictionary": self._dictionary, "plan": self._plan, "code": self._code,
                   "explain": self._explain}.get(task)
        if handler is None:
            return LLMResponse(text=json.dumps({"error": f"mock LLM does not know task {task!r}"}))
        return LLMResponse(text=json.dumps(handler(payload), default=str))

    # ------------------------------------------------------------- dictionary
    def _dictionary(self, p: dict) -> dict:
        from ..dictionary import heuristic_dictionary
        d = heuristic_dictionary(p["profile"]).to_dict()
        return {"topic": d["topic"], "tables": {
            t: {"description": ti["description"], "columns": {
                c: {"meaning": ci["meaning"], "role": ci["role"], "confidence": ci["confidence"]}
                for c, ci in ti["columns"].items()}} for t, ti in d["tables"].items()}}

    # ------------------------------------------------------------------ plan
    @staticmethod
    def _index(p: dict):
        prof = {t["name"]: {c["name"]: c for c in t["columns"]} for t in p["profile"]["tables"]}
        rows = {t["name"]: t["rows"] for t in p["profile"]["tables"]}
        roles = {t: {c: ci["role"] for c, ci in ti["columns"].items()} for t, ti in p["dictionary"]["tables"].items()}
        return prof, rows, roles

    def _plan(self, p: dict) -> dict:
        prof, rows, roles = self._index(p)
        goal = (p.get("goal") or "").strip()
        gl = goal.lower()
        answers = p.get("answers") or {}
        max_steps = int(p.get("max_steps") or 6)
        assumptions: list[str] = []
        clar: list[dict] = []

        usable = [t for t in prof if rows.get(t, 0) > 0 and prof[t]]
        usable.sort(key=lambda t: -rows[t])
        usable = usable[:4]

        # goal keyword and column matching
        gwords = _words(goal)
        matched: dict[str, set[str]] = {}
        for t in usable:
            for c in prof[t]:
                cw = _words(c)
                if cw and (cw <= gwords or (c.lower() in gl and len(c) > 2)):
                    matched.setdefault(t, set()).add(c)
        kinds_wanted = []
        for kind, rx in (("trend", r"trend|over time|monthly|weekly|daily|yearly|growth|time series|seasonal"),
                         ("correlation", r"correlat|relationship|related|associat"),
                         ("outliers", r"outlier|anomal|unusual|extreme"),
                         ("quality", r"quality|missing|clean|null|duplicate|issue"),
                         ("distribution", r"distribut|spread|histogram"),
                         ("top_categories", r"top|best|highest|worst|lowest|rank|by |per |breakdown|compare")):
            if re.search(rx, gl):
                kinds_wanted.append(kind)

        cands: list[dict] = []
        measure_pref = answers.get("primary_measure")
        by_kind: dict[str, list[dict]] = {k: [] for k in
                                          ("trend", "top_categories", "join_breakdown", "correlation",
                                           "distribution", "outliers")}
        for t in usable:
            cols = prof[t]
            r = roles.get(t, {})
            measures = [c for c, x in cols.items() if r.get(c) == "measure" and x["logical_type"] in NUMERIC | {"mixed"}
                        and x["logical_type"] != "mixed" and x["unique"] > 0]
            if measure_pref and measure_pref in measures:
                measures.sort(key=lambda c: c != measure_pref)
            else:
                measures.sort(key=lambda c: (c not in matched.get(t, ()), not MONEY_RE.search(c)))
            dims = [c for c, x in cols.items() if r.get(c) == "dimension" and 2 <= x["unique"] <= 30
                    and x["logical_type"] not in ("constant", "empty")]
            dims.sort(key=lambda c: (c not in matched.get(t, ()), cols[c]["null_rate"] > 0.3,
                                     abs(cols[c]["unique"] - 8)))
            times = [c for c, x in cols.items() if r.get(c) == "timestamp"]
            times.sort(key=lambda c: c not in matched.get(t, ()))
            m = measures[0] if measures else None
            extra = {}
            for tc in times:
                dfk = answers.get(f"dayfirst:{t}.{tc}")
                if dfk:
                    extra[tc] = dfk == "day-first"
            if times:
                tc = times[0]
                prm = {"time": tc, "measure": m, "agg": _agg_for(m) if m else "count"}
                if tc in extra:
                    prm["dayfirst"] = extra[tc]
                by_kind["trend"].append(self._a("trend", t, prm, f"How does {m or 'activity'} change over time ({tc})?"))
                x = cols[tc]
                if x.get("ambiguous_dates") and f"dayfirst:{t}.{tc}" not in answers:
                    default = "day-first" if x.get("day_first") else "month-first"
                    clar.append({"key": f"dayfirst:{t}.{tc}", "options": ["day-first", "month-first"],
                                 "default": default,
                                 "question": f"Dates in {t}.{tc} such as {x['samples'][:1]} are ambiguous. "
                                             "Is the day or the month first?"})
            if dims:
                prm = {"dimension": dims[0], "measure": m, "agg": _agg_for(m) if m else "count"}
                by_kind["top_categories"].append(self._a(
                    "top_categories", t, prm, f"Which {dims[0]} values contribute most to {m or 'row count'}?"))
                if len(dims) > 1 and gl:
                    prm2 = {"dimension": dims[1], "measure": m, "agg": _agg_for(m) if m else "count"}
                    by_kind["top_categories"].append(self._a(
                        "top_categories", t, prm2, f"How does {m or 'row count'} differ by {dims[1]}?"))
            if m:
                by_kind["distribution"].append(self._a("distribution", t, {"column": m}, f"How is {m} distributed?"))
            if len(measures) >= 2:
                by_kind["correlation"].append(self._a(
                    "correlation", t, {"columns": measures[:8]}, "Which numeric columns move together?"))
            out_cols = [c for c in measures if cols[c].get("outliers_iqr", 0) > 0][:5]
            if not out_cols and "outliers" in kinds_wanted:
                out_cols = measures[:5]
            if out_cols:
                by_kind["outliers"].append(self._a(
                    "outliers", t, {"columns": out_cols}, "Which numeric columns contain unusual values?"))
        # foreign keys: measure in child by a dimension in parent
        for fk in p["profile"].get("foreign_keys", []):
            ch, pa = fk["table"], fk["ref_table"]
            if ch not in prof or pa not in prof or len(fk["columns"]) != 1 or len(fk["ref_columns"]) != 1:
                continue
            cm = [c for c, x in prof[ch].items() if roles.get(ch, {}).get(c) == "measure" and x["logical_type"] in NATIVE_NUM]
            pd_ = [c for c, x in prof[pa].items() if roles.get(pa, {}).get(c) == "dimension" and 2 <= x["unique"] <= 30
                   and x["logical_type"] not in ("constant", "empty")]
            if cm and pd_ and rows.get(ch, 0) > 0:
                prm = {"child": ch, "parent": pa, "fk": fk["columns"][0], "ref": fk["ref_columns"][0],
                       "dimension": pd_[0], "measure": cm[0], "agg": _agg_for(cm[0])}
                by_kind["join_breakdown"].append(self._a(
                    "join_breakdown", ch, prm, f"How does {cm[0]} in {ch} differ by {pa}.{pd_[0]}?"))
                break

        # ordering
        order = ["trend", "top_categories", "join_breakdown", "correlation", "distribution", "outliers"]
        if kinds_wanted:
            order = [k for k in kinds_wanted if k in by_kind] + [k for k in order if k not in kinds_wanted]
        pools = [list(by_kind[k]) for k in order]
        if matched:
            allm = set().union(*matched.values())

            def hits(a: dict) -> bool:
                vals = []
                for v in a["params"].values():
                    vals += v if isinstance(v, list) else [v]
                return any(isinstance(v, str) and v in allm for v in vals)
            for pool in pools:
                pool.sort(key=lambda a: not hits(a))
        while len(cands) < max_steps - 1 and any(pools):
            for pool in pools:
                if pool and len(cands) < max_steps - 1:
                    cands.append(pool.pop(0))
        cands.append(self._a("quality", "*", {}, "How complete and consistent is the data?"))
        if "quality" in kinds_wanted:
            cands.insert(0, cands.pop())
        for i, a in enumerate(cands, 1):
            a["id"] = f"A{i}"

        if goal:
            if not matched and not kinds_wanted:
                assumptions.append(f"Could not map the goal ({goal!r}) to specific columns; running general analyses.")
                allm = [c for t in usable for c, x in prof[t].items() if roles.get(t, {}).get(c) == "measure"
                        and x["logical_type"] in NUMERIC]
                if len(set(allm)) > 1 and "primary_measure" not in answers:
                    clar.append({"key": "primary_measure", "question": "Which measure is the main one for your goal?",
                                 "options": list(dict.fromkeys(allm))[:6], "default": allm[0]})
            else:
                names = sorted({c for s in matched.values() for c in s})
                if names:
                    assumptions.append(f"Matched the goal to columns: {', '.join(names)}.")
                if kinds_wanted:
                    assumptions.append(f"Goal keywords selected analysis types: {', '.join(kinds_wanted)}.")
        else:
            assumptions.append("No goal given; suggested a general overview (trends, top categories, "
                               "correlations, outliers, data quality).")
        if answers.get("primary_measure"):
            assumptions.append(f"Primary measure set to {answers['primary_measure']}.")
        if not cands or (len(cands) == 1 and cands[0]["kind"] == "quality" and not usable):
            assumptions.append("No analysable columns found; only a data quality overview is possible.")
        return {"analyses": cands, "clarifications": clar,
                "assumptions": assumptions}

    @staticmethod
    def _a(kind: str, table: str, params: dict, question: str) -> dict:
        title = {"trend": "Trend over time", "top_categories": "Top categories", "distribution": "Distribution",
                 "correlation": "Correlations", "outliers": "Outliers", "quality": "Data quality",
                 "join_breakdown": "Breakdown across tables"}[kind]
        detail = params.get("measure") or params.get("column") or params.get("dimension")
        if kind == "top_categories":
            title += f": {params['dimension']}"
        elif detail and kind in ("trend", "distribution", "join_breakdown"):
            title += f": {detail}"
        return {"id": "", "title": title, "question": question, "kind": kind, "table": table, "params": params}

    # ------------------------------------------------------------------ code
    def _code(self, p: dict) -> dict:
        step = p["step"]
        kind, table, prm = step["kind"], step.get("table"), step.get("params", {})
        prof = {t["name"]: {c["name"]: c for c in t["columns"]} for t in p["profile"]["tables"]}
        safe = bool(p.get("attempts"))  # after a failure avoid SQL and use the plain pandas route

        def num(var: str, t: str, col: str) -> str:
            lt = prof.get(t, {}).get(col, {}).get("logical_type")
            if lt in NATIVE_NUM:
                return f"{var}[{col!r}].astype(float)"
            return f"to_num({var}[{col!r}])"

        def dt(var: str, t: str, col: str) -> str:
            c = prof.get(t, {}).get(col, {})
            fmt = c.get("format")
            dayfirst = prm.get("dayfirst", c.get("day_first")) or False
            return f"to_date({var}[{col!r}], {fmt!r}, {bool(dayfirst)!r})"

        if kind == "trend":
            time, m, agg = prm["time"], prm.get("measure"), prm.get("agg", "sum")
            lines = [f"df = load({table!r})", f"d = {dt('df', table, time)}"]
            if m:
                lines.append(f"v = {num('df', table, m)}")
                label = f"{agg}_{m}"
            else:
                lines.append("v = pd.Series(1.0, index=df.index)")
                label, agg = "rows", "sum"
            lines += [
                "ok = d.notna()",
                "span = (d[ok].max() - d[ok].min()).days if ok.any() else 0",
                'freq = "D" if span <= 120 else "M" if span <= 3650 else "Y"',
                'g = pd.DataFrame({"period": d[ok].dt.to_period(freq).astype(str), "v": v[ok]})',
                f'result = g.groupby("period", sort=True)["v"].agg({agg!r}).reset_index().rename(columns={{"v": {label!r}}})',
            ]
            chart = {"kind": "line", "x": "period", "y": label, "title": f"{label.replace('_', ' ')} over time",
                     "xlabel": f"{time} (period)", "ylabel": label.replace("_", " ")}
            return self._r("python", "\n".join(lines), chart, f"Parsed {time} to dates, grouped by period.")

        if kind == "top_categories":
            dim, m, agg = prm["dimension"], prm.get("measure"), prm.get("agg", "sum")
            c = prof.get(table, {}).get(dim, {})
            native = (not m or prof[table][m]["logical_type"] in NATIVE_NUM) and c.get("logical_type") in (
                "categorical", "string", "boolean")
            label = f"{agg}_{m}" if m else "rows"
            if native and not safe:
                expr = f"{agg.upper()}({_q(m)})" if m else "COUNT(*)"
                if agg == "mean" and m:
                    expr = f"AVG({_q(m)})"
                sql = (f"SELECT {_q(dim)} AS {_q(dim)}, {expr} AS {_q(label)}, COUNT(*) AS \"rows\" FROM {_q(table)} "
                       f"WHERE {_q(dim)} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 10")
                code, lang = sql, "sql"
            else:
                lines = [f"df = load({table!r})", f"key = df[{dim!r}].astype(str).str.strip()"]
                if m:
                    lines += [f"v = {num('df', table, m)}",
                              f'g = pd.DataFrame({{{dim!r}: key, "v": v}}).dropna()',
                              f'result = g.groupby({dim!r})["v"].agg([{agg!r}, "size"]).reset_index()',
                              f'result.columns = [{dim!r}, {label!r}, "rows"]',
                              f"result = result.sort_values({label!r}, ascending=False).head(10)"]
                else:
                    lines += [f'result = key.value_counts().head(10).rename_axis({dim!r}).reset_index(name="rows")']
                code, lang = "\n".join(lines), "python"
            ycol = label if m else "rows"
            chart = {"kind": "barh", "x": dim, "y": ycol, "title": f"{ycol.replace('_', ' ')} by {dim}",
                     "xlabel": ycol.replace("_", " "), "ylabel": dim}
            return self._r(lang, code, chart, f"Grouped by {dim}, top 10.")

        if kind == "join_breakdown":
            ch, pa, fk, ref = prm["child"], prm["parent"], prm["fk"], prm["ref"]
            dim, m, agg = prm["dimension"], prm["measure"], prm.get("agg", "sum")
            label = f"{agg}_{m}"
            fn = "AVG" if agg == "mean" else "SUM"
            if safe:
                code = "\n".join([
                    f"c = load({ch!r})", f"p = load({pa!r})",
                    f"j = c.merge(p[[{ref!r}, {dim!r}]], left_on={fk!r}, right_on={ref!r}, how='inner', suffixes=('', '_p'))",
                    f"dcol = {dim!r} if {dim!r} in j.columns else {dim + '_p'!r}",
                    f"result = j.groupby(dcol)[{m!r}].agg([{agg!r}, 'size']).reset_index()",
                    f"result.columns = [{dim!r}, {label!r}, 'rows']",
                    f"result = result.sort_values({label!r}, ascending=False).head(10)"])
                lang = "python"
            else:
                code = (f"SELECT p.{_q(dim)} AS {_q(dim)}, {fn}(c.{_q(m)}) AS {_q(label)}, COUNT(*) AS \"rows\" "
                        f"FROM {_q(ch)} c JOIN {_q(pa)} p ON c.{_q(fk)} = p.{_q(ref)} "
                        f"WHERE p.{_q(dim)} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 10")
                lang = "sql"
            chart = {"kind": "barh", "x": dim, "y": label, "title": f"{label.replace('_', ' ')} by {pa}.{dim}",
                     "xlabel": label.replace("_", " "), "ylabel": dim}
            return self._r(lang, code, chart, f"Joined {ch} to {pa} on {fk} = {ref}.")

        if kind == "distribution":
            col = prm["column"]
            lines = [f"df = load({table!r})", f"x = {num('df', table, col)}.dropna()",
                     "x = x[np.isfinite(x)]",
                     "if len(x) == 0:",
                     '    result = pd.DataFrame({"range": [], "count": []})',
                     "else:",
                     "    counts, edges = np.histogram(x, bins=int(min(20, max(5, np.sqrt(len(x))))))",
                     '    labels = [f"{a:.3g} to {b:.3g}" for a, b in zip(edges[:-1], edges[1:])]',
                     '    result = pd.DataFrame({"range": labels, "count": counts})']
            chart = {"kind": "bar", "x": "range", "y": "count", "title": f"Distribution of {col}",
                     "xlabel": col, "ylabel": "number of rows"}
            return self._r("python", "\n".join(lines), chart, f"Histogram of {col}.")

        if kind == "correlation":
            cols = prm["columns"]
            body = ", ".join(f"{c!r}: {num('df', table, c)}" for c in cols)
            lines = [f"df = load({table!r})", f"d = pd.DataFrame({{{body}}})",
                     "corr = d.corr(numeric_only=True)", 'corr.index.name = "variable"',
                     "result = corr.round(3).reset_index()"]
            chart = {"kind": "heatmap", "x": "variable", "y": cols, "title": f"Correlation matrix ({table})",
                     "xlabel": "", "ylabel": ""}
            return self._r("python", "\n".join(lines), chart, "Pearson correlation on parsed numeric columns.")

        if kind == "outliers":
            cols = prm["columns"]
            lines = [f"df = load({table!r})", "rows = []"]
            for c in cols:
                lines += [f"x = {num('df', table, c)}.dropna()",
                          "if len(x):",
                          "    q1, q3 = x.quantile(0.25), x.quantile(0.75)",
                          "    iqr = q3 - q1",
                          "    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr",
                          "    n = int(((x < lo) | (x > hi)).sum()) if iqr > 0 else 0",
                          f"    rows.append({{'column': {c!r}, 'n_outliers': n, 'pct_outliers': round(100 * n / len(x), 2), "
                          "'lower_fence': float(lo), 'upper_fence': float(hi), 'min': float(x.min()), 'max': float(x.max())})"]
            lines.append("result = pd.DataFrame(rows, columns=['column', 'n_outliers', 'pct_outliers', "
                         "'lower_fence', 'upper_fence', 'min', 'max'])")
            chart = {"kind": "bar", "x": "column", "y": "n_outliers", "title": "Outliers per column (1.5 x IQR rule)",
                     "xlabel": "column", "ylabel": "number of outliers"}
            return self._r("python", "\n".join(lines), chart, "IQR fences (Tukey).")

        # quality (also the fallback for unknown kinds)
        lines = ["rows = []", "for t in tables:", "    df = load(t)",
                 "    for c in df.columns:",
                 "        try:",
                 "            u = int(df[c].nunique())",
                 "        except TypeError:",
                 "            u = int(df[c].astype(str).nunique())",
                 "        label = c if len(tables) == 1 else f'{t}.{c}'",
                 "        rows.append({'column': label, 'null_pct': round(float(df[c].isna().mean() * 100), 1) if len(df) else 0.0,"
                 " 'unique': u, 'dtype': str(df[c].dtype)})",
                 "result = pd.DataFrame(rows, columns=['column', 'null_pct', 'unique', 'dtype'])",
                 "result = result.sort_values('null_pct', ascending=False, kind='stable').head(60)"]
        chart = {"kind": "barh", "x": "column", "y": "null_pct", "title": "Missing values by column",
                 "xlabel": "% missing", "ylabel": "column"}
        return self._r("python", "\n".join(lines), chart, "Null share and distinct counts per column.")

    @staticmethod
    def _r(lang: str, code: str, chart: dict, notes: str) -> dict:
        return {"language": lang, "code": code, "chart": chart, "notes": notes}

    # --------------------------------------------------------------- explain
    def _explain(self, p: dict) -> dict:
        step, prev = p["step"], p["result_preview"]
        cols, rows, total = prev.get("columns", []), prev.get("rows", []), prev.get("total_rows", 0)
        kind = step.get("kind")
        caveats = list(p.get("data_notes") or [])
        conf = 0.9
        insights: list[str] = []
        if not rows:
            return {"summary": "The analysis returned no rows, so there is nothing to interpret.", "insights": [],
                    "chart_explanation": "No chart could be drawn from an empty result.",
                    "caveats": caveats + ["Empty result: the data may lack usable values for this question."],
                    "confidence": 0.3}

        def f(v):
            return f"{v:,.4g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)

        try:
            if kind == "trend":
                vals = [r[1] for r in rows if isinstance(r[1], (int, float))]
                per = [r[0] for r in rows]
                hi = max(range(len(vals)), key=vals.__getitem__)
                lo = min(range(len(vals)), key=vals.__getitem__)
                insights.append(f"Peak {cols[1]} is {f(vals[hi])} in {per[hi]}; lowest is {f(vals[lo])} in {per[lo]}.")
                if len(vals) > 1 and vals[0]:
                    ch = (vals[-1] - vals[0]) / abs(vals[0]) * 100
                    insights.append(f"From {per[0]} to {per[-1]} the value moved {ch:+.1f}%.")
                if len(vals) < 4:
                    conf = 0.6
                    caveats.append("Only a few periods are available, so the trend is weak evidence.")
                summary = f"{cols[1]} across {len(vals)} periods from {per[0]} to {per[-1]}."
                chart_exp = f"Line chart of {cols[1]} per period; the x axis is time and the y axis is the aggregated value."
            elif kind in ("top_categories", "join_breakdown"):
                vals = [r[1] for r in rows if isinstance(r[1], (int, float))]
                tot = sum(vals) or 0
                insights.append(f"'{rows[0][0]}' leads with {f(rows[0][1])}.")
                if tot and cols[1].startswith("sum_") and len(vals) > 1:
                    insights.append(f"The top category holds {vals[0] / tot * 100:.1f}% of the shown total.")
                if len(rows) > 1:
                    insights.append(f"'{rows[-1][0]}' is lowest of the shown values at {f(rows[-1][1])}.")
                summary = f"Ranking of {cols[0]} by {cols[1]} ({len(rows)} groups shown)."
                chart_exp = f"Horizontal bars rank {cols[0]} by {cols[1]}; longer bars mean larger values."
            elif kind == "distribution":
                best = max(rows, key=lambda r: r[1])
                insights.append(f"Most rows fall in the range {best[0]} ({best[1]} rows).")
                summary = f"Histogram of values in {len(rows)} bins."
                chart_exp = "Each bar counts rows whose value falls in the bin; tall bars show where values concentrate."
            elif kind == "correlation":
                pairs = []
                for i, r in enumerate(rows):
                    for j in range(i + 1, len(rows)):
                        v = r[j + 1]
                        if isinstance(v, (int, float)):
                            pairs.append((abs(v), v, r[0], cols[j + 1]))
                pairs.sort(reverse=True)
                for _, v, a, b in pairs[:3]:
                    insights.append(f"{a} and {b} have correlation {v:+.2f}.")
                caveats.append("Correlation does not show causation.")
                summary = f"Correlation matrix of {len(rows)} numeric columns."
                chart_exp = "Heatmap cells show Pearson correlation; red is positive, blue is negative, white is near zero."
            elif kind == "outliers":
                worst = max(rows, key=lambda r: r[1])
                insights.append(f"'{worst[0]}' has the most outliers: {worst[1]} rows ({worst[2]}%).")
                summary = "Outlier counts per numeric column using the 1.5 x IQR rule."
                chart_exp = "Bars show how many values fall outside the IQR fences for each column."
                caveats.append("Outliers are flagged statistically; they may be valid extreme values.")
            else:
                worst = max(rows, key=lambda r: r[1])
                nz = [r for r in rows if r[1] > 0]
                insights.append(f"{len(nz)} of {total} columns have missing values; worst is '{worst[0]}' at {worst[1]}%."
                                if nz else "No missing values were found.")
                summary = "Missing value share per column."
                chart_exp = "Bars show the percentage of missing values per column; a longer bar means less complete data."
        except Exception as e:  # noqa: BLE001 - explanation must never crash the run
            summary, chart_exp = f"Result has {total} rows and columns {cols}.", "Chart of the result columns."
            conf = 0.5
            caveats.append(f"Automatic interpretation was limited ({type(e).__name__}).")
        if prev.get("truncated"):
            caveats.append("Result was truncated to the row limit.")
            conf = min(conf, 0.7)
        return {"summary": summary, "insights": insights, "chart_explanation": chart_exp,
                "caveats": caveats, "confidence": conf}
