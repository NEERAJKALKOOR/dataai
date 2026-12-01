"""Code-only dataset profiler. ``profile(dataset) -> Profile``."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import patterns
from .loaders import Dataset

PATTERN_SAMPLE = 3000


def _py(v: Any) -> Any:
    """Convert numpy / pandas scalars to JSON-safe Python values."""
    if v is None or v is pd.NaT:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if math.isnan(f) else (f if math.isfinite(f) else str(f))
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat()
    if isinstance(v, (pd.Timedelta,)):
        return str(v)
    if isinstance(v, (str, int)):
        return v
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return str(v)


_CRYPTIC_TOKENS = re.compile(r"[A-Za-z]{1,4}[_ ]?\d+")


def is_cryptic_name(name: str) -> bool:
    n = str(name).strip()
    if not n or n.lower().startswith("unnamed"):
        return True
    if re.fullmatch(r"\w+\.\d+", n):  # pandas-mangled duplicate such as "name.1"
        return False
    if len(n) == 1 or _CRYPTIC_TOKENS.fullmatch(n):
        return True
    toks = [t for t in re.split(r"[_\s\-.]+", n) if t]
    return len(toks) >= 2 and all(len(t) <= 4 for t in toks) and any(any(ch.isdigit() for ch in t) for t in toks)


def _top_values(nn: pd.Series, k: int = 5) -> list[dict]:
    vc = nn.value_counts().head(k)
    total = len(nn)
    return [{"value": _py(i), "count": int(c), "pct": round(c / total * 100, 2)} for i, c in vc.items()]


def _samples(nn: pd.Series, k: int = 5) -> list:
    head = nn.head(2000).drop_duplicates()
    if len(head) > k:
        idx = np.linspace(0, len(head) - 1, k).astype(int)
        head = head.iloc[idx]
    return [_py(x) for x in head]


def _numeric_stats(nn: pd.Series) -> dict:
    x = nn.astype(float)
    q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    out = {
        "min": _py(x.min()), "max": _py(x.max()), "mean": _py(x.mean()),
        "std": _py(x.std()) if len(x) > 1 else None, "median": _py(med),
        "p25": _py(q1), "p75": _py(q3),
        "zeros": int((x == 0).sum()), "negatives": int((x < 0).sum()),
        "outliers_iqr": int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0,
    }
    return out


def _yyyymmdd_rate(nn: pd.Series) -> float:
    p = pd.to_datetime(nn.astype("int64").astype(str), format="%Y%m%d", errors="coerce")
    return float(p.notna().mean())


def profile_column(s: pd.Series, n_rows: int, name: str | None = None) -> dict:
    name = str(s.name if name is None else name)
    n_null = int(s.isna().sum())
    nn = s.dropna()
    try:
        n_unique = int(nn.nunique())
    except TypeError:
        nn = nn.astype(str)
        n_unique = int(nn.nunique())
    prof: dict[str, Any] = {
        "name": name, "dtype": str(s.dtype), "null_count": n_null,
        "null_rate": round(n_null / n_rows, 4) if n_rows else 0.0,
        "unique": n_unique,
        "unique_rate": round(n_unique / len(nn), 4) if len(nn) else 0.0,
        "logical_type": "string", "pattern": None, "notes": [],
    }
    notes: list[str] = prof["notes"]
    if is_cryptic_name(name):
        notes.append("cryptic column name; meaning must be inferred from values")
    if len(nn) == 0:
        prof["logical_type"] = "empty"
        notes.append("all values are null")
        return prof
    if n_unique == 1 and n_rows > 1:
        prof["logical_type"] = "constant"
        prof["constant_value"] = _py(nn.iloc[0])
        prof["top_values"] = _top_values(nn, 1)
        notes.append("constant column")
        return prof

    unique_rate = prof["unique_rate"]
    if pd.api.types.is_bool_dtype(s):
        prof["logical_type"] = "boolean"
        prof["top_values"] = _top_values(nn)
    elif pd.api.types.is_numeric_dtype(s):
        is_int = pd.api.types.is_integer_dtype(s) or bool((nn.astype(float) % 1 == 0).all())
        prof.update(_numeric_stats(nn))
        prof["logical_type"] = "integer" if is_int else "float"
        vals = set(nn.unique().tolist())
        if vals <= {0, 1}:
            prof["logical_type"] = "boolean"
            notes.append("0/1 flag")
        elif is_int and patterns.ID_NAME_RE.search(name) and unique_rate >= 0.9:
            prof["logical_type"] = "id"
            prof["pattern"] = {"kind": "id", "style": "numeric_key"}
        elif is_int and prof["min"] >= 19000101 and prof["max"] <= 21001231 and _yyyymmdd_rate(nn) >= 0.95:
            prof["logical_type"] = "date_text"
            prof["pattern"] = {"kind": "date", "primary_format": "%Y%m%d", "formats": {"%Y%m%d": len(nn)},
                               "mixed_formats": False, "day_first": None, "ambiguous_day_month": False,
                               "match_rate": 1.0}
            notes.append("dates stored as YYYYMMDD integers")
            d = pd.to_datetime(nn.astype("int64").astype(str), format="%Y%m%d", errors="coerce").dropna()
            prof.update(min=d.min().isoformat(), max=d.max().isoformat(), mean=None, std=None, median=None,
                        p25=None, p75=None)
        elif is_int and 1900 <= prof["min"] and prof["max"] <= 2100 and "year" in name.lower():
            notes.append("looks like a calendar year")
        elif is_int and n_unique > 1 and prof["min"] >= 946684800 and prof["max"] <= 4102444800:
            prof["epoch_unit"] = "s"
            notes.append("looks like Unix epoch seconds (2000-2100); convert with to_timestamp / pd.to_datetime(unit='s')")
        elif is_int and n_unique > 1 and prof["min"] >= 946684800000 and prof["max"] <= 4102444800000:
            prof["epoch_unit"] = "ms"
            notes.append("looks like Unix epoch milliseconds (2000-2100); convert with pd.to_datetime(unit='ms')")
        if prof["logical_type"] in ("integer", "float") and n_unique <= 12 and is_int and len(nn) >= 5 * n_unique:
            notes.append("low-cardinality integer: possibly a coded category")
        if prof["logical_type"] != "id":
            prof["top_values"] = _top_values(nn) if n_unique <= 1000 else []
    elif pd.api.types.is_datetime64_any_dtype(s):
        prof["logical_type"] = "datetime"
        prof.update(min=_py(nn.min()), max=_py(nn.max()))
        try:
            prof["span_days"] = round((nn.max() - nn.min()).total_seconds() / 86400, 2)
        except Exception:
            pass
    elif pd.api.types.is_timedelta64_dtype(s):
        prof["logical_type"] = "duration"
        prof.update(min=_py(nn.min()), max=_py(nn.max()))
    else:
        _profile_text(prof, nn, name, unique_rate, n_unique)
    prof.setdefault("samples", _samples(nn))
    prof["samples"] = prof.get("samples") or _samples(nn)
    return prof


def _profile_text(prof: dict, nn: pd.Series, name: str, unique_rate: float, n_unique: int) -> None:
    notes = prof["notes"]
    types = nn.head(2000).map(lambda x: type(x).__name__).value_counts()
    if len(types) > 1:
        prof["python_types"] = {k: int(v) for k, v in types.items()}
        notes.append(f"mixed Python types in one column: {dict(types)}")
    sv = nn.astype(str)
    sample = sv if len(sv) <= PATTERN_SAMPLE else sv.sample(PATTERN_SAMPLE, random_state=0)
    lens = sv.head(5000).str.len()
    prof["min_length"], prof["max_length"] = int(lens.min()), int(lens.max())
    pat = patterns.classify_text(sample, name, unique_rate, n_unique)
    prof["top_values"] = _top_values(sv)
    if pat:
        kind = pat["kind"]
        prof["pattern"] = pat
        prof["logical_type"] = {"date": "date_text", "numeric_text": "numeric_text",
                                "boolean_text": "boolean_text"}.get(kind, kind)
        if kind == "date":
            if pat["mixed_formats"]:
                notes.append("dates in mixed formats: " + ", ".join(pat["formats"]))
            if pat["ambiguous_day_month"]:
                notes.append("day/month order ambiguous (all values have both parts <= 12)")
            if pat.get("day_first") is True:
                notes.append("day-first dates (DD/MM/YYYY)")
            elif pat.get("day_first") is False and any("/" in f or "-" in f for f in pat["formats"]
                                                       if f.startswith("%m")):
                notes.append("month-first dates (MM/DD/YYYY)")
            if pat["match_rate"] < 1:
                notes.append(f"{round((1 - pat['match_rate']) * 100, 1)}% of values do not parse as dates")
            prof["min"], prof["max"] = pat.get("min"), pat.get("max")
        elif kind == "numeric_text":
            notes.append(f"numbers stored as text ({pat['style']})")
            if pat["non_numeric_values"]:
                notes.append(f"{pat['non_numeric_values']} non-numeric values in sample")
        elif kind == "currency":
            notes.append(f"currency strings (symbol {pat.get('symbol')}); parse to float before math")
        elif kind == "percentage":
            notes.append("percent strings such as '12%'; divide by 100 after parsing")
        elif kind == "boolean_text":
            notes.append(f"boolean stored as text: {pat['values']}")
        elif kind == "mixed":
            notes.append(f"mixed types: {pat['numeric_share'] * 100:.0f}% numeric, others like {pat['non_numeric_examples']}")
        elif kind == "id" and pat.get("style") == "zero_padded_code":
            notes.append("zero padded code; keep as text")
        return
    mean_len = float(lens.mean())
    words = sv.head(2000).str.count(r"\s+").mean() + 1
    if mean_len > 60 or words >= 6:
        prof["logical_type"] = "free_text"
        prof["mean_length"] = round(mean_len, 1)
        prof["top_values"] = []
        notes.append("free text; needs text analysis, not group-by")
    elif n_unique <= 50 and n_unique <= 0.5 * len(nn):
        prof["logical_type"] = "categorical"
    else:
        prof["logical_type"] = "string"
    ws = sv.head(5000)
    if (ws != ws.str.strip()).any():
        notes.append("leading/trailing whitespace in values")
    if prof["logical_type"] == "categorical":
        low = ws.str.lower().str.strip()
        if low.nunique() < ws.nunique():
            notes.append("categories differ only by case/whitespace")


@dataclass
class Profile:
    source: str
    kind: str
    tables: list[dict] = field(default_factory=list)
    foreign_keys: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"source": self.source, "kind": self.kind, "tables": self.tables,
                "foreign_keys": self.foreign_keys, "warnings": self.warnings, "metadata": self.metadata}

    def table(self, name: str) -> dict:
        return next(t for t in self.tables if t["name"] == name)

    def column(self, table: str, col: str) -> dict:
        return next(c for c in self.table(table)["columns"] if c["name"] == col)

    def to_text(self, max_columns: int = 80) -> str:
        lines = [f"DATASET {self.source} ({self.kind})"]
        for w in self.warnings:
            lines.append(f"! {w}")
        for fk in self.foreign_keys:
            lines.append(f"FK {fk['table']}({','.join(fk['columns'])}) -> {fk['ref_table']}({','.join(fk['ref_columns'])})")
        for t in self.tables:
            samp = f", profiled {t['profiled_rows']} sampled rows" if t["sampled"] else ""
            lines.append(f"TABLE {t['name']}: {t['rows']} rows, {t['n_columns']} cols{samp}")
            for w in t["warnings"]:
                lines.append(f"  ! {w['message']}")
            for c in t["columns"][:max_columns]:
                lines.append("  " + _column_line(c))
            if len(t["columns"]) > max_columns:
                lines.append(f"  ... {len(t['columns']) - max_columns} more columns")
        return "\n".join(lines)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _column_line(c: dict) -> str:
    parts = [f"{c['name']} [{c['logical_type']}]"]
    if c["null_rate"]:
        parts.append(f"null {c['null_rate'] * 100:.1f}%")
    parts.append(f"uniq {c['unique']}")
    if c.get("min") is not None and c.get("max") is not None:
        rng = f"range {_fmt(c['min'])}..{_fmt(c['max'])}"
        if c.get("mean") is not None:
            rng += f" mean {_fmt(c['mean'])}"
        parts.append(rng)
    pat = c.get("pattern")
    if pat and pat.get("kind") == "date":
        parts.append(f"fmt {pat['primary_format']}")
    tv = c.get("top_values")
    if tv and c["logical_type"] in ("categorical", "boolean", "boolean_text", "string", "constant"):
        parts.append("top " + ", ".join(f"{_short(t['value'])}({t['count']})" for t in tv[:4]))
    elif c.get("samples"):
        parts.append("e.g. " + ", ".join(_short(x) for x in c["samples"][:3]))
    if c["notes"]:
        parts.append("; ".join(c["notes"]))
    return " | ".join(parts)


def _short(v: Any, n: int = 24) -> str:
    s = str(v)
    return s if len(s) <= n else s[: n - 1] + "…"


def profile_table(name: str, df: pd.DataFrame, total_rows: int, dup_cols: list[str] | None = None) -> dict:
    n = len(df)
    cols = [profile_column(df.iloc[:, i], n, name=str(df.columns[i])) for i in range(df.shape[1])]
    warnings: list[dict] = []

    def warn(code: str, msg: str, columns: list[str] | None = None, **extra) -> None:
        warnings.append({"code": code, "message": msg, "columns": columns or [], **extra})

    if df.shape[1] == 0:
        warn("no_columns", "table has no columns")
    elif n == 0:
        warn("no_rows", "table has a header but no rows")
    if n == 1:
        warn("single_row", "table has a single row; statistics are not meaningful")
    if n > 1 and df.shape[1]:
        try:
            dups = int(df.duplicated().sum())
        except TypeError:
            dups = int(df.astype(str).duplicated().sum())
        if dups:
            warn("duplicate_rows", f"{dups} duplicate rows ({dups / n * 100:.1f}%)", count=dups)
    empty = [c["name"] for c in cols if c["logical_type"] == "empty"]
    if empty and n:
        warn("empty_columns", f"columns with no values: {empty}", empty)
    if dup_cols:
        warn("duplicate_column_names", f"duplicate column names in header: {dup_cols}", dup_cols)
    names = [c["name"] for c in cols]
    unnamed = [x for x in names if x.lower().startswith("unnamed") or x.strip() == ""]
    if unnamed:
        warn("unnamed_columns", f"unnamed columns: {unnamed}", unnamed)
    mangled = [x for x in names if re.fullmatch(r".+\.\d+", x) and x.rsplit(".", 1)[0] in names]
    if mangled and not dup_cols:
        warn("duplicate_column_names", f"duplicate column names were renamed: {mangled}", mangled)
    cryptic = [c["name"] for c in cols if is_cryptic_name(c["name"]) and c["name"] not in unnamed]
    if cryptic:
        warn("cryptic_names", f"cryptic column names: {cryptic}", cryptic)
    consts = [c["name"] for c in cols if c["logical_type"] == "constant"]
    if consts:
        warn("constant_columns", f"constant columns: {consts}", consts)
    mixed = [c["name"] for c in cols if c["logical_type"] == "mixed" or "python_types" in c]
    if mixed:
        warn("mixed_types", f"columns with mixed types: {mixed}", mixed)
    amb = [c["name"] for c in cols if (c.get("pattern") or {}).get("ambiguous_day_month")]
    if amb:
        warn("ambiguous_dates", f"day/month order ambiguous: {amb}", amb)
    mixd = [c["name"] for c in cols if (c.get("pattern") or {}).get("mixed_formats")]
    if mixd:
        warn("mixed_date_formats", f"several date formats in one column: {mixd}", mixd)
    hi = [c["name"] for c in cols if c["null_rate"] >= 0.5 and c["logical_type"] != "empty"]
    if hi:
        warn("high_null_rate", f"columns with >= 50% nulls: {hi}", hi)
    return {"name": name, "rows": int(total_rows), "profiled_rows": n, "sampled": total_rows > n,
            "n_columns": len(cols), "columns": cols, "warnings": warnings}


def profile(dataset: Dataset) -> Profile:
    prof = Profile(source=dataset.source, kind=dataset.kind, warnings=list(dataset.warnings),
                   foreign_keys=dataset.foreign_keys,
                   metadata={k: v for k, v in dataset.metadata.items() if k != "duckdb_source"})
    dup_cols = dataset.metadata.get("duplicate_columns")
    for name, df in dataset.tables.items():
        prof.tables.append(profile_table(name, df, dataset.row_counts.get(name, len(df)), dup_cols))
    return prof
