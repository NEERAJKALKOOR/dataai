"""Data dictionary: column meanings, roles and dataset topic.

``build_dictionary`` asks the LLM for JSON and validates it. Anything missing or malformed
is filled from ``heuristic_dictionary``, which needs no model at all.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .llm.base import LLM, LLMError, extract_json
from .profiler import is_cryptic_name

ROLES = ("measure", "dimension", "key", "timestamp", "text")
NUMERIC_TYPES = {"integer", "float", "currency", "numeric_text", "percentage"}
TIME_TYPES = {"date_text", "datetime"}
ID_TYPES = {"id"}
TEXT_TYPES = {"free_text", "email", "url", "phone"}

_ABBR = {
    "amt": "amount", "qty": "quantity", "dt": "date", "ts": "timestamp", "flg": "flag", "num": "number",
    "no": "number", "cnt": "count", "pct": "percent", "avg": "average", "id": "ID", "temp": "temperature",
    "bp": "blood pressure", "bmi": "body mass index", "cust": "customer", "emp": "employee", "dept": "department",
    "addr": "address", "desc": "description", "cat": "category", "prod": "product", "sku": "SKU",
    "nom": "name", "ville": "city", "montant": "amount", "datum": "date", "betrag": "amount",
    "kategorie": "category", "c": "",
}
_TOPICS = {
    "sales / orders": {"order", "sales", "product", "customer", "quantity", "price", "revenue", "region", "discount", "sku"},
    "human resources": {"employee", "salary", "department", "hire", "manager", "staff", "payroll"},
    "healthcare": {"patient", "bp", "bmi", "diagnosis", "systolic", "diastolic", "age", "sex", "medical", "dose"},
    "finance / transactions": {"txn", "transaction", "account", "balance", "fee", "rate", "posted", "amount", "payment"},
    "sensor / IoT telemetry": {"sensor", "device", "temperature", "humidity", "battery", "reading", "timestamp"},
    "survey / feedback": {"respondent", "satisfaction", "recommend", "survey", "comment", "rating", "score"},
    "web / event analytics": {"event", "page", "session", "user", "click", "ms", "props"},
    "inventory": {"stock", "warehouse", "inventory", "sku", "reorder"},
}


def humanize(name: str) -> str:
    n = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name))
    toks = [t for t in re.split(r"[_\s\-.]+", n) if t]
    out = []
    for t in toks:
        w = _ABBR.get(t.lower(), t.lower())
        if w:
            out.append(w)
    s = " ".join(out) or str(name)
    return s[0].upper() + s[1:]


@dataclass
class ColumnInfo:
    name: str
    meaning: str
    role: str
    logical_type: str = "string"
    confidence: str = "medium"  # high / medium / low
    source: str = "heuristic"

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class TableInfo:
    name: str
    description: str
    columns: dict[str, ColumnInfo] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"name": self.name, "description": self.description,
                "columns": {k: v.to_dict() for k, v in self.columns.items()}}


@dataclass
class DataDictionary:
    topic: str
    tables: dict[str, TableInfo] = field(default_factory=dict)
    source: str = "heuristic"  # heuristic / llm / llm+heuristic
    warnings: list[str] = field(default_factory=list)

    def columns_by_role(self, table: str, role: str) -> list[str]:
        t = self.tables.get(table)
        return [c.name for c in t.columns.values() if c.role == role] if t else []

    def role(self, table: str, col: str) -> str | None:
        t = self.tables.get(table)
        return t.columns[col].role if t and col in t.columns else None

    def to_dict(self) -> dict:
        return {"topic": self.topic, "source": self.source, "warnings": self.warnings,
                "tables": {k: v.to_dict() for k, v in self.tables.items()}}


def compact_profile(profile: dict, max_columns: int = 60) -> dict:
    """Small, prompt-friendly view of Profile.to_dict()."""
    tables = []
    for t in profile["tables"]:
        cols = []
        for c in t["columns"][:max_columns]:
            pat = c.get("pattern") or {}
            cols.append({
                "name": c["name"], "logical_type": c["logical_type"], "null_rate": c["null_rate"],
                "unique": c["unique"], "unique_rate": c["unique_rate"], "min": c.get("min"), "max": c.get("max"),
                "format": pat.get("primary_format"), "day_first": pat.get("day_first"),
                "ambiguous_dates": bool(pat.get("ambiguous_day_month")),
                "outliers_iqr": c.get("outliers_iqr", 0), "notes": c["notes"],
                "samples": (c.get("samples") or [])[:3],
                "top_values": [v["value"] for v in (c.get("top_values") or [])[:4]],
            })
        tables.append({"name": t["name"], "rows": t["rows"], "columns": cols,
                       "warnings": [w["code"] for w in t["warnings"]]})
    return {"tables": tables, "foreign_keys": profile.get("foreign_keys", [])}


def _role_for(c: dict, n_rows: int) -> tuple[str, str]:
    """(role, confidence) from a column profile."""
    lt, name = c["logical_type"], c["name"]
    ur, uniq = c.get("unique_rate", 0), c.get("unique", 0)
    if lt in ID_TYPES:
        return "key", "high"
    if lt in TIME_TYPES:
        return "timestamp", "high"
    if lt in TEXT_TYPES:
        return "text", "high" if lt != "free_text" else "medium"
    if lt in ("empty", "constant"):
        return "dimension", "low"
    if lt in ("boolean", "boolean_text", "categorical"):
        return "dimension", "high"
    if lt in ("integer", "float") and re.search(r"(^|_)(year|yr|month|day|week)$", name.lower()):
        return "dimension", "medium"
    if lt in NUMERIC_TYPES or lt == "duration":
        if lt == "integer" and uniq <= 12 and n_rows >= 5 * max(uniq, 1):
            return "dimension", "medium"
        if lt == "integer" and ur >= 0.98 and n_rows > 20 and re.search(r"(id|key|code|no|num)$", name.lower()):
            return "key", "medium"
        return "measure", "high" if not is_cryptic_name(name) else "medium"
    if lt == "mixed":
        return "measure", "low"
    # plain strings
    if ur >= 0.9 and n_rows > 20:
        return ("key", "medium") if re.search(r"(id|key|code|ref|sku)$", name.lower()) else ("text", "medium")
    if uniq <= 50:
        return "dimension", "high"
    return "dimension", "medium"


def _meaning_for(c: dict, role: str) -> str:
    base = humanize(c["name"])
    lt = c["logical_type"]
    pat = c.get("pattern") or {}
    desc = {
        "key": "identifier", "timestamp": "date or time", "measure": "numeric quantity",
        "dimension": "category / grouping attribute", "text": "free text or contact detail",
    }[role]
    extra = ""
    if lt == "currency":
        extra = f", money ({pat.get('symbol') or 'currency'})"
    elif lt == "percentage":
        extra = ", percentage"
    elif lt in ("boolean", "boolean_text"):
        extra = ", yes/no flag"
    elif lt == "date_text" and pat.get("primary_format"):
        extra = f", stored as text {pat['primary_format']}"
    if is_cryptic_name(c["name"]):
        s = ", ".join(str(x) for x in (c.get("samples") or [])[:3])
        return f"Unclear name; looks like {desc}{extra} (values such as {s})" if s else f"Unclear name; looks like {desc}{extra}"
    return f"{base}: {desc}{extra}"


def _topic_for(profile: dict, source_name: str) -> str:
    words: set[str] = set()
    for t in profile["tables"]:
        words |= {w for w in re.split(r"[_\s\-.]+", t["name"].lower()) if w}
        for c in t["columns"]:
            words |= {w for w in re.split(r"[_\s\-.]+", re.sub(r"([a-z])([A-Z])", r"\1_\2", c["name"]).lower()) if w}
    best, score = None, 0
    for topic, kws in _TOPICS.items():
        s = len(words & kws)
        if s > score:
            best, score = topic, s
    if best and score >= 2:
        return best
    return f"general tabular data ({source_name})" if source_name else "general tabular data"


def heuristic_dictionary(profile: dict, source_name: str = "") -> DataDictionary:
    """Dictionary built only from profile statistics and column names."""
    d = DataDictionary(topic=_topic_for(profile, source_name), source="heuristic")
    for t in profile["tables"]:
        info = TableInfo(t["name"], f"Table '{t['name']}' with {t['rows']} rows and {len(t['columns'])} columns")
        for c in t["columns"]:
            role, conf = _role_for(c, t["rows"])
            if is_cryptic_name(c["name"]):
                conf = "low"
            info.columns[c["name"]] = ColumnInfo(c["name"], _meaning_for(c, role), role, c["logical_type"], conf)
        d.tables[t["name"]] = info
    return d


def parse_llm_dictionary(raw: Any, profile: dict, fallback: DataDictionary) -> DataDictionary:
    """Merge a parsed LLM answer over the heuristic fallback. Bad entries are ignored."""
    out = DataDictionary(topic=fallback.topic, source="llm")
    if not isinstance(raw, dict):
        raise ValueError("dictionary JSON must be an object")
    topic = raw.get("topic")
    if isinstance(topic, str) and topic.strip():
        out.topic = topic.strip()[:200]
    else:
        out.source = "llm+heuristic"
        out.warnings.append("LLM gave no topic; used heuristic topic")
    raw_tables = raw.get("tables") if isinstance(raw.get("tables"), dict) else {}
    if not raw_tables:
        raise ValueError("dictionary JSON has no 'tables' object")
    filled = 0
    for tname, fb_t in fallback.tables.items():
        rt = raw_tables.get(tname) if isinstance(raw_tables.get(tname), dict) else {}
        desc = rt.get("description") if isinstance(rt.get("description"), str) and rt.get("description").strip() else fb_t.description
        info = TableInfo(tname, desc)
        rcols = rt.get("columns") if isinstance(rt.get("columns"), dict) else {}
        for cname, fb_c in fb_t.columns.items():
            rc = rcols.get(cname)
            if isinstance(rc, str):
                rc = {"meaning": rc}
            if isinstance(rc, dict) and isinstance(rc.get("meaning"), str) and rc["meaning"].strip():
                role = str(rc.get("role", "")).lower().strip()
                conf = str(rc.get("confidence", "medium")).lower()
                if role not in ROLES:
                    role = fb_c.role
                    out.warnings.append(f"{tname}.{cname}: invalid role from LLM, used heuristic '{role}'")
                info.columns[cname] = ColumnInfo(cname, rc["meaning"].strip()[:300], role, fb_c.logical_type,
                                                 conf if conf in ("high", "medium", "low") else "medium", "llm")
                filled += 1
            else:
                info.columns[cname] = fb_c
                out.source = "llm+heuristic"
        out.tables[tname] = info
    if not filled:
        raise ValueError("dictionary JSON described none of the columns")
    return out


def build_dictionary(profile: dict, llm: LLM | None = None, source_name: str = "") -> DataDictionary:
    """Ask ``llm`` for a dictionary; fall back to heuristics on any failure."""
    fb = heuristic_dictionary(profile, source_name)
    if llm is None or not any(t["columns"] for t in profile["tables"]):
        return fb
    from .prompts import dictionary_messages
    try:
        resp = llm.chat(dictionary_messages(compact_profile(profile), fb.to_dict()), json_mode=True)
        raw = extract_json(resp.text)
        return parse_llm_dictionary(raw, profile, fb)
    except (ValueError, LLMError, KeyError, TypeError, AttributeError) as e:
        fb.warnings.append(f"LLM data dictionary unusable ({type(e).__name__}: {e}); used heuristic dictionary")
        return fb
