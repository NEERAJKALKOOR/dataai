"""Pattern detection for text columns. Pure code, no LLM.

The entry point is :func:`classify_text`, which receives the non-null values of
a string column (as ``str``) and returns a dict describing the best matching
pattern, or ``None`` when the column is plain text or a category.
"""
from __future__ import annotations

import re

import pandas as pd

EMAIL_RE = r"[A-Za-z0-9._%+\-']+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
URL_RE = r"(?:https?|ftp)://[^\s/$.?#][^\s]*|www\.[^\s]+\.[^\s]+"
UUID_RE = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
PREFIX_ID_RE = r"[A-Za-z]{1,6}[-_ ]?\d{3,}"
PERCENT_RE = r"[-+]?\d+(?:[.,]\d+)?\s?%"
CURRENCY_SYMBOLS = "$€£¥₹₩₽"
_CUR = re.escape(CURRENCY_SYMBOLS)
CURRENCY_RES = [
    rf"\(?[-+]?\s?[{_CUR}]\s?[-+]?\d[\d,.\s]*\)?",
    rf"\(?[-+]?\d[\d,.\s]*\s?[{_CUR}]\)?",
    r"\(?[-+]?\d[\d,.]*\s?(?:USD|EUR|GBP|INR|JPY|CAD|AUD|CHF|CNY)\)?",
    r"(?:USD|EUR|GBP|INR|JPY|CAD|AUD|CHF|CNY)\s?[-+]?\d[\d,.]*",
]
CURRENCY_RE = "|".join(f"(?:{r})" for r in CURRENCY_RES)
PHONE_RE = r"\+?\(?\d{1,4}\)?(?:[\s.\-]?\(?\d{1,5}\)?){2,5}(?:\s?(?:x|ext\.?)\s?\d{1,5})?"
NUMERIC_PLAIN_RE = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
NUMERIC_US_RE = r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?"
NUMERIC_EU_RE = r"[-+]?\d{1,3}(?:\.\d{3})+(?:,\d+)?"
NUMERIC_DECCOMMA_RE = r"[-+]?\d+,\d+"
NUMERIC_ANY_RE = "|".join(f"(?:{r})" for r in
                          (NUMERIC_PLAIN_RE, NUMERIC_US_RE, NUMERIC_EU_RE, NUMERIC_DECCOMMA_RE))

BOOL_TOKENS = {"true", "false", "t", "f", "yes", "no", "y", "n", "on", "off",
               "1", "0", "si", "oui", "non", "ja", "nein"}
TRUE_TOKENS = {"true", "t", "yes", "y", "on", "1", "si", "oui", "ja"}

ID_NAME_RE = re.compile(r"(?:^|[_\s\-.])(?:id|uuid|guid|key|code|ref|sku|no|num|number)$|[a-z]id$|^id",
                        re.IGNORECASE)

_MONTH_NAME = r"[A-Za-z]{3}"
_MONTH_FULL = r"[A-Za-z]{4,9}"
_TIME = r"(?:[ T]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?: ?[AaPp][Mm])?(?:Z|[+-]\d{2}:?\d{2})?)?"

# (strptime format, regex). Formats with names or ISO order are unambiguous.
_FIXED_SHAPES = [
    ("%Y-%m-%d %H:%M:%S", rf"\d{{4}}-\d{{2}}-\d{{2}}[ T]\d{{2}}:\d{{2}}:\d{{2}}(?:\.\d+)?(?:Z|[+-]\d{{2}}:?\d{{2}})?"),
    ("%Y-%m-%d %H:%M", r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}"),
    ("%Y-%m-%d", r"\d{4}-\d{2}-\d{2}"),
    ("%Y/%m/%d", r"\d{4}/\d{1,2}/\d{1,2}"),
    ("%Y.%m.%d", r"\d{4}\.\d{1,2}\.\d{1,2}"),
    ("%d %b %Y", rf"\d{{1,2}} {_MONTH_NAME} \d{{4}}"),
    ("%d %B %Y", rf"\d{{1,2}} {_MONTH_FULL} \d{{4}}"),
    ("%b %d, %Y", rf"{_MONTH_NAME} \d{{1,2}}, \d{{4}}"),
    ("%B %d, %Y", rf"{_MONTH_FULL} \d{{1,2}}, \d{{4}}"),
    ("%d-%b-%Y", rf"\d{{1,2}}-{_MONTH_NAME}-\d{{4}}"),
    ("%d-%b-%y", rf"\d{{1,2}}-{_MONTH_NAME}-\d{{2}}"),
    ("%b %Y", rf"{_MONTH_NAME} \d{{4}}"),
    ("%Y-%m", r"\d{4}-\d{2}"),
]
_NUMERIC_DATE = re.compile(rf"(\d{{1,2}})([/.\-])(\d{{1,2}})\2(\d{{4}}|\d{{2}})({_TIME})")


def _share(values: pd.Series, regex: str) -> float:
    if len(values) == 0:
        return 0.0
    return float(values.str.fullmatch(regex).fillna(False).mean())


def parse_number_text(value: str) -> float | None:
    """Parse a numeric-looking string (currency, thousands separators, decimal comma)."""
    v = str(value).strip()
    neg = v.startswith("(") and v.endswith(")") or v.startswith("-")
    v = re.sub(rf"[{_CUR}A-Za-z%()\s+\-]", "", v)
    if not v:
        return None
    if "," in v and "." in v:
        v = v.replace(".", "").replace(",", ".") if v.rfind(",") > v.rfind(".") else v.replace(",", "")
    elif "," in v:
        v = v.replace(",", ".") if re.fullmatch(r"\d+,\d{1,2}", v) else v.replace(",", "")
    elif v.count(".") > 1:
        v = v.replace(".", "")
    try:
        f = float(v)
    except ValueError:
        return None
    return -f if neg else f


def detect_dates(values: pd.Series) -> dict | None:
    """Detect date strings in one or several formats. Returns None if < 80% match."""
    vals = values.astype(str).str.strip()
    total = len(vals)
    if total == 0:
        return None
    counts: dict[str, int] = {}
    ranges: list[pd.Series] = []
    remaining = vals
    for fmt, rx in _FIXED_SHAPES:
        mask = remaining.str.fullmatch(rx).fillna(False)
        if mask.any():
            sub = remaining[mask]
            if "%H" in fmt and fmt.startswith("%Y-%m-%d"):
                parsed = pd.to_datetime(sub, format="ISO8601", errors="coerce", utc=True)
            else:
                parsed = pd.to_datetime(sub, format=fmt, errors="coerce")
            ok = int(parsed.notna().sum())
            if ok:
                counts[fmt] = counts.get(fmt, 0) + ok
                ranges.append(parsed.dropna().dt.tz_localize(None) if getattr(parsed.dt, "tz", None) is not None
                              else parsed.dropna())
            remaining = remaining[~mask]
    day_first: bool | None = None
    ambiguous = False
    numeric_groups: dict[tuple, int] = {}
    if len(remaining):
        ext = remaining.str.extract(_NUMERIC_DATE.pattern, expand=True)
        ext = ext[ext[0].notna()]
        ext = ext[ext[4].notna()]
        full = remaining.loc[ext.index].str.fullmatch(_NUMERIC_DATE.pattern).fillna(False)
        ext = ext[full]
        if len(ext):
            a = ext[0].astype(int)
            b = ext[2].astype(int)
            valid = ((a <= 31) & (b <= 31) & ((a <= 12) | (b <= 12)))
            ext, a, b = ext[valid], a[valid], b[valid]
            if len(ext):
                a_big, b_big = int((a > 12).sum()), int((b > 12).sum())
                if a_big and b_big:
                    day_first, ambiguous = None, False
                    order = "mixed"
                elif a_big:
                    day_first, order = True, "dmy"
                elif b_big:
                    day_first, order = False, "mdy"
                else:
                    day_first, ambiguous, order = None, True, "dmy"
                for (sep, ylen, tm), n in ext.groupby([1, 3, 4]).size().items():
                    ycode = "%Y" if len(ylen) == 4 else "%y"
                    tcode = ""
                    if tm:
                        tcode = " %H:%M:%S" if tm.count(":") == 2 else " %H:%M"
                        tcode = tcode.replace(" ", "T" if "T" in tm else " ")
                        if re.search(r"[AaPp][Mm]", tm):
                            tcode = tcode.replace("%H", "%I") + " %p"
                    first, second = ("%m", "%d") if order == "mdy" else ("%d", "%m")
                    fmt = f"{first}{sep}{second}{sep}{ycode}{tcode}"
                    counts[fmt] = counts.get(fmt, 0) + int(n)
                    numeric_groups[(sep, ylen, tm)] = int(n)
                if order in ("dmy", "mdy") and not ambiguous:
                    fmt_order = "%d/%m/%Y" if order == "dmy" else "%m/%d/%Y"
                    try:
                        p = pd.to_datetime(ext[0] + "/" + ext[2] + "/" + ext[3].where(ext[3].str.len() == 4, "20" + ext[3]),
                                           format=fmt_order, errors="coerce").dropna()
                        ranges.append(p)
                    except Exception:  # pragma: no cover - defensive
                        pass
    matched = sum(counts.values())
    rate = matched / total
    if rate < 0.8:
        return None
    primary = max(counts, key=counts.get)
    significant = [f for f, n in counts.items() if n / matched >= 0.02]
    out = {
        "kind": "date",
        "match_rate": round(rate, 4),
        "formats": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "primary_format": primary,
        "mixed_formats": len(significant) > 1,
        "day_first": day_first,
        "ambiguous_day_month": ambiguous,
    }
    if ranges:
        allv = pd.concat(ranges)
        if len(allv):
            out["min"] = allv.min().isoformat()
            out["max"] = allv.max().isoformat()
    return out


def detect_mixed_dayfirst(info: dict) -> str | None:
    if info.get("ambiguous_day_month"):
        return "day/month order is ambiguous (all day and month parts are <= 12)"
    return None


def classify_text(values: pd.Series, name: str = "", unique_rate: float = 0.0,
                  n_unique: int = 0) -> dict | None:
    """Classify a series of non-null strings. Returns {"kind": ..., ...} or None."""
    v = values.astype(str).str.strip()
    v = v[v != ""]
    if len(v) == 0:
        return None
    lower = v.str.lower()

    if _share(v, EMAIL_RE) >= 0.9:
        return {"kind": "email"}
    if _share(v, URL_RE) >= 0.9:
        return {"kind": "url"}
    if _share(v, UUID_RE) >= 0.9:
        return {"kind": "id", "style": "uuid"}

    dates = detect_dates(v)
    if dates:
        return dates

    if _share(v, CURRENCY_RE) >= 0.9 and v.str.contains(rf"[{_CUR}]|[A-Z]{{3}}").mean() >= 0.9:
        sym = v.str.extract(rf"([{_CUR}]|USD|EUR|GBP|INR|JPY|CAD|AUD|CHF|CNY)")[0].dropna()
        nums = v.map(parse_number_text).dropna()
        out = {"kind": "currency", "symbol": sym.mode().iloc[0] if len(sym) else None}
        if len(nums):
            out.update(min=float(nums.min()), max=float(nums.max()), parsed_rate=round(len(nums) / len(v), 4))
        return out
    if _share(v, PERCENT_RE) >= 0.9:
        nums = v.map(parse_number_text).dropna()
        out = {"kind": "percentage"}
        if len(nums):
            out.update(min=float(nums.min()), max=float(nums.max()))
        return out

    uniq = set(lower.unique())
    if uniq <= BOOL_TOKENS and 1 <= len(uniq) <= 3 and any(not t.isdigit() for t in uniq):
        return {"kind": "boolean_text", "values": sorted(uniq),
                "true_values": sorted(uniq & TRUE_TOKENS)}

    # zero padded codes such as 00123 (loader keeps them as text on purpose)
    if _share(v, r"\d+") >= 0.95 and v.str.len().nunique() == 1 and v.str.len().iloc[0] > 1 \
            and v.str.startswith("0").any():
        return {"kind": "id", "style": "zero_padded_code", "length": int(v.str.len().iloc[0])}

    if _share(v, PHONE_RE) >= 0.9 and v.str.contains(r"[+()\-.\s]").mean() >= 0.8:
        digits = v.str.count(r"\d")
        if digits.min() >= 7 and digits.max() <= 15:
            return {"kind": "phone"}

    num_share = _share(v, NUMERIC_ANY_RE)
    if num_share >= 0.9:
        has_us = v.str.fullmatch(NUMERIC_US_RE).mean() > 0
        has_eu = v.str.fullmatch(NUMERIC_EU_RE).mean() > 0
        has_dc = v.str.fullmatch(NUMERIC_DECCOMMA_RE).mean() > 0
        nums = v.map(parse_number_text).dropna()
        style = "decimal_comma" if (has_eu or has_dc) and not has_us else (
            "thousands_comma" if has_us else "plain")
        out = {"kind": "numeric_text", "style": style,
               "non_numeric_values": int((~v.str.fullmatch(NUMERIC_ANY_RE).fillna(False)).sum())}
        if len(nums):
            out.update(min=float(nums.min()), max=float(nums.max()))
        return out
    if 0.05 <= num_share < 0.9:
        bad = v[~v.str.fullmatch(NUMERIC_ANY_RE).fillna(False)]
        return {"kind": "mixed", "numeric_share": round(num_share, 4),
                "non_numeric_examples": [str(x) for x in bad.drop_duplicates().head(5)]}

    prefixed = _share(v, PREFIX_ID_RE)
    if prefixed >= 0.9 and (unique_rate >= 0.5 or ID_NAME_RE.search(name or "")):
        return {"kind": "id", "style": "prefixed_number"}
    if ID_NAME_RE.search(name or "") and unique_rate >= 0.9:
        return {"kind": "id", "style": "unique_code"}
    return None
