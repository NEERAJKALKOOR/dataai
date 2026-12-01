"""Universal file loaders. ``load(path) -> Dataset``.

Supported: CSV/TSV/TXT (delimiter + encoding sniffing, junk header lines),
Excel (all sheets), JSON, JSON Lines, Parquet, SQLite and DuckDB files.
Large delimited files are sampled through DuckDB instead of loaded fully.
"""
from __future__ import annotations

import codecs
import csv
import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

LARGE_FILE_BYTES = 50 * 1024 * 1024
SAMPLE_ROWS = 200_000
MAX_DB_TABLE_ROWS = 500_000
SNIFF_BYTES = 256 * 1024

TEXT_EXT = {".csv", ".tsv", ".txt", ".dat", ".tab", ".psv", ".text"}
EXCEL_EXT = {".xlsx", ".xlsm", ".xls"}
JSON_EXT = {".json"}
JSONL_EXT = {".jsonl", ".ndjson"}
PARQUET_EXT = {".parquet", ".pq"}
SQLITE_EXT = {".sqlite", ".sqlite3", ".db", ".db3"}
DUCKDB_EXT = {".duckdb", ".ddb"}


@dataclass
class Dataset:
    """Tables plus metadata describing how they were loaded."""
    name: str
    source: str
    kind: str
    tables: dict[str, pd.DataFrame]
    metadata: dict[str, Any] = field(default_factory=dict)
    schema: dict[str, Any] = field(default_factory=dict)  # db-backed: columns, foreign keys
    row_counts: dict[str, int] = field(default_factory=dict)  # true row counts (may exceed len(df))
    warnings: list[str] = field(default_factory=list)

    @property
    def foreign_keys(self) -> list[dict]:
        out = []
        for t, info in self.schema.items():
            for fk in info.get("foreign_keys", []):
                out.append({"table": t, **fk})
        return out

    def to_dict(self) -> dict:
        return {
            "name": self.name, "source": self.source, "kind": self.kind,
            "tables": {t: {"rows": self.row_counts.get(t, len(df)), "loaded_rows": len(df),
                           "columns": [str(c) for c in df.columns]} for t, df in self.tables.items()},
            "metadata": self.metadata, "foreign_keys": self.foreign_keys, "warnings": self.warnings,
        }


# --------------------------------------------------------------------- helpers
def detect_encoding(raw: bytes) -> str:
    """BOM first, then strict UTF-8, then charset-normalizer, then latin-1."""
    if raw.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    if raw.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return "utf-32"
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    try:
        codecs.getincrementaldecoder("utf-8")().decode(raw, final=False)
        return "utf-8"
    except UnicodeDecodeError:
        pass
    # UTF-16 without BOM: lots of NUL bytes
    if raw and raw.count(b"\x00") / len(raw) > 0.2:
        for enc in ("utf-16-le", "utf-16-be"):
            try:
                raw.decode(enc)
                return enc
            except UnicodeDecodeError:
                continue
    try:
        from charset_normalizer import from_bytes
        best = from_bytes(raw).best()
        if best is not None and best.encoding:
            enc = best.encoding
            codecs.lookup(enc)
            return enc
    except Exception:
        pass
    return "latin-1"


def _count_fields(line: str, delim: str) -> int:
    try:
        return len(next(csv.reader([line], delimiter=delim)))
    except (csv.Error, StopIteration):
        return 0


def sniff_layout(text: str) -> tuple[str, int]:
    """Return (delimiter, number_of_junk_lines_before_header)."""
    lines = text.splitlines()[:300]
    best: tuple[int, str, int] | None = None
    for d in (",", ";", "\t", "|"):
        counts = [_count_fields(l, d) if l.strip() else 0 for l in lines]
        nonzero = [c for c in counts if c > 1]
        if not nonzero:
            continue
        mode = max(set(nonzero), key=lambda c: (nonzero.count(c), c))
        score = nonzero.count(mode) * (1 + min(mode, 20) / 100)
        if best is None or score > best[0]:
            first = next(i for i, c in enumerate(counts) if c == mode)
            best = (score, d, first)
    if best is None:
        try:
            sample = "\n".join(lines[:50])
            return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter, 0
        except csv.Error:
            return ",", 0
    _, d, first = best
    # only skip when it really looks like a banner (needs a following consistent block)
    return d, first


_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_LEADING_ZERO = re.compile(r"[-+]?0\d")


def infer_types(df: pd.DataFrame) -> pd.DataFrame:
    """Strip text, convert clean numeric string columns. Dates and IDs stay as text."""
    out = {}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            out[c] = s
            continue
        s = s.astype("object").map(lambda x: x.strip() if isinstance(x, str) else x)
        s = s.where(s != "", None)
        nn = s.dropna()
        if len(nn) and nn.map(lambda x: isinstance(x, str)).all():
            ok = nn.str.fullmatch(_NUM_RE.pattern).all()
            if ok and not nn.str.match(_LEADING_ZERO.pattern).any() and not (nn.str.fullmatch(r"[-+]?\d+").any() and nn.str.len().max() > 15):
                num = pd.to_numeric(s, errors="coerce")
                out[c] = num
                continue
        out[c] = s
    res = pd.DataFrame(out, index=df.index)
    res.columns = df.columns
    return res


def _stringify_complex(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if df[c].dtype == object:
            sample = df[c].dropna().head(200)
            if sample.map(lambda x: isinstance(x, (list, dict, tuple, set, bytes, bytearray))).any():
                df[c] = df[c].map(
                    lambda x: json.dumps(x, default=str) if isinstance(x, (list, dict, tuple, set))
                    else (repr(x) if isinstance(x, (bytes, bytearray)) else x))
    return df


def _q(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _sql_str(s: str) -> str:
    return "'" + str(s).replace("'", "''") + "'"


# --------------------------------------------------------------------- loaders
def _load_delimited(path: Path, max_bytes: int) -> Dataset:
    size = path.stat().st_size
    name = path.stem
    if size == 0:
        return Dataset(name, str(path), "delimited", {name: pd.DataFrame()},
                       {"encoding": None, "delimiter": None, "skipped_lines": 0, "empty_file": True},
                       row_counts={name: 0}, warnings=["file is empty (0 bytes)"])
    with open(path, "rb") as f:
        raw = f.read(SNIFF_BYTES)
    enc = detect_encoding(raw)
    text = raw.decode(enc, errors="replace").lstrip("\ufeff")
    if size > len(raw):  # drop a possibly truncated final line
        text = text.rsplit("\n", 1)[0] if "\n" in text else text
    delim, skip = sniff_layout(text)
    header_line = text.splitlines()[skip] if text.splitlines() else ""
    raw_header = next(csv.reader([header_line], delimiter=delim), [])
    dupes = sorted({h for h in raw_header if raw_header.count(h) > 1 and h != ""})
    meta = {"encoding": enc, "delimiter": delim, "skipped_lines": skip,
            "skipped_text": text.splitlines()[:skip], "file_bytes": size}
    warnings = []
    if skip:
        warnings.append(f"skipped {skip} junk line(s) before the header")
    if dupes:
        meta["duplicate_columns"] = dupes
        warnings.append(f"duplicate column names in header: {dupes}")

    if size > max_bytes and enc in ("utf-8", "utf-8-sig", "ascii") and skip < 1000:
        try:
            ds = _load_large_with_duckdb(path, name, delim, skip, meta)
            ds.warnings.extend(warnings)
            return ds
        except Exception as e:  # fall back to pandas chunk sampling
            warnings.append(f"duckdb large-file path failed ({e}); sampled with pandas")

    read_kw = dict(sep=delim, encoding=enc, skiprows=skip, dtype=str, on_bad_lines="skip",
                   encoding_errors="replace")
    try:
        if size > max_bytes:
            df = pd.read_csv(path, nrows=SAMPLE_ROWS, **read_kw)
            with open(path, "rb") as f:
                total = max(sum(chunk.count(b"\n") for chunk in iter(lambda: f.read(1 << 20), b"")) - skip - 1, len(df))
            meta.update(sampled=True, total_rows=total)
        else:
            df = pd.read_csv(path, **read_kw)
            total = len(df)
    except pd.errors.EmptyDataError:
        df, total = pd.DataFrame(), 0
    df = infer_types(df)
    return Dataset(name, str(path), "delimited", {name: df}, meta, row_counts={name: total}, warnings=warnings)


def _load_large_with_duckdb(path: Path, name: str, delim: str, skip: int, meta: dict) -> Dataset:
    import duckdb
    src = (f"read_csv({_sql_str(str(path))}, delim={_sql_str(delim)}, skip={skip}, header=true, "
           f"all_varchar=true, ignore_errors=true, sample_size=20000)")
    con = duckdb.connect()
    try:
        total = con.execute(f"SELECT count(*) FROM {src}").fetchone()[0]
        df = con.execute(f"SELECT * FROM {src} USING SAMPLE reservoir({SAMPLE_ROWS} ROWS) REPEATABLE (42)").df()
    finally:
        con.close()
    df = infer_types(df)
    meta = {**meta, "sampled": True, "total_rows": int(total), "duckdb_source": src, "sample_rows": len(df)}
    return Dataset(name, str(path), "delimited", {name: df}, meta, row_counts={name: int(total)},
                   warnings=[f"large file ({meta['file_bytes'] / 1e6:.0f} MB): profiled a random sample of {len(df):,} of {total:,} rows via DuckDB"])


def _load_excel(path: Path) -> Dataset:
    sheets = pd.read_excel(path, sheet_name=None)
    tables = {}
    for sname, df in sheets.items():
        df = df.dropna(how="all").dropna(axis=1, how="all") if len(df) else df
        tables[str(sname)] = _stringify_complex(df.reset_index(drop=True))
    return Dataset(path.stem, str(path), "excel", tables, {"sheets": list(tables)},
                   row_counts={t: len(d) for t, d in tables.items()})


def _flatten(records: list, sep: str = "_") -> pd.DataFrame:
    if records and all(isinstance(r, dict) for r in records):
        df = pd.json_normalize(records, sep=sep)
    else:
        df = pd.DataFrame({"value": records})
    return _stringify_complex(df)


def _load_json(path: Path) -> Dataset:
    raw = path.read_bytes()
    enc = detect_encoding(raw[:SNIFF_BYTES])
    text = raw.decode(enc, errors="replace").lstrip("\ufeff")
    name = path.stem
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return _load_jsonl_text(text, path, enc)
    tables: dict[str, pd.DataFrame] = {}
    meta: dict[str, Any] = {"encoding": enc}
    if isinstance(obj, list):
        tables[name] = _flatten(obj)
    elif isinstance(obj, dict):
        lists = {k: v for k, v in obj.items() if isinstance(v, list) and v and all(isinstance(i, dict) for i in v)}
        if lists:
            for k, v in lists.items():
                tables[str(k)] = _flatten(v)
            meta["other_keys"] = {k: v for k, v in obj.items() if k not in lists and not isinstance(v, (list, dict))}
        elif obj and all(isinstance(v, dict) for v in obj.values()):
            recs = [{"key": k, **v} for k, v in obj.items()]
            tables[name] = _flatten(recs)
        else:
            tables[name] = _flatten([obj])
    else:
        tables[name] = pd.DataFrame({"value": [obj]})
    return Dataset(name, str(path), "json", tables, meta, row_counts={t: len(d) for t, d in tables.items()})


def _load_jsonl_text(text: str, path: Path, enc: str) -> Dataset:
    records, bad = [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    df = _flatten(records)
    warnings = [f"skipped {bad} unparseable line(s)"] if bad else []
    return Dataset(path.stem, str(path), "jsonl", {path.stem: df}, {"encoding": enc, "bad_lines": bad},
                   row_counts={path.stem: len(df)}, warnings=warnings)


def _load_jsonl(path: Path) -> Dataset:
    raw = path.read_bytes()
    enc = detect_encoding(raw[:SNIFF_BYTES])
    return _load_jsonl_text(raw.decode(enc, errors="replace").lstrip("\ufeff"), path, enc)


def _load_parquet(path: Path) -> Dataset:
    df = _stringify_complex(pd.read_parquet(path))
    return Dataset(path.stem, str(path), "parquet", {path.stem: df}, {}, row_counts={path.stem: len(df)})


def _load_sqlite(path: Path) -> Dataset:
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        objs = con.execute("SELECT name, type FROM sqlite_master WHERE type IN ('table','view') "
                           "AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()
        tables, schema, counts, warnings = {}, {}, {}, []
        for tname, ttype in objs:
            cols = [{"name": r[1], "type": r[2], "notnull": bool(r[3]), "pk": bool(r[5])}
                    for r in con.execute(f"PRAGMA table_info({_q(tname)})")]
            fks: dict[int, dict] = {}
            for r in con.execute(f"PRAGMA foreign_key_list({_q(tname)})"):
                fk = fks.setdefault(r[0], {"columns": [], "ref_table": r[2], "ref_columns": []})
                fk["columns"].append(r[3])
                fk["ref_columns"].append(r[4])
            try:
                n = con.execute(f"SELECT count(*) FROM {_q(tname)}").fetchone()[0]
                df = pd.read_sql_query(f"SELECT * FROM {_q(tname)} LIMIT {MAX_DB_TABLE_ROWS}", con)
            except Exception as e:
                warnings.append(f"could not read {tname}: {e}")
                continue
            tables[tname] = _stringify_complex(df)
            counts[tname] = int(n)
            schema[tname] = {"columns": cols, "foreign_keys": list(fks.values()),
                             "row_count": int(n), "is_view": ttype == "view"}
    finally:
        con.close()
    return Dataset(path.stem, str(path), "sqlite", tables, {"read_only": True}, schema, counts, warnings)


def _load_duckdb(path: Path) -> Dataset:
    import duckdb
    con = duckdb.connect(str(path), read_only=True)
    try:
        objs = con.execute("SELECT table_name, table_type FROM information_schema.tables "
                           "WHERE table_schema = 'main' ORDER BY table_name").fetchall()
        fk_rows = con.execute("SELECT table_name, constraint_column_names, referenced_table, "
                              "referenced_column_names FROM duckdb_constraints() "
                              "WHERE constraint_type = 'FOREIGN KEY'").fetchall()
        pk_rows = con.execute("SELECT table_name, constraint_column_names FROM duckdb_constraints() "
                              "WHERE constraint_type = 'PRIMARY KEY'").fetchall()
        pks = {t: set(c) for t, c in pk_rows}
        tables, schema, counts, warnings = {}, {}, {}, []
        for tname, ttype in objs:
            cols = [{"name": r[0], "type": r[1], "notnull": r[2] == "NO", "pk": r[0] in pks.get(tname, set())}
                    for r in con.execute("SELECT column_name, data_type, is_nullable FROM information_schema.columns "
                                         "WHERE table_schema='main' AND table_name = ? ORDER BY ordinal_position", [tname]).fetchall()]
            fks = [{"columns": list(c), "ref_table": rt, "ref_columns": list(rc)}
                   for t, c, rt, rc in fk_rows if t == tname]
            try:
                n = con.execute(f"SELECT count(*) FROM {_q(tname)}").fetchone()[0]
                df = con.execute(f"SELECT * FROM {_q(tname)} LIMIT {MAX_DB_TABLE_ROWS}").df()
            except Exception as e:
                warnings.append(f"could not read {tname}: {e}")
                continue
            tables[tname] = _stringify_complex(df)
            counts[tname] = int(n)
            schema[tname] = {"columns": cols, "foreign_keys": fks, "row_count": int(n),
                             "is_view": ttype == "VIEW"}
    finally:
        con.close()
    return Dataset(path.stem, str(path), "duckdb", tables, {"read_only": True}, schema, counts, warnings)


# ------------------------------------------------------------------- dispatch
def _sniff_kind(path: Path) -> str:
    with open(path, "rb") as f:
        head = f.read(4096)
    ext = path.suffix.lower()
    if head.startswith(b"SQLite format 3\x00"):
        return "sqlite"
    if head[8:12] == b"DUCK":
        return "duckdb"
    if head.startswith(b"PAR1"):
        return "parquet"
    if head.startswith(b"PK\x03\x04") and ext in EXCEL_EXT | {""}:
        return "excel"
    if head.startswith(b"\xd0\xcf\x11\xe0"):
        return "excel"
    if ext in EXCEL_EXT:
        return "excel"
    if ext in PARQUET_EXT:
        return "parquet"
    if ext in JSONL_EXT:
        return "jsonl"
    if ext in JSON_EXT:
        return "json"
    if ext in TEXT_EXT:
        stripped = head.lstrip(codecs.BOM_UTF8).lstrip()
        return "delimited"
    if ext in SQLITE_EXT | DUCKDB_EXT:
        raise ValueError(f"{path.name} is not a valid database file")
    stripped = head.lstrip(codecs.BOM_UTF8).lstrip()
    if stripped[:1] in (b"{", b"["):
        return "json"
    return "delimited"


def load(path: str | Path, max_bytes: int = LARGE_FILE_BYTES) -> Dataset:
    """Load any supported file into a :class:`Dataset`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"no such file: {p}")
    if p.is_dir():
        raise ValueError(f"{p} is a directory; pass a file")
    kind = _sniff_kind(p)
    if kind == "sqlite":
        return _load_sqlite(p)
    if kind == "duckdb":
        return _load_duckdb(p)
    if kind == "parquet":
        return _load_parquet(p)
    if kind == "excel":
        return _load_excel(p)
    if kind == "jsonl":
        return _load_jsonl(p)
    if kind == "json":
        return _load_json(p)
    return _load_delimited(p, max_bytes)
