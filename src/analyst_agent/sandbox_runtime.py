"""Code that runs INSIDE the sandbox subprocess, plus the static validators.

This file is executed as a script (``python -I sandbox_runtime.py config.json``) so it must
only use the standard library at import time. The validators are also imported by
``sandbox.py`` in the parent process so both sides apply the same rules.

Threat model: the code comes from an LLM that may make mistakes or be steered by
hostile data. Defences are layered (static checks, read-only locked DuckDB, no network,
rlimits, timeout, scratch working directory). It is not a hardened jail against a
determined human attacker; run in a container for that.
"""
from __future__ import annotations

import ast
import json
import re
import sys

# ----------------------------------------------------------------- SQL validation
class UnsafeCode(Exception):
    """Generated SQL or Python violated a sandbox rule."""


_FORBIDDEN_SQL = re.compile(
    r"\b(drop|delete|insert|update|alter|create|attach|detach|copy|pragma|install|load|export|import|"
    r"call|set|reset|truncate|vacuum|checkpoint|grant|revoke|merge|use|execute|prepare|begin|commit|"
    r"rollback|force|upsert|comment)\b", re.I)
_REPLACE_STMT = re.compile(r"\breplace\b(?!\s*\()", re.I)
_FORBIDDEN_FUNCS = re.compile(
    r"\b(read_\w+|\w+_scan|glob|sniff_csv|duckdb_\w+|pragma_\w+|query_table|getenv|current_setting|"
    r"write_\w+|to_parquet|to_csv)\b", re.I)
_TOKEN = re.compile(r"""--[^\n]*|/\*.*?\*/|'(?:[^']|'')*'|"(?:[^"]|"")*\"""", re.S)


def validate_sql(sql: str) -> str:
    """Return the cleaned statement or raise UnsafeCode. Only a single SELECT/WITH is allowed."""
    if not isinstance(sql, str) or not sql.strip():
        raise UnsafeCode("empty SQL")
    literals: list[str] = []

    def blank(m: re.Match) -> str:
        t = m.group(0)
        if t.startswith("--") or t.startswith("/*"):
            return " "
        literals.append(t)
        return "'X'" if t[0] == "'" else '"X"'

    stripped = _TOKEN.sub(blank, sql)
    if "/*" in stripped or "*/" in stripped:
        raise UnsafeCode("unterminated comment")
    body = stripped.strip().rstrip(";").strip()
    if ";" in body:
        raise UnsafeCode("multiple SQL statements are not allowed")
    first = re.match(r"\(*\s*([A-Za-z_]+)", body)
    if not first or first.group(1).lower() not in ("select", "with", "from"):
        raise UnsafeCode("only SELECT queries are allowed")
    m = _FORBIDDEN_SQL.search(body) or _REPLACE_STMT.search(body)
    if m:
        raise UnsafeCode(f"forbidden SQL keyword: {m.group(0).upper()}")
    m = _FORBIDDEN_FUNCS.search(body)
    if m:
        raise UnsafeCode(f"forbidden SQL function: {m.group(0)}")
    if re.search(r"\b(from|join)\s+'X'", body, re.I):
        raise UnsafeCode("reading files from SQL is not allowed")
    return sql.strip().rstrip(";")


# -------------------------------------------------------------- Python validation
ALLOWED_IMPORTS = {
    "pandas", "numpy", "duckdb", "math", "statistics", "datetime", "re", "json", "collections",
    "itertools", "functools", "decimal", "fractions", "string", "calendar", "typing", "dateutil",
    "warnings", "textwrap", "operator", "numbers", "random", "scipy", "sklearn", "statsmodels",
}
_BANNED_CALLS = {"eval", "exec", "compile", "__import__", "open", "input", "breakpoint", "globals",
                 "locals", "vars", "setattr", "delattr", "getattr", "memoryview", "exit", "quit"}
_BANNED_ATTRS = {
    "read_csv", "read_excel", "read_parquet", "read_json", "read_pickle", "read_sql", "read_sql_query",
    "read_sql_table", "read_html", "read_table", "read_fwf", "read_feather", "read_orc", "read_hdf",
    "read_xml", "read_clipboard", "read_stata", "read_sas", "read_spss", "read_fwf",
    "to_csv", "to_excel", "to_parquet", "to_pickle", "to_sql", "to_hdf", "to_feather", "to_orc",
    "to_xml", "to_clipboard", "to_stata", "load", "save", "savez", "savetxt", "loadtxt", "genfromtxt",
    "fromfile", "tofile", "memmap", "system", "popen", "remove", "unlink", "rmdir", "rmtree",
    "load_extension", "install_extension", "read_text", "write_text", "write_bytes", "read_bytes",
}


def validate_python(code: str) -> ast.Module:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise SyntaxError(f"generated code has a syntax error: {e}") from e
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise UnsafeCode(f"import of '{a.name}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                raise UnsafeCode(f"import from '{node.module}' is not allowed")
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in _BANNED_CALLS:
                raise UnsafeCode(f"call to '{f.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr in _BANNED_ATTRS:
                raise UnsafeCode(f"use of '.{node.attr}' is not allowed")
            if node.attr.startswith("__") and node.attr.endswith("__"):
                raise UnsafeCode(f"access to '{node.attr}' is not allowed")
        elif isinstance(node, ast.Name):
            if node.id in ("__builtins__", "__import__", "__loader__", "__spec__"):
                raise UnsafeCode(f"use of '{node.id}' is not allowed")
    return tree


# ------------------------------------------------------------ runtime (child side)
def _apply_limits(cfg: dict) -> None:
    try:
        import resource
    except ImportError:  # non-POSIX
        return
    def lim(which, soft):
        try:
            resource.setrlimit(which, (soft, soft))
        except (ValueError, OSError):
            pass
    lim(resource.RLIMIT_AS, int(cfg["memory_mb"]) * 1024 * 1024)
    lim(resource.RLIMIT_CPU, int(cfg["timeout"]) + 5)
    lim(resource.RLIMIT_FSIZE, 64 * 1024 * 1024)
    lim(resource.RLIMIT_CORE, 0)


def _block_network() -> None:
    import socket

    def blocked(*a, **k):
        raise PermissionError("network access is disabled in the sandbox")

    class _NoSocket:
        def __init__(self, *a, **k):
            blocked()

    for name in ("create_connection", "getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr",
                 "create_server", "socketpair", "fromfd"):
        if hasattr(socket, name):
            setattr(socket, name, blocked)
    socket.socket = _NoSocket
    try:
        import _socket
        _socket.socket = _NoSocket
        _socket.getaddrinfo = blocked
    except ImportError:
        pass


def _block_processes() -> None:
    import os
    import subprocess

    def blocked(*a, **k):
        raise PermissionError("starting processes is disabled in the sandbox")

    for name in ("system", "popen", "fork", "forkpty", "execv", "execve", "execvp", "execvpe", "execl",
                 "execle", "execlp", "execlpe", "spawnl", "spawnv", "spawnvp", "posix_spawn", "posix_spawnp",
                 "remove", "unlink", "rmdir", "removedirs", "rename", "kill"):
        if hasattr(os, name):
            setattr(os, name, blocked)
    subprocess.Popen = blocked
    subprocess.run = blocked
    subprocess.call = blocked
    subprocess.check_output = blocked


_NUM_CLEAN = re.compile(r"[^\d.\-+eE]")


def _helpers(pd, np):
    def to_num(s):
        """Parse currency / thousands separators / percent / (negative) / EU decimals to float."""
        s = pd.Series(s)
        if pd.api.types.is_numeric_dtype(s):
            return s.astype(float)
        t = s.astype("object").map(lambda x: None if x is None or (isinstance(x, float) and x != x) else str(x).strip())
        neg = t.map(lambda x: bool(x) and x.startswith("(") and x.endswith(")"))

        def one(x):
            if not x:
                return None
            x = x.strip("()").replace("\u00a0", "").replace(" ", "")
            if re.search(r"\d\.\d{3}(?:\.|,|$)", x) and "," in x and x.rfind(",") > x.rfind("."):
                x = x.replace(".", "").replace(",", ".")  # 1.234,56
            elif re.fullmatch(r"[^\d]*\d{1,3}(?:,\d{3})*(?:\.\d+)?[^\d]*", x) or x.count(",") > 1:
                x = x.replace(",", "")
            elif re.fullmatch(r"[^\d]*\d+,\d{1,2}[^\d]*", x):
                x = x.replace(",", ".")
            return _NUM_CLEAN.sub("", x) or None

        out = pd.to_numeric(t.map(one), errors="coerce").astype(float)
        return out.where(~neg, -out)

    def to_date(s, fmt=None, dayfirst=False):
        """Parse strings to datetime. Tries ``fmt`` first, then falls back to mixed formats."""
        import warnings
        s = pd.Series(s)
        if pd.api.types.is_datetime64_any_dtype(s):
            return s
        if pd.api.types.is_numeric_dtype(s) and fmt:
            s = s.map(lambda x: None if x != x else str(int(x)))
        s = s.astype("object").where(s.notna(), None)
        out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")

        def naive(x):
            if getattr(x.dt, "tz", None) is not None:
                x = x.dt.tz_convert("UTC").dt.tz_localize(None)
            return x

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if fmt:
                out = naive(pd.to_datetime(s, format=fmt, errors="coerce", utc=True))
            miss = out.isna() & s.notna()
            if miss.any():
                try:
                    alt = pd.to_datetime(s[miss], format="mixed", dayfirst=bool(dayfirst), errors="coerce", utc=True)
                except (TypeError, ValueError):
                    alt = pd.to_datetime(s[miss], dayfirst=bool(dayfirst), errors="coerce", utc=True)
                alt = naive(alt)
                out = out.where(~miss, alt.reindex(out.index))
            out = pd.to_datetime(out, errors="coerce")
        return out

    return to_num, to_date


def _frame_payload(res, pd, np, max_rows: int) -> dict:
    if isinstance(res, pd.Series):
        res = res.to_frame(res.name if res.name is not None else "value")
        if not isinstance(res.index, pd.RangeIndex):
            res = res.reset_index()
    elif isinstance(res, dict) and res and not all(isinstance(v, (list, tuple, pd.Series, np.ndarray)) for v in res.values()):
        res = pd.DataFrame({"key": list(res.keys()), "value": list(res.values())})
    elif isinstance(res, (list, tuple, np.ndarray)):
        res = pd.DataFrame({"value": list(res)})
    elif isinstance(res, dict):
        res = pd.DataFrame(res)
    elif not isinstance(res, pd.DataFrame):
        res = pd.DataFrame({"value": [res]})
    if isinstance(res, pd.DataFrame):
        if not isinstance(res.index, pd.RangeIndex) and (res.index.name is not None or isinstance(res.index, pd.MultiIndex)):
            res = res.reset_index()
        res = res.copy()
        res.columns = [" / ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in res.columns]
    total = len(res)
    head = res.head(max_rows)
    rows = json.loads(head.to_json(orient="values", date_format="iso", default_handler=str))
    return {"columns": list(head.columns), "rows": rows, "total_rows": total, "truncated": total > max_rows}


def run_child(cfg_path: str) -> int:
    with open(cfg_path) as f:
        cfg = json.load(f)
    _apply_limits(cfg)
    import io
    import contextlib
    import numpy as np
    import pandas as pd
    import duckdb
    _block_network()
    _block_processes()
    out = {"ok": False}
    buf = io.StringIO()
    try:
        con = duckdb.connect(cfg["db"], read_only=True)
        con.execute("SET threads=2")
        con.execute(f"SET memory_limit='{max(int(cfg['memory_mb']) // 2, 128)}MB'")
        con.execute("SET enable_external_access=false")
        con.execute("SET lock_configuration=true")
        to_num, to_date = _helpers(pd, np)
        names = [r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()]

        def q(sql):
            """Run a validated SELECT and return a DataFrame."""
            return con.execute(validate_sql(sql)).df()

        def load(name):
            if name not in names:
                raise KeyError(f"unknown table {name!r}; available: {names}")
            return con.execute('SELECT * FROM "' + name.replace('"', '""') + '"').df()

        env = {"__name__": "__sandbox__", "pd": pd, "np": np, "duckdb": duckdb, "con": con, "q": q,
               "load": load, "tables": names, "to_num": to_num, "to_date": to_date}
        code = open(cfg["code"]).read()
        if cfg["language"] == "sql":
            code = "result = q(" + repr(code) + ")"
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<generated>", "exec"), env)
        if "result" not in env:
            raise NameError("the code must assign its final answer to a variable named `result`")
        out.update(ok=True, **_frame_payload(env["result"], pd, np, int(cfg["max_rows"])))
    except BaseException as e:  # noqa: BLE001 - report everything to the parent
        import traceback
        tb = traceback.extract_tb(e.__traceback__)
        frames = [f for f in tb if f.filename == "<generated>"]
        line = frames[-1].lineno if frames else None
        out.update(ok=False, error_type=type(e).__name__, error=str(e)[:2000], line=line)
        if isinstance(e, MemoryError):
            out["error"] = "out of memory (sandbox memory limit reached)"
    out["stdout"] = buf.getvalue()[:4000]
    with open(cfg["out"], "w") as f:
        json.dump(out, f)
    return 0


if __name__ == "__main__":
    sys.exit(run_child(sys.argv[1]))
