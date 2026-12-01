"""Run generated SQL / pandas code in an isolated subprocess.

The parent writes the loaded tables to a scratch DuckDB file. The child opens it read-only
with external access disabled and the configuration locked, has no network, runs with
memory / CPU / file-size rlimits inside a scratch working directory, and is killed when
the timeout expires. Output rows are capped. See ``sandbox_runtime`` for the threat model.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import sandbox_runtime
from .loaders import Dataset
from .sandbox_runtime import UnsafeCode, validate_python, validate_sql

__all__ = ["Sandbox", "SandboxResult", "UnsafeCode", "validate_sql", "validate_python"]


@dataclass
class SandboxResult:
    ok: bool
    frame: pd.DataFrame | None = None
    total_rows: int = 0
    truncated: bool = False
    stdout: str = ""
    error_type: str | None = None
    error: str | None = None
    line: int | None = None
    elapsed: float = 0.0
    timed_out: bool = False

    def error_text(self) -> str:
        if self.ok:
            return ""
        where = f" (line {self.line})" if self.line else ""
        return f"{self.error_type}: {self.error}{where}"


def _safe_name(c, seen: set) -> str:
    name = str(c) if str(c).strip() else "unnamed"
    base, i = name, 1
    while name in seen:
        name = f"{base}_{i}"
        i += 1
    seen.add(name)
    return name


def write_database(dataset: Dataset, path: Path) -> dict[str, str]:
    """Copy the dataset tables into a DuckDB file. Returns {table: note} for skipped tables."""
    import duckdb
    skipped: dict[str, str] = {}
    con = duckdb.connect(str(path))
    try:
        for tname, df in dataset.tables.items():
            if df.shape[1] == 0:
                skipped[tname] = "no columns"
                continue
            seen: set = set()
            df = df.copy()
            df.columns = [_safe_name(c, seen) for c in df.columns]
            quoted = '"' + tname.replace('"', '""') + '"'
            for attempt in (0, 1):
                try:
                    con.register("_df", df)
                    con.execute(f"CREATE TABLE {quoted} AS SELECT * FROM _df")
                    con.unregister("_df")
                    break
                except Exception:
                    con.unregister("_df")
                    if attempt:
                        skipped[tname] = "could not be copied to DuckDB"
                        break
                    for c in df.columns:  # mixed-type object columns: fall back to text
                        if df[c].dtype == object:
                            df[c] = df[c].map(lambda x: None if x is None or x != x else str(x))
    finally:
        con.close()
    return skipped


class Sandbox:
    def __init__(self, dataset: Dataset, timeout: float = 30.0, memory_mb: int = 4096, max_rows: int = 1000):
        self.timeout, self.memory_mb, self.max_rows = timeout, memory_mb, max_rows
        self.workdir = Path(tempfile.mkdtemp(prefix="analyst_sandbox_"))
        self.db_path = self.workdir / "data.duckdb"
        self.skipped = write_database(dataset, self.db_path)
        self.table_names = [t for t in dataset.tables if t not in self.skipped]
        self._n = 0

    def close(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def run(self, code: str, language: str = "python", validate: bool = True) -> SandboxResult:
        """Execute ``code``. For SQL, the statement is validated as SELECT-only.
        For Python, the final answer must be assigned to ``result``."""
        if language not in ("python", "sql"):
            return SandboxResult(False, error_type="ValueError", error=f"unknown language {language!r}")
        if validate:
            try:
                if language == "sql":
                    code = validate_sql(code)
                else:
                    validate_python(code)
            except UnsafeCode as e:
                return SandboxResult(False, error_type="UnsafeCode", error=str(e))
            except SyntaxError as e:
                return SandboxResult(False, error_type="SyntaxError", error=str(e))
        self._n += 1
        run_dir = self.workdir / f"run{self._n}"
        run_dir.mkdir()
        (run_dir / "code.txt").write_text(code, encoding="utf-8")
        cfg = {"db": str(self.db_path), "code": str(run_dir / "code.txt"), "out": str(run_dir / "out.json"),
               "language": language, "timeout": self.timeout, "memory_mb": self.memory_mb,
               "max_rows": self.max_rows}
        (run_dir / "cfg.json").write_text(json.dumps(cfg))
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(run_dir), "TMPDIR": str(run_dir),
               "MPLCONFIGDIR": str(run_dir), "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "MALLOC_ARENA_MAX": "2"}
        t0 = time.time()
        proc = subprocess.Popen(
            [sys.executable, "-I", sandbox_runtime.__file__, str(run_dir / "cfg.json")],
            cwd=run_dir, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True)
        try:
            _, stderr = proc.communicate(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            _kill(proc)
            return SandboxResult(False, error_type="Timeout", timed_out=True, elapsed=time.time() - t0,
                                 error=f"execution exceeded {self.timeout:g}s and was killed")
        elapsed = time.time() - t0
        out_file = run_dir / "out.json"
        if not out_file.exists():
            err = (stderr or b"").decode("utf-8", "replace").strip().splitlines()
            msg = err[-1] if err else f"process exited with code {proc.returncode}"
            if proc.returncode and proc.returncode < 0:
                msg = f"process was killed by signal {-proc.returncode} (likely a resource limit): {msg}"
            return SandboxResult(False, error_type="ProcessError", error=msg[:1000], elapsed=elapsed)
        out = json.loads(out_file.read_text())
        if not out.get("ok"):
            return SandboxResult(False, stdout=out.get("stdout", ""), error_type=out.get("error_type"),
                                 error=out.get("error"), line=out.get("line"), elapsed=elapsed)
        frame = pd.DataFrame(out["rows"], columns=out["columns"])
        return SandboxResult(True, frame, out["total_rows"], out["truncated"], out.get("stdout", ""), elapsed=elapsed)


def _kill(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, AttributeError):
        proc.kill()
    try:
        proc.communicate(timeout=5)
    except Exception:
        pass
