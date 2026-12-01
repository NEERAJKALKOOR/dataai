"""Matplotlib PNG charts from a result DataFrame and a chart spec."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KINDS = ("line", "bar", "barh", "hist", "scatter", "heatmap", "box")
MAX_BARS = 25


def _short(v, n: int = 28) -> str:
    s = str(v)
    return s if len(s) <= n else s[: n - 1] + "..."


def _numeric_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def normalize_spec(df: pd.DataFrame, spec: dict | None) -> dict:
    """Repair a chart spec so it only refers to real columns; pick sensible defaults."""
    spec = dict(spec) if isinstance(spec, dict) else {}
    cols = [str(c) for c in df.columns]
    nums = [c for c in _numeric_cols(df)]
    kind = spec.get("kind") if spec.get("kind") in KINDS else None
    x = spec.get("x") if spec.get("x") in cols else None
    y = spec.get("y")
    ys = [y] if isinstance(y, str) else list(y) if isinstance(y, (list, tuple)) else []
    ys = [c for c in ys if c in cols]
    if x is None:
        nonnum = [c for c in cols if c not in nums]
        x = nonnum[0] if nonnum else (cols[0] if cols else None)
    if not ys:
        ys = [c for c in nums if c != x][:1] or ([c for c in nums][:1])
    if kind is None:
        kind = "bar" if ys else "hist"
    if kind == "heatmap" and len(ys) < 2:
        kind = "bar"
    spec.update(kind=kind, x=x, y=ys)
    return spec


def render_chart(df: pd.DataFrame, spec: dict | None, path: str | Path, fallback_title: str = "") -> Path | None:
    """Draw ``df`` per ``spec`` into ``path``. Returns the path, or None if nothing can be drawn."""
    if df is None or df.empty or df.shape[1] == 0:
        return None
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    spec = normalize_spec(df, spec)
    kind, x, ys = spec["kind"], spec["x"], spec["y"]
    if not ys and kind != "hist":
        return None
    title = spec.get("title") or fallback_title or "Result"
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=110)
    try:
        if kind == "heatmap":
            m = df[ys].apply(pd.to_numeric, errors="coerce")
            labels = [_short(v, 18) for v in (df[x] if x else m.index)]
            im = ax.imshow(m.to_numpy(dtype=float), cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
            ax.set_xticks(range(len(ys)), [_short(c, 14) for c in ys], rotation=45, ha="right")
            ax.set_yticks(range(len(labels)), labels)
            fig.colorbar(im, ax=ax, shrink=0.8)
            if len(ys) <= 10:
                for i in range(m.shape[0]):
                    for j in range(m.shape[1]):
                        v = m.iat[i, j]
                        if pd.notna(v):
                            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
        elif kind == "hist":
            col = ys[0] if ys else x
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            if vals.empty:
                return None
            ax.hist(vals, bins=min(30, max(5, int(np.sqrt(len(vals))))), color="#4C78A8", edgecolor="white")
            ax.set_xlabel(spec.get("xlabel") or col)
            ax.set_ylabel(spec.get("ylabel") or "count")
        elif kind == "box":
            data = [pd.to_numeric(df[c], errors="coerce").dropna() for c in ys]
            ax.boxplot(data, tick_labels=[_short(c, 14) for c in ys]) if _has_tick_labels() else ax.boxplot(
                data, labels=[_short(c, 14) for c in ys])
        elif kind == "scatter":
            xs = pd.to_numeric(df[x], errors="coerce")
            ax.scatter(xs, pd.to_numeric(df[ys[0]], errors="coerce"), s=12, alpha=0.6, color="#4C78A8")
            ax.set_xlabel(spec.get("xlabel") or x)
            ax.set_ylabel(spec.get("ylabel") or ys[0])
        else:
            d = df.head(MAX_BARS) if kind in ("bar", "barh") else df
            labels = [_short(v) for v in d[x]] if x else list(range(len(d)))
            pos = np.arange(len(d))
            width = 0.8 / len(ys)
            for i, c in enumerate(ys):
                vals = pd.to_numeric(d[c], errors="coerce")
                off = pos + (i - (len(ys) - 1) / 2) * width
                if kind == "line":
                    ax.plot(pos, vals, marker="o" if len(d) <= 60 else None, label=c, linewidth=1.8)
                elif kind == "barh":
                    ax.barh(off, vals, height=width, label=c, color=None if len(ys) > 1 else "#4C78A8")
                else:
                    ax.bar(off, vals, width=width, label=c, color=None if len(ys) > 1 else "#4C78A8")
            step = max(1, len(d) // 12)
            if kind == "barh":
                ax.set_yticks(pos, labels)
                ax.invert_yaxis()
                ax.set_xlabel(spec.get("xlabel") or ", ".join(ys))
                ax.set_ylabel(spec.get("ylabel") or (x or ""))
            else:
                ax.set_xticks(pos[::step], labels[::step], rotation=45 if max(map(len, labels or [""])) > 6 else 0,
                              ha="right" if max(map(len, labels or [""])) > 6 else "center")
                ax.set_xlabel(spec.get("xlabel") or (x or ""))
                ax.set_ylabel(spec.get("ylabel") or ", ".join(ys))
            if len(ys) > 1:
                ax.legend(fontsize=8)
            ax.grid(axis="x" if kind == "barh" else "y", alpha=0.3)
        ax.set_title(_short(title, 90))
        fig.tight_layout()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        return path
    finally:
        plt.close(fig)


def _has_tick_labels() -> bool:
    from packaging.version import Version
    return Version(matplotlib.__version__) >= Version("3.9")


def overview_chart(tables: dict[str, int], path: str | Path) -> Path:
    """Always-available fallback: row count per table."""
    df = pd.DataFrame({"table": list(tables) or ["(no tables)"], "rows": list(tables.values()) or [0]})
    out = render_chart(df, {"kind": "bar", "x": "table", "y": "rows", "title": "Rows per table",
                            "xlabel": "table", "ylabel": "rows"}, path)
    return out  # type: ignore[return-value]
