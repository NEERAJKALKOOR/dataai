"""Minimal upload web UI on the standard library. ``analyst-agent web`` then open http://127.0.0.1:8000.

Uploads are stored under a per-run random id; only files inside that run's output directory are served.
The server binds to localhost by default and has no authentication, so do not expose it publicly.
"""
from __future__ import annotations

import html
import re
import secrets
import tempfile
import threading
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MAX_UPLOAD = 200 * 1024 * 1024
_RUN_ID = re.compile(r"^[0-9a-f]{16}$")
_TYPES = {".html": "text/html; charset=utf-8", ".md": "text/markdown; charset=utf-8", ".png": "image/png",
          ".json": "application/json"}

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Data analyst agent</title>
<style>body{{font-family:sans-serif;max-width:640px;margin:2em auto}}label{{display:block;margin:1em 0}}</style></head>
<body><h1>Data analyst agent</h1>{msg}
<form method="post" action="/analyze" enctype="multipart/form-data">
<label>Data file (csv, tsv, xlsx, json, jsonl, parquet, sqlite, duckdb)<br><input type="file" name="file" required></label>
<label>Goal (optional)<br><input type="text" name="goal" size="60" placeholder="e.g. which region sells most?"></label>
<button type="submit">Analyze</button></form></body></html>"""


def parse_multipart(content_type: str, body: bytes) -> dict[str, tuple[str | None, bytes]]:
    """Return {field: (filename or None, bytes)} from a multipart/form-data body."""
    msg = BytesParser(policy=email_policy).parsebytes(b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body)
    out = {}
    for part in msg.iter_parts() if msg.is_multipart() else []:
        name = part.get_param("name", header="content-disposition")
        if name:
            out[str(name)] = (part.get_filename(), part.get_payload(decode=True) or b"")
    return out


def make_server(host: str = "127.0.0.1", port: int = 8000, llm: str | None = None, model: str | None = None,
                work_dir: str | Path | None = None) -> ThreadingHTTPServer:
    from .agent import Agent
    from .llm import get_llm

    work = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="analyst_web_"))
    work.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()  # one analysis at a time keeps memory use predictable

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep test and CLI output quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str = "text/html; charset=utf-8") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _page(self, msg: str = "", code: int = 200) -> None:
            self._send(code, PAGE.format(msg=msg).encode())

        def do_GET(self):  # noqa: N802
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self._page()
            parts = path.strip("/").split("/")
            if len(parts) >= 3 and parts[0] == "runs" and _RUN_ID.match(parts[1]):
                rel = Path(*parts[2:])
                if ".." in rel.parts or rel.is_absolute():
                    return self._send(404, b"not found", "text/plain")
                f = (work / parts[1] / "out" / rel).resolve()
                if (work / parts[1] / "out").resolve() in f.parents and f.is_file() and f.suffix in _TYPES:
                    return self._send(200, f.read_bytes(), _TYPES[f.suffix])
            self._send(404, b"not found", "text/plain")

        def do_POST(self):  # noqa: N802
            if self.path.split("?")[0] != "/analyze":
                return self._send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                n = -1
            if n <= 0 or n > MAX_UPLOAD:
                return self._page("<p><b>Upload missing or too large.</b></p>", 400)
            try:
                form = parse_multipart(self.headers.get("Content-Type", ""), self.rfile.read(n))
            except Exception:  # noqa: BLE001
                return self._page("<p><b>Could not read the upload.</b></p>", 400)
            fname, data = form.get("file", (None, b""))
            if not fname:
                return self._page("<p><b>Choose a file.</b></p>", 400)
            run = secrets.token_hex(8)
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(fname.replace("\\", "/")).name).lstrip(".") or "upload"
            d = work / run
            (d / "in").mkdir(parents=True)
            src = d / "in" / safe
            src.write_bytes(data)
            goal = form.get("goal", (None, b""))[1].decode("utf-8", "replace").strip()[:500] or None
            try:
                with lock:
                    res = Agent(llm=get_llm(llm, model)).analyze(src, goal=goal, out_dir=d / "out")
            except Exception as e:  # noqa: BLE001
                return self._page(f"<p><b>Analysis failed:</b> {html.escape(type(e).__name__)}: {html.escape(str(e))}</p>", 422)
            base = f"/runs/{run}/"
            charts = "".join(f'<img src="{base}charts/{html.escape(Path(c).name)}" style="max-width:100%">'
                             for c in res.chart_paths)
            body = (f'<p>Done: {len(res.steps)} analyses, confidence {res.confidence}. '
                    f'<a href="{base}report.html">Full report</a> | <a href="{base}report.md">Markdown</a> | '
                    f'<a href="{base}analysis.json">JSON</a></p>{charts}')
            self._page(body)

    return ThreadingHTTPServer((host, port), Handler)


def serve(host: str = "127.0.0.1", port: int = 8000, llm: str | None = None, model: str | None = None) -> None:
    srv = make_server(host, port, llm, model)
    print(f"Serving on http://{host}:{srv.server_address[1]}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
