"""Command line interface: ``analyst-agent analyze|ask|profile|web``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__

PROVIDERS = ["mock", "openai", "anthropic", "ollama", "auto"]


def _add_llm_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--llm", default=None, choices=PROVIDERS, help="LLM provider (default: $ANALYST_LLM, else auto)")
    p.add_argument("--model", default=None, help="model name (default: $ANALYST_MODEL or provider default)")


def _build_llm(args):
    from .llm import get_llm
    return get_llm(args.llm, args.model)


def _progress(stage: str, msg: str) -> None:
    print(f"[{stage}] {msg}", file=sys.stderr)


def _ask_user(question: str, options: list, default: str):
    opts = f" ({'/'.join(options)})" if options else ""
    try:
        ans = input(f"? {question}{opts} [{default}]: ").strip()
    except EOFError:
        return None
    return ans or None


def _run(args, goal: str | None, max_steps: int) -> int:
    from .agent import Agent
    try:
        agent = Agent(llm=_build_llm(args), clarify=_ask_user if getattr(args, "interactive", False) else None,
                      max_steps=max_steps, max_retries=args.max_retries, timeout=args.timeout,
                      progress=None if args.quiet else _progress)
        res = agent.analyze(args.file, goal=goal, out_dir=args.out)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - a CLI should print a message, not a traceback
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(res.to_dict(), default=str))
    else:
        for s in res.steps:
            mark = "ok" if s.status == "ok" else "FAILED"
            print(f"- [{mark}] {s.title} (confidence {s.confidence})")
            if s.status == "ok" and s.explanation.get("summary"):
                print(f"    {s.explanation['summary']}")
        for w in res.warnings:
            print(f"warning: {w}")
        print(f"report: {res.report_path}\nhtml:   {res.html_path}\ncharts: {len(res.chart_paths)} in {Path(res.out_dir) / 'charts'}")
    return 0


def _profile(args) -> int:
    from .loaders import load
    from .profiler import profile
    try:
        prof = profile(load(args.file))
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(json.dumps(prof.to_dict(), default=str, indent=2) if args.json else prof.to_text())
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="analyst-agent", description="Data analyst agent")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("file")
        _add_llm_args(p)
        p.add_argument("--out", default=None, help="output directory (default ./analyst_output/<name>)")
        p.add_argument("--max-retries", type=int, default=4)
        p.add_argument("--timeout", type=float, default=30.0, help="seconds per sandboxed run")
        p.add_argument("--json", action="store_true", help="print the full result as JSON")
        p.add_argument("--quiet", action="store_true", help="no progress on stderr")

    a = sub.add_parser("analyze", help="full analysis and report")
    common(a)
    a.add_argument("--goal", default=None)
    a.add_argument("--max-steps", type=int, default=6)
    a.add_argument("--interactive", action="store_true", help="ask clarifying questions on the terminal")
    k = sub.add_parser("ask", help="answer one question about a file")
    common(k)
    k.add_argument("question")
    k.add_argument("--interactive", action="store_true")
    p = sub.add_parser("profile", help="profile only, no LLM")
    p.add_argument("file")
    p.add_argument("--json", action="store_true")
    w = sub.add_parser("web", help="start the upload web UI")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8000)
    _add_llm_args(w)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "analyze":
        return _run(args, args.goal, args.max_steps)
    if args.cmd == "ask":
        return _run(args, args.question, 2)
    if args.cmd == "profile":
        return _profile(args)
    from .web import serve
    serve(args.host, args.port, llm=args.llm, model=args.model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
