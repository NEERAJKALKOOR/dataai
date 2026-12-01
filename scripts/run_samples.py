"""Run the agent (mock LLM by default) on every file in sample_data/ and print a one-line summary each.

    python scripts/run_samples.py [--llm mock] [--out analyst_output] [files...]
"""
import argparse
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyst_agent.agent import Agent  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--llm", default="mock")
    ap.add_argument("--goal", default=None)
    ap.add_argument("--out", default=str(ROOT / "analyst_output"))
    a = ap.parse_args()
    files = [Path(f) for f in a.files] or sorted((ROOT / "sample_data").iterdir())
    agent, bad = Agent(llm=a.llm), 0
    for f in files:
        t = time.time()
        try:
            r = agent.analyze(f, goal=a.goal, out_dir=Path(a.out) / f.name)
            st = " ".join(f"{s.kind[:5]}:{s.status[:2]}:{s.retries}:{s.confidence}" for s in r.steps)
            bad += any(s.status != "ok" for s in r.steps)
            print(f"{f.name:28s} charts={len(r.chart_paths)} {time.time() - t:4.1f}s {st}")
        except Exception:  # noqa: BLE001
            bad += 1
            print("CRASH", f)
            traceback.print_exc()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
