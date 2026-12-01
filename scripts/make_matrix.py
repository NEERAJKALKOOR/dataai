"""Run the mock agent over sample_data/ and generated edge cases; print a markdown per-dataset matrix.

    python scripts/make_matrix.py > matrix.md
"""
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyst_agent.agent import Agent  # noqa: E402
import make_edge_cases  # noqa: E402


def row(agent, f, out):
    t = time.time()
    try:
        r = agent.analyze(f, out_dir=out / f.name)
        ok = sum(s.status == "ok" for s in r.steps)
        retries = sum(s.retries for s in r.steps)
        tables = len(r.profile.tables) if r.profile else 0
        return (f"| {f.name} | PASS | {tables} | {ok}/{len(r.steps)} | {retries} | {len(r.chart_paths)} "
                f"| {r.confidence} | {time.time() - t:.1f} |")
    except Exception as e:  # noqa: BLE001
        msg = str(e).splitlines()[0][:60].replace("|", "/") if str(e) else type(e).__name__
        return f"| {f.name} | CLEAN ERROR ({type(e).__name__}: {msg}) | - | - | - | - | - | {time.time() - t:.1f} |"


def main():
    agent = Agent(llm="mock")
    out = Path(tempfile.mkdtemp())
    head = ("| dataset | result | tables | steps ok | retries | charts | confidence | seconds |\n"
            "|---|---|---|---|---|---|---|---|")
    print("### sample_data\n\n" + head)
    for f in sorted((ROOT / "sample_data").iterdir()):
        print(row(agent, f, out), flush=True)
    print("\n### generated edge cases (scripts/make_edge_cases.py)\n\n" + head)
    for f in make_edge_cases.make(Path(tempfile.mkdtemp())):
        print(row(agent, f, out), flush=True)


if __name__ == "__main__":
    main()
