#!/usr/bin/env python
"""Load and profile every file in sample_data/ (optionally filtered by substring), printing text profiles."""
import glob
import json
import sys
import time
import traceback
from pathlib import Path

from analyst_agent.loaders import load
from analyst_agent.profiler import profile

root = Path(__file__).resolve().parents[1] / "sample_data"
flt = sys.argv[1] if len(sys.argv) > 1 else None
for f in sorted(glob.glob(str(root / "*"))):
    if flt and flt not in f:
        continue
    t = time.time()
    try:
        ds = load(f)
        p = profile(ds)
        json.dumps(p.to_dict())
        print(f"=== {Path(f).name} {time.time() - t:.2f}s")
        if flt:
            print(p.to_text())
    except Exception as e:
        traceback.print_exc()
        print("FAIL", f, e)
