import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "sample_data"


def _generate():
    spec = importlib.util.spec_from_file_location("make_sample_data", ROOT / "scripts" / "make_sample_data.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_sample_data"] = mod
    spec.loader.exec_module(mod)
    mod.main(SAMPLE)


def sample_files():
    if not SAMPLE.exists() or len(list(SAMPLE.iterdir())) < 20:
        _generate()
    return sorted(SAMPLE.iterdir())


@pytest.fixture(scope="session")
def sample_dir():
    sample_files()
    return SAMPLE
