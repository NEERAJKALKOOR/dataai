import importlib.util
import json
import sys
from pathlib import Path

import pytest

from analyst_agent.agent import Agent
from analyst_agent.loaders import load
from analyst_agent.profiler import profile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_edge_cases", ROOT / "scripts" / "make_edge_cases.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["make_edge_cases"] = mod
spec.loader.exec_module(mod)

UNREADABLE = {"fake.xlsx"}


@pytest.fixture(scope="module")
def edge(tmp_path_factory):
    d = tmp_path_factory.mktemp("edge")
    mod.make(d)
    return d


def names():
    import tempfile
    return sorted(p.name for p in mod.make(Path(tempfile.mkdtemp())))


@pytest.mark.parametrize("name", names())
def test_agent_survives(edge, tmp_path, name):
    agent = Agent(llm="mock")
    if name in UNREADABLE:
        with pytest.raises(Exception):
            agent.analyze(edge / name, out_dir=tmp_path)
        return
    res = agent.analyze(edge / name, out_dir=tmp_path)
    assert Path(res.report_path).stat().st_size > 0
    assert all(s.status == "ok" for s in res.steps), [(s.title, s.notes) for s in res.steps if s.status != "ok"]
    json.dumps(res.to_dict(), default=str)


def cols(edge, name):
    t = profile(load(edge / name)).to_dict()["tables"][0]
    return {c["name"]: c for c in t["columns"]}


def test_leading_zero_ids_stay_text(edge):
    ds = load(edge / "leading_zero_ids.csv")
    assert ds.tables["leading_zero_ids"]["zip"].iloc[0] == "00001"


def test_european_decimal_comma_detected(edge):
    c = cols(edge, "european_decimals.csv")["price"]
    assert c["logical_type"] == "numeric_text" and c["pattern"]["style"] == "decimal_comma"


def test_epoch_detected(edge):
    assert cols(edge, "epoch_ts.csv")["ts"]["epoch_unit"] == "s"
    assert cols(edge, "epoch_ms.csv")["created_ms"]["epoch_unit"] == "ms"


def test_duplicate_headers_made_unique(edge):
    assert len(cols(edge, "dup_names.csv")) == 5


def test_wide_file_loads_all_columns(edge):
    assert len(cols(edge, "wide_500.csv")) == 500


def test_quoted_newlines_one_row_each(edge):
    ds = load(edge / "quoted_newlines.csv")
    assert len(ds.tables["quoted_newlines"]) == 3


def test_empty_file_warns(edge):
    prof = profile(load(edge / "empty.csv"))
    assert prof.warnings


def test_unicode_headers_kept(edge):
    assert "名前" in cols(edge, "unicode_headers.csv")
