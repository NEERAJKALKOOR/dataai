import pytest

from analyst_agent.cli import main
from conftest import sample_files


@pytest.mark.parametrize("path", sample_files(), ids=lambda p: p.name)
def test_cli_on_every_sample(path, tmp_path):
    assert main(["analyze", str(path), "--llm", "mock", "--out", str(tmp_path), "--quiet"]) == 0
    assert (tmp_path / "report.md").stat().st_size > 0
    assert list((tmp_path / "charts").glob("*.png"))
