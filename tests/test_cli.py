import json

from analyst_agent.cli import main


def run(capsys, *argv):
    code = main(list(argv))
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def test_analyze_writes_report_and_charts(sample_dir, tmp_path, capsys):
    code, out, _ = run(capsys, "analyze", str(sample_dir / "sales.csv"), "--llm", "mock", "--out", str(tmp_path), "--quiet")
    assert code == 0 and "report:" in out
    assert (tmp_path / "report.md").stat().st_size > 0
    assert list((tmp_path / "charts").glob("*.png"))


def test_analyze_json_and_goal(sample_dir, tmp_path, capsys):
    code, out, _ = run(capsys, "analyze", str(sample_dir / "sales.csv"), "--llm", "mock", "--out", str(tmp_path),
                       "--goal", "which region sells most?", "--json", "--quiet")
    d = json.loads(out)
    assert code == 0 and d["goal"] == "which region sells most?" and d["steps"]


def test_ask(sample_dir, tmp_path, capsys):
    code, out, _ = run(capsys, "ask", str(sample_dir / "sales.csv"), "top products?", "--llm", "mock",
                       "--out", str(tmp_path), "--quiet")
    assert code == 0 and "[ok]" in out


def test_profile_only(sample_dir, capsys):
    code, out, _ = run(capsys, "profile", str(sample_dir / "sales.csv"))
    assert code == 0 and "TABLE" in out
    code, out, _ = run(capsys, "profile", str(sample_dir / "sales.csv"), "--json")
    assert json.loads(out)["tables"]


def test_missing_file_exit_code(tmp_path, capsys):
    code, _, err = run(capsys, "analyze", str(tmp_path / "nope.csv"), "--llm", "mock", "--quiet")
    assert code == 2 and "no such file" in err


def test_unknown_provider_rejected(sample_dir, capsys):
    import pytest
    with pytest.raises(SystemExit):
        main(["analyze", str(sample_dir / "sales.csv"), "--llm", "bogus"])


def test_interactive_prompts(sample_dir, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *_: "")
    code, _, _ = run(capsys, "analyze", str(sample_dir / "messy_dates.csv"), "--llm", "mock", "--out", str(tmp_path),
                     "--interactive", "--quiet")
    assert code == 0
