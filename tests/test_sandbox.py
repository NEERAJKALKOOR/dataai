import pytest

from analyst_agent.loaders import load
from analyst_agent.sandbox import Sandbox, UnsafeCode, validate_python, validate_sql


@pytest.fixture(scope="module")
def sb(sample_dir):
    with Sandbox(load(sample_dir / "sales.csv"), timeout=5, memory_mb=2048) as s:
        yield s


@pytest.mark.parametrize("sql", [
    "DROP TABLE sales", "DELETE FROM sales", "UPDATE sales SET quantity=0", "INSERT INTO sales VALUES (1)",
    "ATTACH 'x.db' AS x", "COPY sales TO 'x.csv'", "SELECT 1; DROP TABLE sales", "CREATE TABLE t AS SELECT 1",
    "PRAGMA database_list", "SELECT * FROM read_csv('/etc/passwd')", "SELECT * FROM '/etc/passwd'",
    "INSTALL httpfs", "SELECT 1 /* x */; DELETE FROM sales", "SET threads=1", "",
])
def test_validate_sql_rejects(sql):
    with pytest.raises(UnsafeCode):
        validate_sql(sql)


@pytest.mark.parametrize("sql", [
    "SELECT * FROM sales", "WITH a AS (SELECT 1 x) SELECT * FROM a;", "select 'drop table' as s",
    'SELECT "update" FROM t', "SELECT replace(region, 'a', 'b') FROM sales -- drop", "FROM sales SELECT region",
])
def test_validate_sql_accepts(sql):
    validate_sql(sql)


@pytest.mark.parametrize("code", [
    "import os", "import socket", "from subprocess import run", "open('x','w')", "eval('1')",
    "pd.read_csv('/etc/passwd')", "df.to_csv('x.csv')", "().__class__.__bases__", "__import__('os')",
])
def test_validate_python_rejects(code):
    with pytest.raises(UnsafeCode):
        validate_python(code)


def test_sql_runs(sb):
    r = sb.run("SELECT region, count(*) AS n FROM sales GROUP BY 1 ORDER BY 1", "sql")
    assert r.ok and list(r.frame.columns) == ["region", "n"] and r.frame["n"].sum() == 500


def test_python_runs_and_helpers(sb):
    r = sb.run("df = load('sales')\nresult = to_num(pd.Series(['$1,200.50', '(3)', '5%'])).to_frame('v')")
    assert r.ok and r.frame["v"].tolist() == [1200.5, -3.0, 5.0]


def test_destructive_sql_blocked_via_runner(sb):
    for s in ("DROP TABLE sales", "DELETE FROM sales", "ATTACH 'a.db'", "COPY sales TO 'x.csv'"):
        r = sb.run(s, "sql")
        assert not r.ok and r.error_type == "UnsafeCode"


def test_db_is_read_only_even_with_raw_connection(sb):
    r = sb.run("con.execute('CREATE TABLE x(a INT)')")
    assert not r.ok
    r = sb.run("con.execute('DROP TABLE sales')")
    assert not r.ok
    assert sb.run("SELECT count(*) AS n FROM sales", "sql").frame["n"][0] == 500


def test_file_access_via_duckdb_disabled(sb):
    assert not sb.run("con.execute(\"COPY sales TO 'x.csv'\")").ok
    assert not sb.run("con.execute(\"SELECT * FROM read_csv('/etc/passwd')\").fetchall()").ok


def test_network_blocked_at_runtime(sb):
    r = sb.run("import socket\nsocket.create_connection(('1.1.1.1', 80), timeout=2)", validate=False)
    assert not r.ok and "network access is disabled" in r.error
    r = sb.run("import socket\nsocket.socket()", validate=False)
    assert not r.ok and "network access is disabled" in r.error
    assert sb.run("import socket").error_type == "UnsafeCode"


def test_process_spawn_blocked(sb):
    r = sb.run("import os\nos.system('echo hi')", validate=False)
    assert not r.ok and "disabled" in r.error


def test_timeout_kills(sb):
    r = sb.run("while True:\n    pass")
    assert not r.ok and r.timed_out and r.error_type == "Timeout"
    assert sb.run("result = 1").ok  # sandbox still usable


def test_memory_limit():
    with Sandbox(load_small(), timeout=10, memory_mb=1200) as s:
        r = s.run("x = np.ones(3 * 10**8)\nresult = 1")
        assert not r.ok


def load_small():
    import pandas as pd
    from analyst_agent.loaders import Dataset
    return Dataset("t", "t", "test", {"t": pd.DataFrame({"a": [1, 2]})})


def test_row_limit(sb):
    r = sb.run("result = pd.DataFrame({'a': range(5000)})")
    assert r.ok and len(r.frame) == 1000 and r.truncated and r.total_rows == 5000


def test_errors_reported_with_line(sb):
    r = sb.run("x = 1\nresult = 1 / 0")
    assert not r.ok and r.error_type == "ZeroDivisionError" and r.line == 2
    assert "result" in sb.run("x = 1").error


def test_odd_tables(sample_dir):
    for f in ("mixed_types.csv", "multisheet.xlsx", "empty_header_only.csv", "zero_bytes.csv", "nested.json"):
        ds = load(sample_dir / f)
        with Sandbox(ds, timeout=10) as s:
            for t in s.table_names:
                assert s.run(f"result = load({t!r})").ok, (f, t)
