import analyst_agent, pandas, duckdb


def test_imports():
    assert analyst_agent.__version__
    assert duckdb.connect().execute("select 1").fetchone() == (1,)
    assert pandas.DataFrame({"a": [1]}).shape == (1, 1)
