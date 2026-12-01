import json
import sqlite3

import pandas as pd
import pytest

from analyst_agent.loaders import detect_encoding, load, sniff_layout
from conftest import sample_files

FILES = sample_files()


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_every_sample_loads(path):
    ds = load(path)
    assert ds.tables, "at least one table"
    assert ds.name and ds.kind
    json.dumps(ds.to_dict(), default=str)
    for name, df in ds.tables.items():
        assert isinstance(df, pd.DataFrame)
        assert ds.row_counts[name] >= len(df)


def test_missing_file_and_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        load(tmp_path / "nope.csv")
    with pytest.raises(ValueError):
        load(tmp_path)


def test_encodings(sample_dir):
    assert load(sample_dir / "utf8_bom.csv").metadata["encoding"] == "utf-8-sig"
    assert load(sample_dir / "utf16_customers.txt").metadata["encoding"].startswith("utf-16")
    lat = load(sample_dir / "latin1_customers.csv")
    assert lat.metadata["encoding"] not in ("utf-8", "utf-8-sig")
    text = " ".join(lat.tables["latin1_customers"]["nom"].dropna().unique())
    assert "François" in text and "Zoë" in text
    # BOM must not leak into the first column name
    assert load(sample_dir / "utf8_bom.csv").tables["utf8_bom"].columns[0] == "client_id"


def test_detect_encoding_unit():
    assert detect_encoding("héllo".encode("utf-8")) == "utf-8"
    assert detect_encoding("a,b\n1,2\n".encode("utf-16")) == "utf-16"
    assert detect_encoding("caf\xe9 cr\xe8me".encode("latin-1")) != "utf-8"


@pytest.mark.parametrize("name,delim", [("semicolon_eu.csv", ";"), ("hr.tsv", "\t"), ("sales.csv", ","), ("utf16_customers.txt", ",")])
def test_delimiters(sample_dir, name, delim):
    ds = load(sample_dir / name)
    assert ds.metadata["delimiter"] == delim
    assert len(next(iter(ds.tables.values())).columns) > 2


def test_pipe_delimiter(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("a|b|c\n1|2|3\n4|5|6\n")
    ds = load(p)
    assert ds.metadata["delimiter"] == "|"
    assert list(ds.tables["x"].columns) == ["a", "b", "c"]


def test_junk_header_skipped(sample_dir):
    ds = load(sample_dir / "junk_header.csv")
    assert ds.metadata["skipped_lines"] == 3
    assert list(ds.tables["junk_header"].columns) == ["sku", "stock", "price"]
    assert len(ds.tables["junk_header"]) == 60


def test_leading_zeros_and_numbers(tmp_path):
    p = tmp_path / "z.csv"
    p.write_text("zip,n,f\n01234,1,1.5\n00501,2,2.5\n")
    df = load(p).tables["z"]
    assert df["zip"].tolist() == ["01234", "00501"]
    assert pd.api.types.is_integer_dtype(df["n"]) and pd.api.types.is_float_dtype(df["f"])


def test_duplicate_columns_reported(sample_dir):
    ds = load(sample_dir / "dup_columns.csv")
    assert ds.metadata["duplicate_columns"] == ["name", "score"]


def test_excel_all_sheets(sample_dir):
    ds = load(sample_dir / "multisheet.xlsx")
    assert set(ds.tables) == {"Sales", "HR", "ReadMe"}


def test_json_nested_flatten_and_jsonl(sample_dir):
    df = load(sample_dir / "nested.json").tables["nested"]
    assert "user_address_city" in df.columns and "user_name" in df.columns
    ds = load(sample_dir / "api_response.json")
    assert "results" in ds.tables and len(ds.tables["results"]) == 10
    ev = load(sample_dir / "events.jsonl")
    assert ev.kind == "jsonl" and "props_page" in ev.tables["events"].columns and len(ev.tables["events"]) == 300


def test_jsonl_with_json_extension_and_bad_lines(tmp_path):
    p = tmp_path / "x.json"
    p.write_text('{"a": 1}\n{"a": 2}\nnot json\n')
    ds = load(p)
    assert len(ds.tables["x"]) == 2 and ds.warnings


def test_parquet(sample_dir):
    assert len(load(sample_dir / "sales.parquet").tables["sales"]) == 400


def test_sqlite_schema_and_fks(sample_dir):
    ds = load(sample_dir / "shop.sqlite")
    assert {"customers", "products", "orders", "order_items"} <= set(ds.tables)
    assert ds.row_counts["orders"] == 400
    fks = {(f["table"], f["ref_table"]) for f in ds.foreign_keys}
    assert ("orders", "customers") in fks and ("order_items", "orders") in fks and ("order_items", "products") in fks
    assert ds.schema["order_totals"]["is_view"]
    assert any(c["pk"] for c in ds.schema["orders"]["columns"])


def test_sqlite_opened_read_only(sample_dir):
    before = (sample_dir / "shop.sqlite").stat().st_mtime_ns
    load(sample_dir / "shop.sqlite")
    assert (sample_dir / "shop.sqlite").stat().st_mtime_ns == before


def test_sqlite_without_extension(tmp_path):
    p = tmp_path / "data.bin"
    con = sqlite3.connect(p)
    con.execute("create table t(a int)")
    con.execute("insert into t values (1)")
    con.commit()
    con.close()
    assert load(p).kind == "sqlite"


def test_duckdb_file(sample_dir):
    ds = load(sample_dir / "company.duckdb")
    assert ds.kind == "duckdb" and set(ds.tables) == {"dept", "emp"}
    assert ds.foreign_keys and ds.foreign_keys[0]["ref_table"] == "dept"


def test_large_csv_uses_duckdb_sample(sample_dir):
    ds = load(sample_dir / "big_1m.csv")
    assert ds.row_counts["big_1m"] == 1_000_000
    assert ds.metadata["sampled"] and len(ds.tables["big_1m"]) <= 200_000


def test_large_threshold_param(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("a,b\n" + "\n".join(f"{i},{i * 2}" for i in range(1000)))
    ds = load(p, max_bytes=100)
    assert ds.row_counts["t"] == 1000 and ds.metadata["sampled"]


def test_empty_shapes(sample_dir):
    assert load(sample_dir / "zero_bytes.csv").row_counts["zero_bytes"] == 0
    assert list(load(sample_dir / "empty_header_only.csv").tables["empty_header_only"].columns) == ["a", "b", "c"]
    assert len(load(sample_dir / "single_row.csv").tables["single_row"]) == 1


def test_sniff_layout_unit():
    assert sniff_layout("a;b;c\n1;2;3\n")[0] == ";"
    d, skip = sniff_layout("title line\n\na,b\n1,2\n3,4\n")
    assert d == "," and skip == 2
