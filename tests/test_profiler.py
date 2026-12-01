import json
import time

import pandas as pd
import pytest

from analyst_agent import patterns
from analyst_agent.loaders import Dataset, load
from analyst_agent.profiler import is_cryptic_name, profile
from conftest import sample_files

FILES = sample_files()


def prof(sample_dir, fname):
    return profile(load(sample_dir / fname))


def col(p, table, name):
    return p.column(table, name)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_every_sample_profiles(path):
    p = profile(load(path))
    d = p.to_dict()
    json.dumps(d)  # strictly JSON serializable (no numpy types)
    text = p.to_text()
    assert isinstance(text, str) and path.stem in text or p.tables
    for t in p.tables:
        for c in t["columns"]:
            assert c["logical_type"] and 0 <= c["null_rate"] <= 1


def test_big_csv_under_30_seconds(sample_dir):
    t = time.time()
    p = profile(load(sample_dir / "big_1m.csv"))
    assert time.time() - t < 30
    assert p.tables[0]["rows"] == 1_000_000 and p.tables[0]["sampled"]


def test_text_rendering_is_compact(sample_dir):
    text = prof(sample_dir, "sales.csv").to_text()
    assert len(text) < 4000 and "order_date" in text and "%Y-%m-%d" in text


def test_dates_iso_and_dayfirst_and_monthfirst(sample_dir):
    assert col(prof(sample_dir, "sales.csv"), "sales", "order_date")["pattern"]["primary_format"] == "%Y-%m-%d"
    de = col(prof(sample_dir, "semicolon_eu.csv"), "semicolon_eu", "Datum")["pattern"]
    assert de["primary_format"] == "%d.%m.%Y" or de["day_first"] is True
    hr = col(prof(sample_dir, "hr.tsv"), "hr", "hire_date")["pattern"]
    assert hr["day_first"] is False and hr["primary_format"] == "%m/%d/%Y"


def test_date_ambiguous_and_mixed(sample_dir):
    p = prof(sample_dir, "messy_dates.csv")
    amb = col(p, "messy_dates", "ambiguous")
    assert amb["logical_type"] == "date_text" and amb["pattern"]["ambiguous_day_month"]
    mixed = col(p, "messy_dates", "when")["pattern"]
    assert mixed["mixed_formats"] and len(mixed["formats"]) >= 4
    codes = {w["code"] for w in p.table("messy_dates")["warnings"]}
    assert {"ambiguous_dates", "mixed_date_formats"} <= codes


def test_yyyymmdd_integer_dates(sample_dir):
    c = col(prof(sample_dir, "cryptic.csv"), "cryptic", "X_DT_02")
    assert c["logical_type"] == "date_text" and c["pattern"]["primary_format"] == "%Y%m%d"


def test_iso_timestamps_with_timezone(sample_dir):
    assert col(prof(sample_dir, "events.jsonl"), "events", "ts")["logical_type"] == "date_text"


def test_currency_percent_and_text_numbers(sample_dir):
    p = prof(sample_dir, "finance.csv")
    amt = col(p, "finance", "amount")
    assert amt["logical_type"] == "currency" and amt["pattern"]["symbol"] == "$"
    assert amt["pattern"]["min"] < 0  # parentheses are negative
    assert col(p, "finance", "fee")["logical_type"] == "currency"
    assert col(p, "finance", "rate")["logical_type"] == "percentage"
    eu = col(prof(sample_dir, "semicolon_eu.csv"), "semicolon_eu", "Betrag")
    assert eu["logical_type"] == "numeric_text" and eu["pattern"]["style"] == "decimal_comma"
    m = prof(sample_dir, "mixed_types.csv")
    assert col(m, "mixed_types", "amount_text")["pattern"]["style"] == "thousands_comma"


def test_mixed_types_and_zip_codes(sample_dir):
    m = prof(sample_dir, "mixed_types.csv")
    assert col(m, "mixed_types", "reading")["logical_type"] == "mixed"
    assert col(m, "mixed_types", "zip")["logical_type"] == "id"
    assert "mixed_types" in {w["code"] for w in m.table("mixed_types")["warnings"]}


def test_boolean_text_ids_emails_phone(sample_dir):
    s = prof(sample_dir, "sales.csv")
    assert col(s, "sales", "returned")["logical_type"] == "boolean_text"
    assert col(s, "sales", "order_id")["logical_type"] == "id"
    assert col(s, "sales", "customer_email")["logical_type"] == "email"
    hr = prof(sample_dir, "hr.tsv")
    assert col(hr, "hr", "employee_id")["logical_type"] == "id"
    assert col(hr, "hr", "phone")["logical_type"] == "phone"
    assert col(prof(sample_dir, "cryptic.csv"), "cryptic", "FLG")["logical_type"] == "boolean_text"


def test_categorical_free_text_numeric(sample_dir):
    sv = prof(sample_dir, "survey.csv")
    assert col(sv, "survey", "comment")["logical_type"] == "free_text"
    assert col(sv, "survey", "age_group")["logical_type"] == "categorical"
    price = col(prof(sample_dir, "junk_header.csv"), "junk_header", "price")
    assert price["logical_type"] == "float" and price["mean"] is not None and "std" in price


def test_cryptic_names(sample_dir):
    p = prof(sample_dir, "cryptic.csv")
    codes = {w["code"] for w in p.table("cryptic")["warnings"]}
    assert "cryptic_names" in codes
    for n in ["c1", "X_AMT_01", "v7"]:
        assert is_cryptic_name(n)
    for n in ["order_id", "customer_email", "price", "name.1", "age"]:
        assert not is_cryptic_name(n)


def test_dataset_level_warnings(sample_dir):
    assert "duplicate_column_names" in {w["code"] for w in prof(sample_dir, "dup_columns.csv").table("dup_columns")["warnings"]}
    nul = {w["code"] for w in prof(sample_dir, "all_null.csv").table("all_null")["warnings"]}
    assert {"empty_columns", "duplicate_rows"} <= nul
    assert "no_rows" in {w["code"] for w in prof(sample_dir, "empty_header_only.csv").table("empty_header_only")["warnings"]}
    assert "single_row" in {w["code"] for w in prof(sample_dir, "single_row.csv").table("single_row")["warnings"]}
    assert "no_columns" in {w["code"] for w in prof(sample_dir, "zero_bytes.csv").table("zero_bytes")["warnings"]}


def test_unnamed_and_constant_and_duplicates(tmp_path):
    p = tmp_path / "u.csv"
    p.write_text(",a,k\n1,x,c\n1,y,c\n2,z,c\n2,z,c\n")
    pr = profile(load(p))
    codes = {w["code"] for w in pr.table("u")["warnings"]}
    assert {"unnamed_columns", "constant_columns", "duplicate_rows"} <= codes


def test_foreign_keys_in_profile(sample_dir):
    p = prof(sample_dir, "shop.sqlite")
    assert len(p.foreign_keys) == 3 and "FK orders(customer_id) -> customers(customer_id)" in p.to_text()
    assert col(p, "orders", "order_id")["logical_type"] == "id"


def test_numeric_stats(sample_dir):
    c = col(prof(sample_dir, "medical.csv"), "medical", "age")
    assert 18 <= c["min"] <= c["median"] <= c["max"] <= 89 and c["std"] > 0 and c["top_values"]
    assert col(prof(sample_dir, "medical.csv"), "medical", "length_of_stay")["null_rate"] > 0


def test_excel_native_types_and_datetimes(sample_dir):
    p = prof(sample_dir, "company.duckdb")
    assert col(p, "emp", "hired")["logical_type"] == "datetime"
    x = prof(sample_dir, "multisheet.xlsx")
    assert col(x, "HR", "is_remote")["logical_type"] == "boolean"


def test_direct_dataframe_with_weird_cells():
    df = pd.DataFrame({"a": [1, "x", 2.5, None], "b": [None] * 4, "c": [pd.Timestamp("2024-01-01")] * 4,
                       "d": [[1], [2], [3], [4]]})
    p = profile(Dataset("d", "mem", "memory", {"d": df}))
    json.dumps(p.to_dict())
    assert col(p, "d", "b")["logical_type"] == "empty"


@pytest.mark.parametrize("vals,expected_fmt,day_first", [
    (["25/12/2020", "01/02/2020", "13/03/2021"], "%d/%m/%Y", True),
    (["12/25/2020", "01/02/2020", "03/13/2021"], "%m/%d/%Y", False),
    (["2020-01-02 10:00", "2020-01-03 11:30"], "%Y-%m-%d %H:%M", None),
    (["Jan 5, 2020", "Feb 6, 2020"], "%b %d, %Y", None),
])
def test_date_patterns_unit(vals, expected_fmt, day_first):
    r = patterns.detect_dates(pd.Series(vals))
    assert r and r["primary_format"] == expected_fmt and r["day_first"] is day_first


def test_non_dates_not_detected():
    assert patterns.detect_dates(pd.Series(["abc", "def", "12/13/14/15"])) is None
    assert patterns.classify_text(pd.Series(["hello world", "foo bar", "baz"]), "x") is None
