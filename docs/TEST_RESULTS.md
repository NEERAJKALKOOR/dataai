# Test results

Environment: Python 3.11, pandas 3.1.2, DuckDB 2.0.1, mock LLM only (no API keys). Real provider clients are
covered by mocked HTTP tests, not live calls.

## pytest, three consecutive full runs (`.venv/bin/python -m pytest -q`)

```
run 1: 273 passed in 248.31s (0:04:08)
run 2: 273 passed in 247.52s (0:04:07)
run 3: 273 passed in 250.07s (0:04:10)
```

Test files: smoke, loaders, profiler, sandbox, agent, llm and dictionary (earlier stages), plus `test_cli.py`,
`test_web.py`, `test_edge_cases.py` (one test per generated edge case) and `test_e2e_datasets.py` (CLI over every
sample file). Raw output is in `logs/pytest_run1..3.txt`.

## Bug-hunt rounds

- Round 1: CLI over all 27 samples and 31 generated edge cases (wide 500 columns, duplicate headers, ragged rows,
  quoted newlines, all-text, unicode headers, leading-zero IDs, epoch seconds and milliseconds, decimal commas,
  empty and whitespace-only files, SQL keyword and injection-like headers, NUL bytes, bad JSON, fake xlsx, binary).
  No crashes. Findings: epoch timestamps were typed as plain integers (fixed: the profiler now flags them with
  `epoch_unit`); unreadable files such as a fake `.xlsx` exit 2 with a one-line message (intended).
- Round 2: my first attempt to convert decimal-comma strings in the loader broke an existing profiler test, which
  already reports them as `numeric_text` with style `decimal_comma`. I reverted it and kept the profiler behaviour.
- Round 3: full suite three times in a row, plus `scripts/run_all_samples.sh` and the matrix below, all clean.
- Matplotlib warned about CJK glyphs missing in the default font; the warning is filtered in `pyproject.toml` and
  listed under limitations.

## `scripts/run_all_samples.sh`

```
PASS all_null.csv
PASS api_response.json
PASS big_1m.csv
PASS company.duckdb
PASS cryptic.csv
PASS dup_columns.csv
PASS empty_header_only.csv
PASS events.jsonl
PASS finance.csv
PASS hr.tsv
PASS junk_header.csv
PASS latin1_customers.csv
PASS medical.csv
PASS messy_dates.csv
PASS mixed_types.csv
PASS multisheet.xlsx
PASS nested.json
PASS sales.csv
PASS sales.parquet
PASS semicolon_eu.csv
PASS sensors.csv
PASS shop.sqlite
PASS single_row.csv
PASS survey.csv
PASS utf16_customers.txt
PASS utf8_bom.csv
PASS zero_bytes.csv
```

## Per-dataset matrix (mock LLM, `scripts/make_matrix.py`)

### sample_data

| dataset | result | tables | steps ok | retries | charts | confidence | seconds |
|---|---|---|---|---|---|---|---|
| all_null.csv | PASS | 1 | 1/1 | 0 | 2 | 0.9 | 0.6 |
| api_response.json | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.6 |
| big_1m.csv | PASS | 1 | 6/6 | 0 | 7 | 0.82 | 6.2 |
| company.duckdb | PASS | 2 | 6/6 | 0 | 7 | 0.9 | 3.4 |
| cryptic.csv | PASS | 1 | 6/6 | 0 | 7 | 0.88 | 3.4 |
| dup_columns.csv | PASS | 1 | 4/4 | 0 | 5 | 0.9 | 2.2 |
| empty_header_only.csv | PASS | 1 | 1/1 | 0 | 2 | 0.9 | 0.6 |
| events.jsonl | PASS | 1 | 4/4 | 0 | 5 | 0.9 | 2.4 |
| finance.csv | PASS | 1 | 5/5 | 0 | 6 | 0.9 | 2.9 |
| hr.tsv | PASS | 1 | 6/6 | 0 | 7 | 0.9 | 3.4 |
| junk_header.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.7 |
| latin1_customers.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.8 |
| medical.csv | PASS | 1 | 6/6 | 0 | 7 | 0.9 | 3.4 |
| messy_dates.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.7 |
| mixed_types.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.8 |
| multisheet.xlsx | PASS | 3 | 6/6 | 0 | 7 | 0.9 | 3.6 |
| nested.json | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.7 |
| sales.csv | PASS | 1 | 6/6 | 0 | 7 | 0.9 | 3.4 |
| sales.parquet | PASS | 1 | 6/6 | 0 | 7 | 0.9 | 3.5 |
| semicolon_eu.csv | PASS | 1 | 4/4 | 0 | 5 | 0.9 | 2.3 |
| sensors.csv | PASS | 1 | 6/6 | 0 | 7 | 0.9 | 3.4 |
| shop.sqlite | PASS | 5 | 6/6 | 0 | 7 | 0.9 | 3.5 |
| single_row.csv | PASS | 1 | 3/3 | 0 | 4 | 0.8 | 1.6 |
| survey.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.7 |
| utf16_customers.txt | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.7 |
| utf8_bom.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.7 |
| zero_bytes.csv | PASS | 1 | 1/1 | 0 | 1 | 0.3 | 0.5 |

### generated edge cases (scripts/make_edge_cases.py)

| dataset | result | tables | steps ok | retries | charts | confidence | seconds |
|---|---|---|---|---|---|---|---|
| all_text.csv | PASS | 1 | 2/2 | 0 | 3 | 0.9 | 1.1 |
| bad_json.json | PASS | 1 | 1/1 | 0 | 2 | 0.9 | 0.6 |
| binary.bin | PASS | 1 | 1/1 | 0 | 2 | 0.9 | 0.6 |
| blank_header_names.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.7 |
| bom_utf16.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.6 |
| bool_mixed.csv | PASS | 1 | 2/2 | 0 | 3 | 0.9 | 1.1 |
| constant.csv | PASS | 1 | 1/1 | 0 | 2 | 0.9 | 0.6 |
| crlf_cr_only.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.6 |
| deep_nested.json | PASS | 1 | 2/2 | 0 | 3 | 0.9 | 1.1 |
| dup_names.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.7 |
| empty.csv | PASS | 1 | 1/1 | 0 | 1 | 0.3 | 0.5 |
| empty_array.json | PASS | 1 | 1/1 | 0 | 2 | 0.9 | 0.6 |
| epoch_ms.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.7 |
| epoch_ts.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.6 |
| european_decimals.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.6 |
| fake.xlsx | CLEAN ERROR (ValueError: Excel file format cannot be determined, you must specify an ) | - | - | - | - | - | 0.0 |
| header_only.csv | PASS | 1 | 1/1 | 0 | 2 | 0.9 | 0.6 |
| huge_numbers.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.7 |
| injection_names.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.7 |
| leading_zero_ids.csv | PASS | 1 | 2/2 | 0 | 3 | 0.9 | 1.2 |
| negative_inf_nan.csv | PASS | 1 | 1/1 | 0 | 2 | 0.9 | 0.6 |
/projects/sandbox/data-analyst-agent/src/analyst_agent/charts.py:121: UserWarning: Glyph 0 () missing from font(s) DejaVu Sans.
  fig.tight_layout()
| null_bytes.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.6 |
| quoted_newlines.csv | PASS | 1 | 2/2 | 0 | 3 | 0.9 | 1.1 |
| ragged.csv | PASS | 1 | 3/3 | 0 | 4 | 0.83 | 1.6 |
| scalar.json | PASS | 1 | 2/2 | 0 | 3 | 0.9 | 1.1 |
| single_column.csv | PASS | 1 | 2/2 | 0 | 3 | 0.9 | 1.1 |
| sql_keyword_cols.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.7 |
| trailing_commas.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.7 |
/projects/sandbox/data-analyst-agent/src/analyst_agent/charts.py:121: UserWarning: Glyph 12454 (\N{KATAKANA LETTER U}) missing from font(s) DejaVu Sans.
  fig.tight_layout()
/projects/sandbox/data-analyst-agent/src/analyst_agent/charts.py:121: UserWarning: Glyph 12452 (\N{KATAKANA LETTER I}) missing from font(s) DejaVu Sans.
  fig.tight_layout()
/projects/sandbox/data-analyst-agent/src/analyst_agent/charts.py:121: UserWarning: Glyph 12450 (\N{KATAKANA LETTER A}) missing from font(s) DejaVu Sans.
  fig.tight_layout()
/projects/sandbox/data-analyst-agent/src/analyst_agent/charts.py:121: UserWarning: Glyph 21517 (\N{CJK UNIFIED IDEOGRAPH-540D}) missing from font(s) DejaVu Sans.
  fig.tight_layout()
/projects/sandbox/data-analyst-agent/src/analyst_agent/charts.py:121: UserWarning: Glyph 21069 (\N{CJK UNIFIED IDEOGRAPH-524D}) missing from font(s) DejaVu Sans.
  fig.tight_layout()
/projects/sandbox/data-analyst-agent/src/analyst_agent/charts.py:121: UserWarning: Glyph 21517 (\N{CJK UNIFIED IDEOGRAPH-540D}) missing from font(s) DejaVu Sans.
  fig.tight_layout()
/projects/sandbox/data-analyst-agent/src/analyst_agent/charts.py:121: UserWarning: Glyph 21069 (\N{CJK UNIFIED IDEOGRAPH-524D}) missing from font(s) DejaVu Sans.
  fig.tight_layout()
| unicode_headers.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 1.6 |
| whitespace_only.csv | PASS | 1 | 1/1 | 0 | 1 | 0.3 | 0.5 |
| wide_500.csv | PASS | 1 | 3/3 | 0 | 4 | 0.9 | 3.2 |

