# Data Analyst Agent

An agent that takes a data file (CSV, TSV, Excel, JSON, JSONL, Parquet, SQLite, DuckDB), profiles it without any
LLM, infers a data dictionary, writes and runs SQL or pandas code in a sandbox (with automatic retries on errors),
draws charts, explains each chart, and writes a report with confidence scores and stated assumptions.
It runs fully offline with a built-in mock analyst, or with OpenAI, Anthropic or Ollama.

## Install

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .          # adds the `analyst-agent` command
```

Python 3.10 or newer (developed on 3.11).

## Run

```bash
analyst-agent analyze sample_data/sales.csv --llm mock                       # offline, no keys
analyst-agent analyze data.xlsx --goal "which region is growing fastest?" --llm openai
analyst-agent analyze data.csv --interactive                                  # asks clarifying questions
analyst-agent ask data.csv "top 5 customers by revenue?"                      # one focused question
analyst-agent profile data.csv [--json]                                       # profile only, no LLM
analyst-agent web --port 8000                                                 # upload UI
scripts/run_all_samples.sh                                                    # CLI over every sample file
```

Output goes to `./analyst_output/<name>/` (override with `--out`): `report.md`, `report.html`, `analysis.json`
and `charts/*.png`. Other flags: `--model`, `--max-steps`, `--max-retries`, `--timeout`, `--json`, `--quiet`.
Exit codes: 0 success, 1 unexpected error, 2 bad input (missing or unreadable file).

Python API:

```python
from analyst_agent.agent import Agent
res = Agent(llm="mock").analyze("sample_data/sales.csv", goal="which region sells most?")
print(res.report_path, res.chart_paths, res.confidence)
```

## Using a real LLM provider

Pick the provider with `--llm` or `ANALYST_LLM`. With neither, `auto` uses Anthropic if `ANTHROPIC_API_KEY` is
set, else OpenAI if `OPENAI_API_KEY` or `OPENAI_BASE_URL` is set, else the offline mock.

**OpenAI** (or any OpenAI-compatible server such as vLLM, LM Studio, OpenRouter):
```bash
export OPENAI_API_KEY=sk-...
export ANALYST_MODEL=gpt-4o-mini          # optional, this is the default
# export OPENAI_BASE_URL=https://your-host/v1   # only for compatible servers
analyst-agent analyze data.csv --llm openai
```

**Anthropic**:
```bash
export ANTHROPIC_API_KEY=sk-ant-...
export ANALYST_MODEL=claude-3-5-haiku-latest   # optional, default
analyst-agent analyze data.csv --llm anthropic
```

**Ollama** (local, free):
```bash
ollama pull llama3.1 && ollama serve
analyst-agent analyze data.csv --llm ollama --model llama3.1
# remote Ollama: export OLLAMA_BASE_URL=http://host:11434/v1
```

Tips: small local models often return malformed JSON or broken code. The agent retries (default 4 times, feeding
the error back), and on the last retry falls back to the built-in template analyst, flagging the step. Check the
flags and confidence in the report. Only column names, types, statistics and a few sample values are sent to the
LLM, never the full file; use `--llm mock` or Ollama if even that is too much.

| Variable | Meaning |
|---|---|
| `ANALYST_LLM` | default provider: mock, openai, anthropic, ollama, auto |
| `ANALYST_MODEL` | default model name |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | OpenAI or compatible server |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL` | Anthropic |
| `OLLAMA_BASE_URL` | default `http://localhost:11434/v1` |

## Safety model

Generated code runs in a subprocess with a timeout and resource limits, after static checks. Data is exposed
through a read-only, locked DuckDB (no external file access) and a pandas copy. Sockets and process creation are
blocked at runtime. This stops accidents and hostile text inside data from steering the model into damage. It is
not a hardened jail: run the agent in a container when analysing untrusted files with a real LLM. The web UI has
no authentication and binds to 127.0.0.1 by default; uploads go to a temp directory, file names are sanitised, and
only files inside a run's own output folder are served.

## Limitations

- Charts use matplotlib's default font, so CJK and other non-Latin characters in labels render as empty boxes.
- Files over the large-file threshold are analysed on a random sample; the report says so and lowers confidence.
- The offline mock analyst uses fixed templates (trend, top categories, distribution, correlation, outliers,
  quality, breakdown). It handles free-text goals only by choosing among those.
- Values `inf`/`nan` written as text keep the column as text. Epoch timestamps are flagged in the profile but are
  not converted automatically.
- Real provider clients are tested only against mocked HTTP responses, not live APIs.
- The web UI analyses one upload at a time and blocks while it runs.

## Project layout

```
src/analyst_agent/
  loaders.py      encoding/delimiter sniffing, CSV/TSV/Excel/JSON/JSONL/Parquet/SQLite/DuckDB, large-file sampling
  profiler.py     per-column statistics, warnings, no LLM
  patterns.py     date, number, currency, boolean, ID pattern detection
  dictionary.py   data dictionary (LLM descriptions with offline fallback)
  llm/            base, mock, openai_compat (OpenAI/Ollama), anthropic
  prompts.py      prompt builders
  sandbox.py, sandbox_runtime.py   isolated SQL/pandas execution
  agent.py        plan, clarify, code, run, fix-and-retry, explain
  charts.py, report.py             PNG charts, report.md/html/json
  cli.py, web.py                   command line and upload UI
scripts/          make_sample_data.py, run_samples.py, run_all_samples.sh, make_edge_cases.py, make_matrix.py
sample_data/      27 generated datasets;  tests/  pytest suite;  docs/  architecture, attribution, test results
```

Tests: `.venv/bin/python -m pytest -q` (all use the mock LLM; several minutes). Results: `docs/TEST_RESULTS.md`.
