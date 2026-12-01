# Architecture

Pipeline in `Agent.analyze`:

1. **Load** (`loaders.py`): sniff the file kind by content, detect encoding (BOM, UTF-16, charset-normalizer),
   delimiter and junk header rows. Produces a `Dataset` of named pandas tables. Excel sheets, SQLite and DuckDB
   tables become one table each. Files over the size threshold are loaded through DuckDB and sampled.
   Plain numeric strings are converted; zero-padded IDs and decimal-comma numbers stay text and are flagged by the profiler.
2. **Profile** (`profiler.py`, `patterns.py`): no LLM. Types, null rates, uniqueness, ranges, date formats,
   currency and percent strings, IDs, epoch timestamps, quality warnings, foreign-key candidates.
3. **Dictionary** (`dictionary.py`): the LLM adds descriptions and units; a rule-based fallback keeps it working
   offline. Only a compact profile is sent to the model.
4. **Plan** (`agent.py`): the LLM returns a JSON plan of up to `max_steps` analyses plus clarifying questions.
   Questions go to the `clarify` callback; with no answer the default is used and recorded as an assumption.
5. **Code, run, retry**: for each step the LLM writes SQL or pandas. `Sandbox` runs it in a subprocess. On error,
   the traceback is fed back, up to `max_retries` times. The last retry uses the template analyst.
6. **Chart and explain**: `charts.py` renders a PNG from the result and a chart spec. The LLM explains it; the
   confidence score is reduced by retries, empty results, sampling and null-heavy columns.
7. **Report** (`report.py`): `report.md`, `report.html`, `analysis.json`.

Provider layer (`llm/`): one `LLM.chat(messages, json_mode)` interface. `MockLLM` is deterministic and offline.
`OpenAICompatLLM` serves OpenAI and Ollama. `AnthropicLLM` calls the Messages API. All use `requests`.

Sandbox (`sandbox.py`): static checks, subprocess with rlimits and timeout, DuckDB opened read-only with
`enable_external_access=false` and a locked configuration, runtime blocks on sockets and process creation.

Interfaces: `cli.py` (argparse, console script `analyst-agent`) and `web.py` (standard library `http.server`,
multipart parsed with the `email` package, no extra dependency).
