# Attribution

This project is a composition of well-known open source ideas. No source code was copied verbatim
from the projects below; their designs informed the prompts and sandbox layout. Each project keeps
its own licence.

| Project | Licence | What informed this code |
|---|---|---|
| [PandasAI](https://github.com/sinaptik-ai/pandas-ai) | MIT (core) | Pattern of asking an LLM for pandas code, executing it in a restricted environment, and feeding errors back for a retry (`agent.py`, `sandbox.py`). |
| [Vanna](https://github.com/vanna-ai/vanna) | MIT | Schema plus documentation as prompt context for SQL generation (`prompts.py`). |
| [LIDA (Microsoft)](https://github.com/microsoft/lida) | MIT | Summary, goal, code, chart pipeline and the chart spec idea (`charts.py`, `agent.py`). |
| [ydata-profiling](https://github.com/ydataai/ydata-profiling) | MIT | Which column statistics and alerts are worth reporting (`profiler.py`, FEAT-002). |
| [DuckDB](https://duckdb.org) | MIT | Read-only connection, `enable_external_access=false` and `lock_configuration` used to isolate queries. |
| Tukey 1.5 x IQR fences | n/a | Outlier rule in the mock analyst. |

Runtime dependencies: pandas, numpy, DuckDB, matplotlib, requests, pyarrow, openpyxl, charset-normalizer
(all permissive licences).

## Sandbox limits

The sandbox (`sandbox.py`, `sandbox_runtime.py`) uses static checks, a subprocess with rlimits and a timeout,
a read-only locked DuckDB, and runtime blocks on sockets and process creation. It protects against an LLM
making mistakes or being steered by hostile data. It is not a hardened jail against a determined attacker;
run the agent in a container if you analyse untrusted files with a real LLM.
