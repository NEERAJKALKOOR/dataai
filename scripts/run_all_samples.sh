#!/usr/bin/env bash
# Run the CLI (mock LLM) over every file in sample_data/ and print PASS/FAIL per file.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OUT=${OUT:-analyst_output}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/mpl}
fail=0
for f in sample_data/*; do
  name=$(basename "$f")
  if "$PY" -m analyst_agent.cli analyze "$f" --llm mock --out "$OUT/$name" --quiet >/dev/null 2>"$OUT.err" \
     && [ -s "$OUT/$name/report.md" ] && ls "$OUT/$name"/charts/*.png >/dev/null 2>&1; then
    echo "PASS $name"
  else
    echo "FAIL $name"; head -5 "$OUT.err"; fail=1
  fi
done
rm -f "$OUT.err"
exit $fail
