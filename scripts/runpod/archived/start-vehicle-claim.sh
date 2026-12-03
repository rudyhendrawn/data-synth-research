#!/bin/bash
set -euo pipefail
RUN="$(cd "$(dirname "$0")" && pwd)"
finish() {
    rc=$?
    printf 'exit_code=%s\n' "$rc" > "$RUN/completion.txt"
}
trap finish EXIT
exec 9>/workspace/research-experiment.lock
flock -n 9 || exit 75
cd /workspace/lof-cache-code-ed31e5c
/usr/bin/time -v -o "$RUN/resources.txt" \
  /opt/research-venv/bin/python -u scripts/revision_experiments.py \
  /workspace/full-factorial/vehicle-claim-config.json \
  --data-root /workspace/data/parquet --data-format parquet \
  --output-dir "$RUN/results" > "$RUN/run.log" 2>&1
