#!/bin/bash
set -euo pipefail

ROOT=/workspace/full-factorial
CODE=/workspace/lof-cache-code-ed31e5c
PY=/opt/research-venv/bin/python
BATCH="$ROOT/overnight-$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "$BATCH"
echo "$BATCH" > "$ROOT/latest-overnight.txt"

finish() {
    rc=$?
    printf 'exit_code=%s\n' "$rc" > "$BATCH/completion.txt"
}
trap finish EXIT
exec > "$BATCH/queue.log" 2>&1

VEHICLE=$(cat "$ROOT/latest-vehicle-claim.txt")
echo "Waiting for Vehicle Claim: $VEHICLE"

while ! test -f "$VEHICLE/completion.txt"; do
    if ! tmux has-session -t full-vehicle-claim 2>/dev/null; then
        echo "Vehicle Claim has no active session or completion marker. Inspect before resuming."
        exit 1
    fi
    sleep 30
done

grep -qx 'exit_code=0' "$VEHICLE/completion.txt" || {
    echo "Vehicle Claim failed. Queue stopped."
    exit 1
}

"$PY" - "$VEHICLE" <<'PY'
import sys
from pathlib import Path
import pandas as pd

files = list((Path(sys.argv[1]) / "results").glob("*/runs.csv"))
assert len(files) == 1, "Expected one Vehicle Claim run directory"
data = pd.read_csv(files[0])
assert len(data) == 1800 and data.status.eq("success").all(), "Vehicle Claim incomplete"
assert not data.duplicated(["filename", "exp_id", "seed"]).any(), "Duplicate runs"
PY

exec 9>/workspace/research-experiment.lock
flock -n 9 || {
    echo "Another experiment is running. Queue stopped."
    exit 75
}

cd "$CODE"

for DATASET in 01_creditcard.csv 04_bank_account.csv; do
    NAME="${DATASET%.csv}"
    DIR="$BATCH/$NAME"
    mkdir -p "$DIR"

    "$PY" - "$DATASET" "$DIR/config.json" <<'PY'
import json, sys
from pathlib import Path
from scripts.generate_factorial_config import build_config

dataset, output = sys.argv[1:]
config = build_config(
    json.loads(Path("configs/factorial_revision_design.json").read_text())
)
config["datasets"] = {dataset: config["datasets"][dataset]}
config["baseline_ids"] = {dataset: config["baseline_ids"][dataset]}
config["benchmark_options"]["anomaly_cache_path"] = (
    "/workspace/score-cache/full-factorial/" + Path(dataset).stem
)
Path(output).write_text(json.dumps(config, indent=2))
PY

    echo "Starting $DATASET at $(date -u)"
    /usr/bin/time -v -o "$DIR/resources.txt" \
        "$PY" -u scripts/revision_experiments.py "$DIR/config.json" \
        --data-root /workspace/data/parquet \
        --data-format parquet \
        --output-dir "$DIR/results" \
        > "$DIR/run.log" 2>&1

    echo "Completed $DATASET at $(date -u)"
done

echo "All three datasets completed."
