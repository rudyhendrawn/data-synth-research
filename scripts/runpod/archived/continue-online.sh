#!/bin/bash
set -euo pipefail

ROOT=/workspace/full-factorial
CODE=/workspace/lof-cache-code-ed31e5c
PY=/opt/research-venv/bin/python

PREVIOUS=$(cat "$ROOT/latest-overnight.txt")
RUN="$ROOT/online-payment-$(date -u +%Y%m%d_%H%M%S)"

mkdir -p "$RUN"
printf '%s\n' "$RUN" > "$ROOT/latest-online-payment.txt"

finish() {
    rc=$?
    printf 'exit_code=%s\n' "$rc" > "$RUN/completion.txt"
}
trap finish EXIT
exec > "$RUN/queue.log" 2>&1

echo "Waiting for previous queue: $PREVIOUS"

while ! test -f "$PREVIOUS/completion.txt"; do
    if ! tmux has-session -t full-through-bank 2>/dev/null; then
        echo "Previous queue stopped without a completion marker."
        exit 1
    fi
    sleep 30
done

grep -qx 'exit_code=0' "$PREVIOUS/completion.txt" || {
    echo "Previous queue failed; Online Payment will not start."
    exit 1
}

"$PY" - "$PREVIOUS" <<'PY'
import sys
from pathlib import Path
import pandas as pd

files = list(
    (Path(sys.argv[1]) / "04_bank_account" / "results").glob("*/runs.csv")
)
assert len(files) == 1, "Expected one Bank Account run directory"

data = pd.read_csv(files[0])
assert len(data) == 1800, "Bank Account is incomplete"
assert data.status.eq("success").all(), "Bank Account has failed runs"
assert not data.duplicated(["filename", "exp_id", "seed"]).any()
print("Verified: 1800 successful Bank Account runs.")
PY

exec 9>/workspace/research-experiment.lock
flock -w 60 9 || {
    echo "Another experiment holds the execution lock."
    exit 75
}

cd "$CODE"

"$PY" - "$RUN/config.json" <<'PY'
import json
import sys
from pathlib import Path
from scripts.generate_factorial_config import build_config

config = build_config(
    json.loads(Path("configs/factorial_revision_design.json").read_text())
)
dataset = "05_online_payment.csv"
config["datasets"] = {dataset: config["datasets"][dataset]}
config["baseline_ids"] = {dataset: config["baseline_ids"][dataset]}
config["benchmark_options"]["anomaly_cache_path"] = (
    "/workspace/score-cache/full-factorial/05_online_payment"
)

assert len(config["datasets"][dataset]) * len(config["seeds"]) == 1800
Path(sys.argv[1]).write_text(json.dumps(config, indent=2))
PY

printf '%s\n' ed31e5cdc27ae8556ff32f9da4bd6a5398dcfc0b \
    > "$RUN/code-commit.txt"

echo "Starting Online Payment at $(date -u)"

/usr/bin/time -v -o "$RUN/resources.txt" \
    "$PY" -u scripts/revision_experiments.py "$RUN/config.json" \
    --data-root /workspace/data/parquet \
    --data-format parquet \
    --output-dir "$RUN/results" \
    > "$RUN/run.log" 2>&1

echo "Online Payment completed at $(date -u)"
