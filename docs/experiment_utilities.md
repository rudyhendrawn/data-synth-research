# Experiment utilities and operations guide

## Scope and safety

These utilities support the five-way factorial development experiments. They do not create, stop or terminate Pods. Setting up SSH and transferring datasets remain manual. Monitoring commands are read-only; launching a runner or queue starts paid computation on the active Pod. Do not run duplicate queues. Use an exact code commit and retain the original configuration, input checksums, logs and results.

The manual production queues currently deployed use code snapshot `/workspace/lof-cache-code-ed31e5c`, with environment `/opt/research-venv`, data `/workspace/data/parquet`, and outputs under `/workspace/full-factorial`. Do not replace that code or environment while jobs are active. A new repository commit containing utilities does not mean the running experiment used that commit.

## Utility inventory

| Repository utility | Purpose |
|---|---|
| `scripts/experiment_status.py` | Progress for four datasets and optional compact CPU/RAM process display; standard Python only |
| `scripts/runpod_manager.py` | Pod setup, dependency handling, preflight, bounded pilots, managed pilot resume, status and verified download |
| `scripts/generate_factorial_config.py` | Generate full development or bounded pilot JSON without executing training |
| `scripts/revision_experiments.py` | Run a specified experiment matrix; atomic per-run checkpoints; optional locked final evaluation |
| `scripts/convert_datasets_parquet.py` | Separate CSV-to-Parquet conversion and verification; see the Parquet guide |
| `scripts/runpod/archived/continue-to-bank.sh` | Archived manual queue: wait for Vehicle Claim, then Credit Card and Bank Account |
| `scripts/runpod/archived/continue-online.sh` | Archived manual queue: wait for the earlier queue, verify Bank Account, then Online Payment |
| `scripts/runpod/archived/start-vehicle-claim.sh` | Normalised copy of the manual per-run Vehicle Claim worker |

The two continuation scripts were retrieved from the Pod. They are historical operational scripts, not general-purpose launchers: they contain fixed snapshot paths, session names, marker names and counts of 1,800. The Vehicle Claim worker has equivalent behaviour to the deployed worker but is normalised. Preserve generated scripts and configs in each actual run folder as the authoritative record. The former ad-hoc resource-pilot commands are documented in `docs/factorial_pilot.md`; the manager generates their workers. Do not rerun archived scripts merely to update them.

## Monitoring all four datasets

On the Pod, using a checkout with this utility:

```bash
python3 /path/to/checkout/scripts/experiment_status.py
python3 /path/to/checkout/scripts/experiment_status.py --processes
python3 /path/to/checkout/scripts/experiment_status.py --processes --watch 15
```

To retain the previous short command, copy only this standalone monitoring utility from the Mac:

```bash
ssh runpod-research 'if test -f /workspace/experiment_status.py; then cp /workspace/experiment_status.py "/workspace/experiment_status.backup-$(date -u +%Y%m%d_%H%M%S).py"; fi'
scp scripts/experiment_status.py runpod-research:/workspace/experiment_status.py
ssh runpod-research 'python3 /workspace/experiment_status.py --processes'
```

No experiment code or worker is modified by this copy. In a Pod terminal:

```bash
python3 /workspace/experiment_status.py --processes --watch 15
```

Ctrl+C stops the monitor only. `--root /path/to/output-root` overrides the default `/workspace/full-factorial`. The script follows:

- `latest-vehicle-claim.txt` for Vehicle Claim;
- `latest-overnight.txt` plus `01_creditcard` or `04_bank_account`;
- `latest-online-payment.txt` for Online Payment.

Expected counts come from the dataset configuration where available; 1,800 is the fallback for the current design. Missing markers display “Not started”; that is not evidence a dataset has never run elsewhere. Multiple checkpoint folders and duplicate experiment/seed keys are flagged rather than silently aggregated. This utility does not merge resumed production folders. Percentages refer to successful rows, not elapsed-time completion. “Checkpoint available” is not proof that training is still active; check the process table and queue logs. A finished child dataset in the overnight batch may have no individual completion marker until the parent queue finishes.

CPU from `ps` is a lifetime average; 100% corresponds to approximately one core, not the whole Pod. RAM is process RSS, not GPU memory or total host memory. The process display filters Python runners and excludes the `time` and `timeout` wrappers.

## Queue and log inspection

Run these inside the Pod:

```bash
tmux ls
RUN=$(cat /workspace/full-factorial/latest-vehicle-claim.txt)
tail -30 "$RUN/run.log"
cat "$RUN/completion.txt"

BATCH=$(cat /workspace/full-factorial/latest-overnight.txt)
tail -30 "$BATCH/queue.log"
tail -30 "$BATCH/01_creditcard/run.log"
tail -30 "$BATCH/04_bank_account/run.log"

ONLINE=$(cat /workspace/full-factorial/latest-online-payment.txt)
tail -30 "$ONLINE/queue.log"
tail -30 "$ONLINE/run.log"
```

A log may not exist until its dataset starts. `exit_code=0` indicates worker success, but still verify expected unique run keys, sensitivity checkpoints, provenance and no failed rows. A missing completion marker may mean running or interrupted; an empty exit code is invalid. Do not rewrite a failed or empty marker to zero without independently establishing success.

For historical queue startup, see the archived scripts and the original run folders. To attach to an existing session:

```bash
tmux attach -t full-through-bank
tmux attach -t full-online-payment
```

Ctrl+B followed by D detaches without stopping training. Session presence alone does not prove active training; an interactive shell can remain after its job ends.

## Configuration and scientific scope

```bash
python3 scripts/generate_factorial_config.py > /tmp/factorial-full.json
python3 scripts/generate_factorial_config.py --pilot smoke > /tmp/factorial-smoke.json
```

These commands generate configuration only. Full development has 360 combinations per dataset and five seeds: 1,800 rows per dataset, 7,200 overall. Five-way nominal proportions are train/calibration/threshold/selection/test = 50/10/10/10/20, adjusted to complete timestamp groups. The development runner evaluates selection data, not final test. Outputs identify `evaluation_partition=selection`. Historical four-way configurations and old single-seed results are not interchangeable with this protocol.

The direct runner starts training:

```bash
/opt/research-venv/bin/python scripts/revision_experiments.py /path/to/approved/config.json \
  --data-root /workspace/data/parquet --data-format parquet --output-dir /path/to/new/results
```

Do not use the full four-dataset JSON when intending to start only one dataset. Use a separate reviewed subset config; keep original configs immutable. The manual queues select datasets explicitly and set a shared LOF cache path. GAN cache is still experiment-specific; do not assume all expensive components are reused.

The manager's full five-way guard remains in place; the manual production queues invoke the runner directly. Do not bypass this guard inadvertently or assume managed pilot resume supports the manual production layout.

## Resource usage and cache

In the dataset's output directory:

```bash
grep -E 'Elapsed|Maximum resident|Exit status' /path/to/run/resources.txt
free -h
nvidia-smi
du -sh /workspace/score-cache/full-factorial /workspace/full-factorial
```

GNU time's maximum resident value is in KiB; divide by 1,048,576 for GiB. It is not peak VRAM. GPU CSV samples from pilots are sampled observations, not a guaranteed instantaneous peak. LOF cache CSV fields are `anomaly_cache_hit`, `anomaly_cache_key`, and `anomaly_elapsed_seconds`; see `docs/lof_cache.md` for validation and invalidation. Shared LOF cache is outside result directories and needs a separate backup if it must survive volume deletion.

## Failure and resume

Do not rerun a manual queue from the start after an interruption: this creates a new run directory and can repeat completed training. Keep the original logs, configuration and code snapshot. Identify completed dataset/experiment/seed keys and require their corresponding sensitivity targets before skipping them. Preserve data, runtime, code, partition identities and training seeds. Resume is at experiment boundaries, not model epochs.

`runpod_manager.py continue` supports its managed pilot directories with `requested-config.json`, `data-identity.json`, `source-commit.txt` and `job_*/*/runs.csv`. The manual full queues use a different layout and do not contain these managed identity files. There is currently no general production resume command for those queues; prepare and review a specific pending-run plan rather than claiming automatic recovery. Do not pass their paths to managed continue.

## Download and backup from the Mac

Wait for the dataset to finish for a stable copy, then:

```bash
mkdir -p ~/Projects/data/runpod-revision-results/full-factorial
rsync -av --checksum runpod-research:/workspace/full-factorial/ \
  ~/Projects/data/runpod-revision-results/full-factorial/
rsync -acn --itemize-changes runpod-research:/workspace/full-factorial/ \
  ~/Projects/data/runpod-revision-results/full-factorial/
```

No itemised output from the second command indicates matching transferred file contents under rsync's comparison, not verification of scientific correctness. If the live dataset is still writing, repeat after completion. Keep enough local disk for GAN caches. The manager's `download` command covers `/workspace/managed-results`, not manual production folders.

Back up shared cache separately if needed:

```bash
mkdir -p ~/Projects/data/runpod-revision-results/score-cache
rsync -av --checksum runpod-research:/workspace/score-cache/ \
  ~/Projects/data/runpod-revision-results/score-cache/
```

Do not publish private data, generated records, secrets or large cache files to GitHub accidentally.

## Final test evaluation

Only after development completes, audit all planned runs and establish the locked shortlist using the predefined rule. The runner's `--final-from` expects a complete development directory with a matching config, input hashes, environment and membership; separate per-dataset production folders must be passed with their own original config. Do not use pilot results for this selection. Refer to `docs/factorial_experiment_design.md` before proceeding. Do not select another winner using final-test scores or present five seeds as independent data splits.

## Further documentation

- `docs/runpod_manager.md`: setup and managed commands.
- `docs/factorial_pilot.md`: bounded resource pilots.
- `docs/factorial_experiment_design.md`: development and final-test protocol.
- `docs/lof_cache.md`: score-cache behaviour.
