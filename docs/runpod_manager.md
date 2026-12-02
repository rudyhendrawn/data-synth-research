# Runpod manager (run from your Mac)

This tool uses your existing SSH alias. You configure SSH and transfer datasets yourself. It never creates, stops, terminates, or bills a Pod through an API. Experiment commands require `--confirm`; setup and download never start experiments. No custom container or registry credentials are required.

## Layout and prerequisites

Run commands from the local repository using Python 3.10+. The Mac needs SSH and rsync. The Pod must support direct SSH, Python 3 with venv/pip, and a working CUDA-enabled template PyTorch. Setup can install missing git, tmux, rsync and flock with apt-get (requires root and an Ubuntu/Debian template).

All persistent Pod targets are under `/workspace`:

- `/workspace/research-code`: reviewed source snapshot and `.deployment-commit`.
- `/opt/research-venv`: Pod-local environment inheriting template PyTorch. Re-run setup after replacing the Pod; do not reuse a partial venv on the mounted volume.
- `/workspace/data/parquet`: datasets transferred by you.
- `/workspace/managed-results`: logs, configuration, environment, CSVs and GAN caches.

Git cloning uses a temporary container-disk checkout, then exports the reviewed commit to `/workspace/research-code`. This avoids the Git chmod failure observed on the mounted volume. The snapshot has no `.git` directory; update by preserving/renaming the old snapshot and explicitly deploying another commit, not by running git pull there. Setup refuses to overwrite a snapshot of a different commit. LFS artifacts are not downloaded; datasets come from your separate transfer.

## 1. Setup

Choose the reviewed full commit SHA, not a moving branch name:

```bash
python3 scripts/runpod_manager.py setup --commit <40_CHARACTER_COMMIT_SHA>
```

Default SSH alias: `runpod-research`; override with `--host OTHER_ALIAS`. Setup preserves template torch through a version constraint, checks CUDA and dependencies, saves pip output, and runs the test suite unless `--skip-tests` is supplied. The known pre-existing NIXL/CUDA 12 conflict is logged as a warning; all other dependency conflicts stop setup. See `/workspace/managed-results/pip-check.txt`. Unpinned requirements can resolve differently on a new Pod; the recorded environment documents that difference but does not guarantee identical resolution.

After migration, dependencies outside the mounted volume may be missing. Retry setup and inspect errors. A venv is not portable across Python/template versions: preserve an incompatible environment by renaming it before recreating it; never assume its files alone make it usable.

## 2. Pilots

```bash
python3 scripts/runpod_manager.py pilot --confirm
python3 scripts/runpod_manager.py status
```

Wait for completion before the GAN pilot:

```bash
python3 scripts/runpod_manager.py pilot-gan --confirm
```

These are operational checks on Vehicle Claim with one seed and 10 bootstrap samples. The GAN pilot uses one epoch. Do not report them as final results or assume they validate large-dataset RAM usage. Inspect `run.log` for CUDA use.

## 3. Full or partial experiments

```bash
python3 scripts/runpod_manager.py full --confirm
```

`full` means the reviewed revision configuration: currently 60 runs, not every possible ablation combination. To run a subset, prepare a separate JSON with the same schema, transfer it to `/workspace`, and supply it explicitly:

```bash
scp configs/my_partial.json runpod-research:/workspace/my_partial.json
python3 scripts/runpod_manager.py partial --config /workspace/my_partial.json --confirm
```

Every launch creates a timestamped directory and starts a detached tmux session, surviving SSH disconnects. Only one managed experiment session can run at a time, with a second execution lock as protection. This does not detect unrelated manually launched training jobs. No automatic full run follows a pilot.

## 4. Status and logs

```bash
python3 scripts/runpod_manager.py status
ssh runpod-research 'tail -n 60 /workspace/managed-results/<RUN>/run.log'
ssh runpod-research 'cat /workspace/managed-results/<RUN>/completion.txt'
```

`exit_code=0` means the worker and combined-output checks completed successfully. A nonzero exit code requires inspection. Missing completion while tmux is active means the job may still be running; missing completion after Pod shutdown may mean interruption. Never infer success solely from files being present.

## 5. Continue

Use the original full/partial configuration and previous managed run directory:

```bash
python3 scripts/runpod_manager.py continue \
  --previous /workspace/managed-results/<PREVIOUS_RUN> --confirm
```

For partial configurations include the original `--config /workspace/my_partial.json`. Resume compares configuration, source commit, dataset SHA-256, location/format and pip environment. It refuses mismatches. Only successful `(dataset, experiment ID, seed)` rows are skipped; failed or missing rows are retried. Resume follows the managed history across multiple interruptions, and creates a new directory without editing previous results. It resumes at experiment boundaries, not from GAN/model epoch checkpoints. Retried GAN jobs get a fresh isolated cache.

This command only supports runs created by this manager, not the old `full`/`resume` folders. Historical results must remain separate. When everything already succeeded, no new experiment starts.

Completed launches produce `combined-runs.csv`, `combined-summary.csv`, `combined-sensitivity.csv`, and, when baselines are configured, `combined-paired-deltas.csv`. Combined files follow prior managed resume history and deduplicate successful runs. Paired deltas are not p-values. Per-job raw results, configurations and caches remain available. Failed launches may not have combined files until a successful continuation finishes.

## 6. Download and verify

Wait until experiments finish, then:

```bash
python3 scripts/runpod_manager.py download \
  --destination /Users/rudyhendrawan/Projects/data/runpod-revision-results/managed
```

The transfer includes **all synthetic caches**, logs and outputs under `managed-results`, including resume ancestors. It does not include datasets, the environment, or old unmanaged experiment directories. It copies without deleting extra local files and runs a checksum comparison afterwards. If outputs change during transfer, verification fails: wait and repeat. Do not share sensitive logs/configuration publicly without reviewing them.

Only after verifying outputs locally should you decide whether to stop the Pod. Stopping/terminating and storage billing remain manual decisions. A mounted volume improves persistence but is not a backup.
