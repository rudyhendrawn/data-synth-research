# Five-way factorial pilot on Runpod

Deploy a reviewed commit containing the five-way runner and pilot code before using the commands below. The pilot uses only the development-selection partition; it cannot supply a shortlist for final test evaluation.

## Deployment checklist

1. Review, commit and push the factorial changes before creating a paid Pod. Confirm that the commit is available to the Pod's Git clone. The manager deploys an exact commit, not the Mac's working tree. Keep the previous deployment and results; if the existing `/workspace/research-code` has a different deployment marker, preserve it under another name before setup. Do not remove or rename the dataset and results directories.
2. Create a Pod with a working CUDA-enabled PyTorch template, persistent `/workspace` storage and direct SSH. Configure the `runpod-research` alias and verify the host key against your connection details. No Pod API key is required.
3. Transfer the Parquet files and corresponding `*.parquet.report.json` conversion reports to `/workspace/data/parquet` manually. Only Vehicle Claim is needed to start; Online Payment is needed for the later profiles. Keep the reports from the same conversion as the data.
4. From the Mac, install the reviewed commit:

```bash
python3 scripts/runpod_manager.py setup --commit YOUR_REVIEWED_COMMIT_SHA
```

Setup checks CUDA and installs dependencies without replacing template PyTorch. Use `--skip-tests` if setup must not run the test suite, which includes small training tests. The environment resides on the Pod's container disk because the mounted volume can reject file metadata changes. Setup logs the known pre-existing NIXL/CUDA 12 conflict without blocking; other dependency conflicts still fail setup. Inspect `/workspace/managed-results/pip-check.txt` for details. After transferring each profile below, run `preflight` before launching it. Preflight checks the conversion-report checksums, tool availability, package imports and CUDA, and shows free storage and RAM; it does not start training.

## Run in stages

| Profile | Dataset | Purpose |
|---|---|---|
| `smoke` | Vehicle Claim | Three XGBoost checks: baseline; Isolation Forest + Platt; LOF + isotonic |
| `smoke-gan` | Vehicle Claim | Small one-epoch Conditional WGAN-GP CUDA and cache check |
| `online-baseline` | Online Payment | Establish full-size CPU and memory baseline |
| `online-lof` | Online Payment | Measure the cost of LOF separately |
| `online-gan` | Online Payment | Check Conditional WGAN-GP device, generation and cache; trains for one epoch |

From the Mac after Pod setup, generate and upload only the next intended profile:

```bash
profile=smoke
python3 scripts/generate_factorial_config.py --pilot "$profile" > "/tmp/factorial-${profile}.json"
scp "/tmp/factorial-${profile}.json" runpod-research:/workspace/
python3 scripts/runpod_manager.py preflight --config "/workspace/factorial-${profile}.json"
python3 scripts/runpod_manager.py factorial-pilot \
  --config "/workspace/factorial-${profile}.json" --confirm
```

Each profile uses seed 42 and at most 10 configured bootstrap samples (development skips bootstrap). Each job has a 30-minute timeout with a 30-second forced-stop grace period. This is not a RAM, disk or billing limit. Do not run the next profile until the current result and available resources have been reviewed.

Inspect `completion.txt`, `run.log` and `job_*_resources.txt` in the reported run directory. The latter records wall time, exit status and peak per-process resident memory via GNU time; this is not aggregate host RAM or GPU memory. Sample GPU memory/utilisation during the GAN pilot with `nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 5`, and compare available storage and cache size before and after running. If LOF or GAN exhausts resources or times out, do not immediately rerun unchanged. The one-epoch measurement is a feasibility check, not the runtime of a 100-epoch job.

## Resume and collect evidence

```bash
python3 scripts/runpod_manager.py status
python3 scripts/runpod_manager.py continue \
  --config "/workspace/factorial-${profile}.json" \
  --previous /workspace/managed-results/<RUN> --confirm
python3 scripts/runpod_manager.py download --destination /path/to/local/pilot-results
```

Use the original configuration and the most recent managed resume directory. Resume checks the config, deployed commit, dataset bytes and package list; it skips only runs with successful and complete sensitivity checkpoints. It restarts at experiment boundaries, not halfway through a model. An all-complete resume can rebuild the combined output without retraining. Review the resource logs and size of synthetic caches before forecasting the matrix; do not extrapolate one pilot's elapsed time uniformly across models or datasets. Full five-way execution remains blocked in the manager.

Before stopping the Pod, confirm the local download contains `completion.txt`, the combined CSVs, individual run logs and resource reports, and any generated caches. Allow the manager's checksum verification to finish. The pilot runs do not establish full-matrix capacity, production performance or a CUDA result until verified on the actual Pod.
