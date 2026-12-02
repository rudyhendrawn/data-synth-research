# Factorial revision experiment design

## Purpose and scope

This is a new protocol. It must not overwrite or be confused with the historical ablation or revision experiments. Evaluate all combinations of eight oversamplers, five classifiers, three anomaly-signal options (none, Isolation Forest, LOF), and three calibration options (none, Platt, isotonic) for four datasets and five training seeds: 7,200 dataset-configuration-seed runs. Autoencoder is excluded. The machine-readable design is `configs/factorial_revision_design.json` and is not an executable configuration for the historical runner.

## Partition protocol

Split into train, calibration, threshold selection, development selection and final test (approximately 50/10/10/10/20). For numeric temporal datasets, divide complete groups of equal timestamp in chronological order, with no claimed elapsed-time gap. Choose the nearest feasible group boundary sequentially at each target cumulative row count, taking the earlier boundary on a tie and leaving enough groups for remaining partitions. Partitions must be nonempty, strictly ordered by timestamp, mutually disjoint and exhaustive. Report actual proportions and class counts; do not assume the nominal sizes. Vehicle Claim uses a deterministic stratified five-way split with split seed 42, separate from the training seeds. Record input and partition membership hashes. The development phase does not score the final test partition or report its class counts.

Fit preprocessing, anomaly detectors, generators and classifiers on train only. Fit calibration on the calibration partition, select thresholds on the separate threshold-selection partition, and evaluate once on test. For no-calibration configurations reserve the same partitions for comparable data usage. Verify classes before model fitting, calibration, threshold selection and metrics; report infeasible configurations without fabricating results. Evaluate threshold precision, recall and alerts on test using the frozen threshold. If a precision target is unattainable, record the fallback and feasibility explicitly. Any test-curve oracle measure must be labelled as retrospective and not used for model or threshold selection.

## Implementation checkpoints

1. Factorial completeness, four-way splitting, and opt-in separate calibration and threshold handling are implemented with local tests.
2. Input and membership hashes, split class counts, timestamp boundaries, and frozen-threshold sensitivity results are stored per run. Train-only category encoding handles unseen categories without adding an artificial record in this protocol.
3. The Runpod manager accepts the bounded five-way pilot profiles and their resumptions, but blocks the full matrix. See [the pilot procedure](factorial_pilot.md). Resume was tested locally with an incomplete checkpoint; real Runpod interruption, transfer and resource behaviour remain unverified.
4. Conduct a controlled pilot across dataset sizes and expensive methods, measuring runtime, RAM, GPU and storage before forecasting cost. Do not start Runpod or training without explicit user action.

Generate a separate executable configuration, without replacing the previous one:

```bash
python3 scripts/generate_factorial_config.py > /tmp/factorial_revision_config.json
```

The generated file targets protocol `timestamp_grouped_five_way_v2` in `scripts/revision_experiments.py`. Generating it does not run experiments. Every run still recomputes expensive components; do not launch the full matrix until the resource pilot and cloud workflow are reviewed.

## Test-set model selection decision

The five-way runner defaults to development selection. It scores all planned configurations on the selection partition only, using thresholds chosen on the separate threshold partition. The fixed selection rule ranks by mean development average precision (reported as PR-AUC), breaks exact ties by experiment ID, and selects the top two per dataset plus the predefined XGBoost baseline if not already selected.

For a locally validated pilot-sized configuration, use:

```bash
python3 scripts/revision_experiments.py /path/to/approved_config.json --data-root /path/to/data
python3 scripts/revision_experiments.py /path/to/approved_config.json --data-root /path/to/data \
  --final-from /path/to/completed/development_run
```

The second command requires a successful development row for every planned dataset/configuration/seed, with consistent input and membership hashes. It derives and saves the shortlist and development CSV digest before scoring test, then reruns those locked configurations and seeds on the same training, calibration and threshold partitions before evaluating the final partition. The input bytes, split membership and recorded runtime metadata are checked against development. Use the same code checkout and runtime for both phases. This is a workflow safeguard, not access control over the underlying dataset. It allows up to 60 additional final runs for the full matrix. Report final scores without re-ranking to select a winner on test. Multiple seeds with one fixed split do not provide independent split replication.

## Feasibility and limitations

Without the new protocol flag, the runner retains historical behaviour. The five-way protocol omits retrospective test-curve recall and the auxiliary synthetic-data evaluation (including TSTR); those outputs are not part of its selection rule. LOF and oversampling on millions of records may exhaust memory, and expensive work still repeats. A pilot and budget decision are mandatory before any full run. Strict timestamp separation does not establish protection from delayed labels or all other forms of leakage.
