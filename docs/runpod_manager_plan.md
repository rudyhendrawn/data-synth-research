# Runpod manager implementation record

Approved direction: a local command-line manager using the user's SSH alias, with explicit setup, pilot, full, partial, continue, status and download commands. SSH registration and dataset transfer remain manual. No Pod creation, shutdown, custom image or API credentials.

Implementation sequence:

1. Test successful-run selection, immutable input configurations and `/workspace` path constraints.
2. Implement temporary Git checkout/export to mounted storage and torch-constrained setup.
3. Implement detached, locked tmux execution with configuration, dataset and environment provenance.
4. Implement experiment-boundary continuation across managed history and combined outputs.
5. Implement cache-inclusive checksum-verified downloads and document limitations.
6. Run focused tests and the repository test suite locally; do not start cloud training as a test.

Safety boundaries: existing source snapshots are not replaced; experiments need `--confirm`; source/data/environment mismatches prevent continuation; cloud experiment execution and final Pod shutdown remain user decisions. Historical unmanaged runs are not silently imported.
