# LOF score cache

The cache is opt-in; historical runs retain the uncached path. In a separate experiment JSON, add:

```json
{
  "benchmark_options": {
    "anomaly_cache_path": "/workspace/score-cache/lof"
  }
}
```

Merge this option with the existing benchmark options; do not replace the other settings. Use one shared absolute directory across runs of the same deployed implementation. Cache contents are separate from the GAN synthetic cache.

Only LOF scores are cached, not preprocessing, classifier training, calibration, GAN results, or Isolation Forest. The key includes transformed feature values, row indices and ordering, column names and dtypes, seed, contamination, effective hard-coded LOF parameters, Python/NumPy/pandas/scikit-learn versions, anomaly/cache implementation source hashes, dataset, protocol, phase and split metadata. Classifier and calibration choices are not part of the key because scoring precedes them. Selection and final phases cannot silently share this cache. No test labels are used to fit LOF or compute its cache key.

Entries contain three numeric NPY arrays and a manifest with SHA-256 digests. Reads use `allow_pickle=False`; shape, finite values and digests are checked before use. Invalid or incomplete entries are recomputed. Writes use unique staging directories and replace the manifest last. This is intended for serial experiment execution, not coordinated concurrent cache generation. Cache hashing and checksumming themselves consume time and memory; a hit is not free and does not guarantee a lower RAM peak.

CSV output adds `anomaly_cache_hit`, `anomaly_cache_key`, and `anomaly_elapsed_seconds`. The latter includes hashing and cache IO. Train a small configuration twice in separate output directories with the same cache path. The first run should log a miss and the second a hit; score arrays and threshold/PR-AUC/precision/recall should match. The tests also check invalidation by row order, seed, contamination, dtype and phase, plus recovery from a corrupted array. Large-data resource savings still require measurement on the Pod.

Deploy the changed benchmark and new `model/anomaly_cache.py` together before enabling the option on Runpod. Do not enable it against the old deployment: that version does not accept the new constructor option. Keep input, code and environment provenance; do not modify an active deployment or mix these outputs with the previous resource pilots. The cache directory is outside `managed-results` and is therefore not included in the manager's standard download; back it up separately if needed. Never use cached scores as a substitute for final held-out evaluation.
