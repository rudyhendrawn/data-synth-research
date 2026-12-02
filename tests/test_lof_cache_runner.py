import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


class LofCacheRunnerTests(unittest.TestCase):
    def test_two_runs_reuse_scores_and_keep_metrics_identical(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            pd.DataFrame({'Age': np.random.default_rng(42).normal(size=400),
                          'FraudFound_P': [0, 1] * 200}).to_csv(path / '03_fraud_oracle.csv', index=False)
            config = {'protocol': 'timestamp_grouped_five_way_v2', 'seeds': [42],
                      'precision_targets': [0.5], 'datasets': {'03_fraud_oracle.csv': [
                          {'exp_id': 'lof', 'components': {'model': 'LogisticRegression',
                           'oversampling': 'None', 'anomaly_signal': 'LOF'}}]},
                      'benchmark_options': {'anomaly_cache_path': str(path / 'cache')}}
            (path / 'config.json').write_text(json.dumps(config))
            rows = []
            for index in range(2):
                output = path / str(index)
                result = subprocess.run([sys.executable, str(root / 'scripts/revision_experiments.py'),
                    str(path / 'config.json'), '--data-root', str(path), '--output-dir', str(output)],
                    cwd=root, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                rows.append(pd.read_csv(next(output.iterdir()) / 'runs.csv').iloc[0])
            self.assertFalse(rows[0].anomaly_cache_hit)
            self.assertTrue(rows[1].anomaly_cache_hit)
            self.assertEqual(rows[0].anomaly_cache_key, rows[1].anomaly_cache_key)
            for metric in ('pr_auc', 'precision', 'recall', 'threshold'):
                self.assertEqual(rows[0][metric], rows[1][metric])
