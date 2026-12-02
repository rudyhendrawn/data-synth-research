import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.metrics import metrics_at_threshold, select_threshold_by_precision


ROOT = Path(__file__).resolve().parents[1]


class PrecisionThresholdTests(unittest.TestCase):
    def test_threshold_metrics_match_predictions(self):
        labels = np.array([0, 1, 0, 1, 0, 1])
        probabilities = np.array([0.05, 0.25, 0.4, 0.6, 0.8, 0.9])
        for target in (0.5, 0.9, 1.0):
            threshold, precision, recall = select_threshold_by_precision(labels, probabilities, target)
            measured = metrics_at_threshold(labels, probabilities, threshold)
            self.assertAlmostEqual(precision, measured['precision'])
            self.assertAlmostEqual(recall, measured['recall'])

    def test_unattainable_target_has_lower_precision(self):
        labels = np.array([1, 0, 1, 0])
        probabilities = np.array([0.1, 0.2, 0.3, 0.4])
        _, precision, _ = select_threshold_by_precision(labels, probabilities, 1.0)
        self.assertLess(precision, 1.0)


class RevisionRunnerTests(unittest.TestCase):
    def test_factorial_runner_uses_separate_validation_partitions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            rng = np.random.default_rng(42)
            pd.DataFrame({'Age': rng.normal(size=400), 'FraudFound_P': [0, 1] * 200}).to_csv(
                path / '03_fraud_oracle.csv', index=False)
            config = {'protocol': 'timestamp_grouped_four_way_v1', 'seeds': [42],
                      'precision_targets': [0.5], 'datasets': {'03_fraud_oracle.csv': [
                          {'exp_id': 'pilot', 'components': {'model': 'LogisticRegression',
                           'oversampling': 'None', 'calibration': 'Platt'}}]},
                      'benchmark_options': {'bootstrap_samples': 4}}
            config_path = path / 'config.json'
            config_path.write_text(json.dumps(config))
            output = path / 'output'
            completed = subprocess.run([sys.executable, str(ROOT / 'scripts/revision_experiments.py'),
                str(config_path), '--data-root', str(path), '--output-dir', str(output)],
                capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            row = pd.read_csv(next(output.iterdir()) / 'runs.csv').iloc[0]
            self.assertEqual(row['protocol'], 'timestamp_grouped_four_way_v1')
            self.assertEqual(row['calibration_samples'], 40)
            self.assertEqual(row['threshold_samples'], 40)
            self.assertEqual(row['train_samples'], 240)
            self.assertNotEqual(row['calibration_membership_sha256'], row['threshold_membership_sha256'])

    def test_factorial_calibration_and_anomaly_combinations(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            rng = np.random.default_rng(31)
            pd.DataFrame({'Age': rng.normal(size=400), 'FraudFound_P': [0, 1] * 200}).to_csv(
                path / '03_fraud_oracle.csv', index=False)
            experiments = [{'exp_id': f'{calibration}_{anomaly}', 'components': {
                'model': 'LogisticRegression', 'oversampling': 'None',
                'calibration': calibration, 'anomaly_signal': anomaly}}
                for calibration in ('None', 'Platt', 'Isotonic')
                for anomaly in ('None', 'IsolationForest', 'LOF')]
            config = {'protocol': 'timestamp_grouped_five_way_v2', 'seeds': [42],
                      'precision_targets': [0.5], 'datasets': {'03_fraud_oracle.csv': experiments},
                      'baseline_ids': {'03_fraud_oracle.csv': 'None_None'},
                      'benchmark_options': {'bootstrap_samples': 2}}
            config_path = path / 'config.json'
            config_path.write_text(json.dumps(config))
            output = path / 'output'
            completed = subprocess.run([sys.executable, str(ROOT / 'scripts/revision_experiments.py'),
                str(config_path), '--data-root', str(path), '--output-dir', str(output)],
                capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            selection_run = next(output.iterdir())
            rows = pd.read_csv(selection_run / 'runs.csv')
            self.assertEqual(len(rows), 9)
            self.assertTrue((rows.status == 'success').all())
            self.assertNotIn('recall_at_precision_target', rows.columns)
            self.assertEqual(rows.input_sha256.nunique(), 1)
            self.assertTrue(rows.evaluation_partition.eq('selection').all())
            self.assertNotIn('test_positive_samples', rows)
            self.assertNotIn('test_recall', pd.read_csv(selection_run / 'sensitivity_03_fraud_oracle.csv'))
            ranking = rows.sort_values(['pr_auc', 'exp_id'], ascending=[False, True])
            selected = {'None_None', *ranking.exp_id.iloc[:2]}
            final_output = path / 'final'
            final_command = [sys.executable, str(ROOT / 'scripts/revision_experiments.py'),
                str(config_path), '--data-root', str(path), '--output-dir', str(final_output),
                '--final-from', str(selection_run)]
            final = subprocess.run(final_command, capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(final.returncode, 0, final.stderr)
            final_rows = pd.read_csv(next(final_output.iterdir()) / 'runs.csv')
            self.assertEqual(set(final_rows.exp_id), selected)
            self.assertTrue(final_rows.evaluation_partition.eq('test').all())
            self.assertIn('pr_auc_ci_lower', final_rows)
            rows.iloc[:-1].to_csv(selection_run / 'runs.csv', index=False)
            incomplete = subprocess.run(final_command, capture_output=True, text=True, cwd=ROOT)
            self.assertNotEqual(incomplete.returncode, 0)
            self.assertIn('exactly one successful development result', incomplete.stderr)

    def test_two_seed_synthetic_pilot_writes_results(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            rng = np.random.default_rng(42)
            pd.DataFrame({'Age': rng.normal(size=200), 'FraudFound_P': [0, 1] * 100}).to_csv(
                path / '03_fraud_oracle.csv', index=False
            )
            config = {
                'seeds': [42, 123], 'precision_targets': [0.5, 0.9],
                'datasets': {'03_fraud_oracle.csv': [
                    {'exp_id': 'pilot', 'components': {'model': 'LogisticRegression', 'oversampling': 'None'}}
                ]},
                'benchmark_options': {'bootstrap_samples': 4},
            }
            config_path = path / 'config.json'
            config_path.write_text(json.dumps(config), encoding='utf-8')
            output = path / 'output'
            completed = subprocess.run(
                [sys.executable, str(ROOT / 'scripts/revision_experiments.py'), str(config_path),
                 '--data-root', str(path), '--output-dir', str(output)],
                capture_output=True, text=True, cwd=ROOT,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            run = next(output.iterdir())
            results = pd.read_csv(run / 'runs.csv')
            sensitivity = pd.read_csv(run / 'sensitivity_03_fraud_oracle.csv')
            self.assertEqual(list(results['status']), ['success', 'success'])
            self.assertEqual(set(results['seed']), {42, 123})
            self.assertEqual(len(sensitivity), 4)
            self.assertTrue((run / 'summary.csv').exists())


if __name__ == '__main__':
    unittest.main()
