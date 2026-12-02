import importlib.util
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class RunpodManagerTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('manager', ROOT / 'scripts/runpod_manager.py')
        self.manager = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.manager)

    def test_pending_keeps_failed_and_missing_without_cross_product(self):
        config = {'seeds': [42, 123], 'datasets': {'a.csv': [
            {'exp_id': 'base', 'components': {'model': 'XGBoost'}}]}}
        completed = {('a.csv', 'base', 42)}
        jobs = self.manager.pending_jobs(config, completed)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]['seeds'], [123])
        self.assertEqual(config['seeds'], [42, 123])

    def test_success_reader_ignores_failed_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'runs.csv'
            path.write_text('filename,exp_id,seed,status\na.csv,base,42,success\na.csv,base,123,failed\n')
            self.assertEqual(self.manager.successful_keys([path]), {('a.csv', 'base', 42)})

    def test_factorial_success_requires_complete_sensitivity_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / 'runs.csv'
            path.write_text('filename,exp_id,seed,status\na.csv,base,42,success\n')
            self.assertEqual(self.manager.successful_keys([path], [0.5, 0.9]), set())
            sensitivity = root / 'sensitivity_a.csv'
            sensitivity.write_text('exp_id,seed,target\nbase,42,0.5\n')
            self.assertEqual(self.manager.successful_keys([path], [0.5, 0.9]), set())
            sensitivity.write_text('exp_id,seed,target\nbase,42,0.5\nbase,42,0.9\n')
            self.assertEqual(self.manager.successful_keys([path], [0.5, 0.9]), {('a.csv', 'base', 42)})

    def test_reject_path_outside_workspace(self):
        with self.assertRaises(ValueError):
            self.manager.workspace_path('/root/results')
        self.assertEqual(str(self.manager.workspace_path('/workspace/results')), '/workspace/results')

    def test_all_completed_starts_no_jobs(self):
        config = {'seeds': [42], 'datasets': {'a.csv': [{'exp_id': 'base'}]}}
        self.assertEqual(self.manager.pending_jobs(config, {('a.csv', 'base', 42)}), [])

    def test_full_factorial_is_blocked_until_test_selection_protocol_exists(self):
        config = {'protocol': 'timestamp_grouped_four_way_v1'}
        with self.assertRaisesRegex(ValueError, 'test-set'):
            self.manager.validate_launch('full', config)
        self.manager.validate_launch('pilot', config)
        self.manager.validate_launch('full', {})

    def test_five_way_pilot_can_resume_but_cannot_bypass_full_run_guard(self):
        config = {'protocol': 'timestamp_grouped_five_way_v2', 'pilot_profile': 'smoke',
                  'seeds': [42], 'datasets': {'03_fraud_oracle.csv': [{'exp_id': 'baseline'}]}}
        self.manager.validate_launch('factorial-pilot', config)
        self.manager.validate_launch('continue', config)
        with self.assertRaises(ValueError):
            self.manager.validate_launch('full', config)
        config['seeds'] = [42, 123]
        with self.assertRaises(ValueError):
            self.manager.validate_launch('continue', config)

    def test_interrupted_pilot_retries_only_missing_checkpoint_then_merges(self):
        import json
        import pandas as pd

        with tempfile.TemporaryDirectory() as folder:
            previous, resumed = Path(folder) / 'previous', Path(folder) / 'resumed'
            config = {'protocol': self.manager.PILOT_PROTOCOL, 'precision_targets': [0.9],
                      'seeds': [42], 'datasets': {'a.csv': [{'exp_id': 'complete'}, {'exp_id': 'interrupted'}]}}
            for directory, definitions in [
                (previous, [('complete', 0.6), ('interrupted', 0.2)]),
                (resumed, [('interrupted', 0.8)]),
            ]:
                raw = directory / 'job_0' / 'timestamp'
                raw.mkdir(parents=True)
                pd.DataFrame([dict(filename='a.csv', exp_id=experiment, seed=42, status='success', pr_auc=score)
                              for experiment, score in definitions]).to_csv(raw / 'runs.csv', index=False)
                pd.DataFrame([dict(exp_id=definitions[0][0], seed=42, target=0.9,
                                   selection_recall=0.5)]).to_csv(raw / 'sensitivity_a.csv', index=False)
            completed = self.manager.successful_keys([previous / 'job_0/timestamp/runs.csv'],
                                                     self.manager.checkpoint_targets(config))
            jobs = self.manager.pending_jobs(config, completed)
            self.assertEqual([job['datasets']['a.csv'][0]['exp_id'] for job in jobs], ['interrupted'])
            (resumed / 'requested-config.json').write_text(json.dumps(config))
            (resumed / 'previous.txt').write_text(str(previous))
            with patch.object(self.manager, 'workspace_path', side_effect=Path):
                self.manager.finalize(resumed)
            results = pd.read_csv(resumed / 'combined-runs.csv').set_index('exp_id')
            self.assertEqual(results.pr_auc.to_dict(), {'interrupted': 0.8, 'complete': 0.6})

    def test_hash_detects_changed_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data'
            path.write_bytes(b'original')
            original = self.manager.file_hash(path)
            path.write_bytes(b'changed')
            self.assertNotEqual(original, self.manager.file_hash(path))

    def test_preflight_rejects_wrong_parquet_bytes(self):
        import json

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = root / '03_fraud_oracle.parquet'
            dataset.write_bytes(b'original')
            report = dataset.with_suffix('.parquet.report.json')
            report.write_text(json.dumps({'parquet_sha256': self.manager.file_hash(dataset)}))
            self.assertEqual(self.manager.verify_pilot_inputs(root, ['03_fraud_oracle.csv'])['03_fraud_oracle.csv'],
                             self.manager.file_hash(dataset))
            dataset.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                self.manager.verify_pilot_inputs(root, ['03_fraud_oracle.csv'])

    def test_finalize_includes_successes_from_resume_ancestors(self):
        import json
        import pandas as pd

        with tempfile.TemporaryDirectory() as folder:
            previous = Path(folder) / 'previous'
            current = Path(folder) / 'current'
            for directory, seed in [(previous, 42), (current, 123)]:
                raw = directory / 'job_0' / 'timestamp'
                raw.mkdir(parents=True)
                pd.DataFrame([dict(filename='a.csv', exp_id='base', seed=seed,
                                   status='success', pr_auc=0.8)]).to_csv(raw / 'runs.csv', index=False)
            (current / 'previous.txt').write_text(str(previous))
            (current / 'requested-config.json').write_text(json.dumps(
                {'seeds': [42, 123], 'datasets': {'a.csv': [{'exp_id': 'base'}]}}))
            with patch.object(self.manager, 'workspace_path', side_effect=Path):
                self.manager.finalize(current)
            results = pd.read_csv(current / 'combined-runs.csv')
            self.assertEqual(set(results.seed), {42, 123})

    def test_finalize_excludes_sensitivity_from_failed_attempt(self):
        import json
        import pandas as pd

        with tempfile.TemporaryDirectory() as folder:
            previous, current = Path(folder) / 'previous', Path(folder) / 'current'
            for directory, status, recall in [(previous, 'success', 0.8), (current, 'failed', 0.1)]:
                raw = directory / 'job_0' / 'timestamp'
                raw.mkdir(parents=True)
                pd.DataFrame([dict(filename='a.csv', exp_id='base', seed=42,
                                   status=status, pr_auc=0.8)]).to_csv(raw / 'runs.csv', index=False)
                pd.DataFrame([dict(exp_id='base', seed=42, target=0.9,
                                   test_recall=recall)]).to_csv(raw / 'sensitivity_a.csv', index=False)
            (current / 'previous.txt').write_text(str(previous))
            (current / 'requested-config.json').write_text(json.dumps(
                {'seeds': [42], 'datasets': {'a.csv': [{'exp_id': 'base'}]}}))
            with patch.object(self.manager, 'workspace_path', side_effect=Path):
                self.manager.finalize(current)
            sensitivity = pd.read_csv(current / 'combined-sensitivity.csv')
            self.assertEqual(sensitivity.test_recall.tolist(), [0.8])


if __name__ == '__main__':
    unittest.main()
