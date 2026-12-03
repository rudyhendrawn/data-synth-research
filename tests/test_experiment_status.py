import importlib.util
import tempfile
import unittest
from pathlib import Path


class ExperimentStatusTests(unittest.TestCase):
    def test_all_four_datasets_and_missing_markers(self):
        spec = importlib.util.spec_from_file_location('status', Path(__file__).resolve().parents[1] / 'scripts/experiment_status.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertEqual(len(module.collect_status(root)), 4)
            run = root / 'online'
            checkpoint = run / 'results/timestamp'
            checkpoint.mkdir(parents=True)
            (root / 'latest-online-payment.txt').write_text(str(run))
            (checkpoint / 'runs.csv').write_text(
                'filename,exp_id,seed,status\n05_online_payment.csv,a,42,success\n05_online_payment.csv,b,42,failed\n')
            row = module.collect_status(root)[-1]
            self.assertEqual(row['success'], 1)
            self.assertEqual(row['failed'], 1)
            (checkpoint / 'runs.csv').write_text(
                'filename,exp_id,seed,status\n05_online_payment.csv,a,42,success\n05_online_payment.csv,a,42,success\n')
            self.assertIn('duplicate', module.collect_status(root)[-1]['state'].lower())
