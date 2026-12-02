import importlib.util
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('factorial_config', ROOT / 'scripts/generate_factorial_config.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class FactorialConfigTests(unittest.TestCase):
    def test_pilot_profiles_separate_expensive_online_payment_checks(self):
        design = json.loads((ROOT / 'configs/factorial_revision_design.json').read_text())
        smoke = module.build_pilot(design, 'smoke')
        self.assertEqual(smoke['seeds'], [42])
        self.assertEqual(set(smoke['datasets']), {'03_fraud_oracle.csv'})
        for profile, factor, value in [('online-lof', 'anomaly_signal', 'LOF'),
                                       ('online-gan', 'oversampling', 'ConditionalWGAN-GP')]:
            pilot = module.build_pilot(design, profile)
            definition, = pilot['datasets']['05_online_payment.csv']
            self.assertEqual(definition['components'][factor], value)
            self.assertEqual(pilot['benchmark_options']['gan_epochs'], 1)

    def test_full_factorial_has_unique_combinations(self):
        design = json.loads((ROOT / 'configs/factorial_revision_design.json').read_text())
        config = module.build_config(design)
        self.assertEqual(config['protocol'], 'timestamp_grouped_five_way_v2')
        self.assertEqual(sum(len(experiments) for experiments in config['datasets'].values()), 1440)
        for experiments in config['datasets'].values():
            self.assertEqual(len({item['exp_id'] for item in experiments}), 360)
            self.assertEqual(len({tuple(sorted(item['components'].items())) for item in experiments}), 360)
        self.assertEqual(sum(len(experiments) for experiments in config['datasets'].values()) * len(config['seeds']), 7200)
