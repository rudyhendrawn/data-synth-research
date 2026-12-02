"""Generate an opt-in factorial experiment configuration on stdout."""

import argparse
import itertools
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PILOT_CASES = {
    'smoke': [('03_fraud_oracle.csv', 'None', 'None', 'None'),
              ('03_fraud_oracle.csv', 'None', 'IsolationForest', 'Platt'),
              ('03_fraud_oracle.csv', 'None', 'LOF', 'Isotonic')],
    'smoke-gan': [('03_fraud_oracle.csv', 'ConditionalWGAN-GP', 'None', 'None')],
    'online-baseline': [('05_online_payment.csv', 'None', 'None', 'None')],
    'online-lof': [('05_online_payment.csv', 'None', 'LOF', 'None')],
    'online-gan': [('05_online_payment.csv', 'ConditionalWGAN-GP', 'None', 'None')],
}


def build_config(design):
    names = ('oversampling', 'model', 'anomaly_signal', 'calibration')
    definitions = []
    for values in itertools.product(*(design['factors'][name] for name in names)):
        components = dict(zip(names, values))
        exp_id = 'factorial_' + '_'.join(f'{name}_{value}' for name, value in components.items())
        definitions.append({'exp_id': exp_id, 'components': components})
    baseline = next(item['exp_id'] for item in definitions if item['components'] == {
        'oversampling': 'None', 'model': 'XGBoost', 'anomaly_signal': 'None', 'calibration': 'None'})
    return {'protocol': design['protocol'], 'seeds': design['seeds'],
            'precision_targets': design['precision_targets'],
            'baseline_ids': {dataset: baseline for dataset in design['datasets']},
            'datasets': {dataset: definitions for dataset in design['datasets']},
            'benchmark_options': design['gan_options']}


def build_pilot(design, profile):
    config = build_config(design)
    datasets = {}
    for filename, oversampling, anomaly, calibration in PILOT_CASES[profile]:
        components = dict(oversampling=oversampling, model='XGBoost',
                          anomaly_signal=anomaly, calibration=calibration)
        match = next(item for item in config['datasets'][filename] if item['components'] == components)
        datasets.setdefault(filename, []).append(match)
    return {**config, 'datasets': datasets, 'seeds': [42], 'pilot_profile': profile,
            'baseline_ids': {name: baseline for name, baseline in config['baseline_ids'].items()
                             if any(item['exp_id'] == baseline for item in datasets.get(name, []))},
            'benchmark_options': {**config['benchmark_options'], 'gan_epochs': 1, 'bootstrap_samples': 10}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', choices=PILOT_CASES)
    args = parser.parse_args()
    design = json.loads((ROOT / 'configs/factorial_revision_design.json').read_text())
    print(json.dumps(build_pilot(design, args.pilot) if args.pilot else build_config(design), indent=2))
