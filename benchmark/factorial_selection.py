"""Lock final candidates using only complete development results."""

import pandas as pd

from .factorial_split import PARTITIONS, SELECTION_PROTOCOL


def lock_selection(config, rows):
    if config.get('protocol') != SELECTION_PROTOCOL:
        raise ValueError('Expected a five-way factorial selection configuration')
    if config.get('pilot_profile'):
        raise ValueError('Operational pilot results cannot be used to select final test configurations')
    keys = ['filename', 'exp_id', 'seed']
    membership = [f'{name}_membership_sha256' for name in PARTITIONS]
    expected = {(filename, item['exp_id'], seed)
                for filename, definitions in config['datasets'].items()
                for item in definitions for seed in config['seeds']}
    if not set(keys + membership + ['input_sha256', 'status', 'protocol', 'evaluation_partition', 'pr_auc']).issubset(rows):
        raise ValueError('Incomplete selection checkpoint columns')
    actual = set(rows[keys].itertuples(index=False, name=None))
    if (not expected or actual != expected or len(rows) != len(expected)
            or not rows.status.eq('success').all()
            or not rows.protocol.eq(SELECTION_PROTOCOL).all()
            or not rows.evaluation_partition.eq('selection').all()
            or not pd.to_numeric(rows.pr_auc, errors='coerce').between(0, 1).all()):
        raise ValueError('Selection checkpoint must contain exactly one successful development result per planned run')
    selected = {}
    identities = {}
    for filename, definitions in config['datasets'].items():
        subset = rows[rows.filename == filename]
        identity = subset[['input_sha256', *membership]].drop_duplicates()
        if len(identity) != 1 or not identity.apply(
                lambda series: series.astype(str).str.fullmatch('[a-f0-9]{64}')).all().all():
            raise ValueError(f'Inconsistent input or partition identity for {filename}')
        identities[filename] = identity.iloc[0].to_dict()
        ranking = subset.groupby('exp_id', sort=True).pr_auc.mean().sort_values(ascending=False, kind='stable')
        baseline = config.get('baseline_ids', {}).get(filename)
        if baseline not in ranking.index:
            raise ValueError(f'Missing predefined baseline for {filename}')
        kept = {baseline, *ranking.index[:2]}
        selected[filename] = [item for item in definitions if item['exp_id'] in kept]
    return {**config, 'datasets': selected, 'selection_identity': identities,
            'selection_rule': 'top_two_by_mean_development_pr_auc_then_exp_id_plus_baseline'}
