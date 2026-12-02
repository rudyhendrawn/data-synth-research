"""Split data for the opt-in factorial revision protocol."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SELECTION_PROTOCOL = 'timestamp_grouped_five_way_v2'
PARTITIONS = ('train', 'calibration', 'threshold', 'selection', 'test')


def split_factorial_data(data: pd.DataFrame, label: str, temporal: str | None,
                         split_seed: int = 42, *, include_selection: bool = False,
                         validate_test_classes: bool = True) -> tuple[pd.DataFrame, ...]:
    if label not in data or data[label].isna().any():
        raise ValueError('Target labels are missing')
    if temporal is None and include_selection:
        train, remainder = train_test_split(data, test_size=0.5, stratify=data[label], random_state=split_seed)
        development, test = train_test_split(remainder, test_size=0.4, stratify=remainder[label], random_state=split_seed)
        calibration, remaining = train_test_split(development, train_size=len(development) // 3,
                                                  stratify=development[label], random_state=split_seed)
        threshold, selection = train_test_split(remaining, test_size=0.5, stratify=remaining[label], random_state=split_seed)
        parts = (train, calibration, threshold, selection, test)
    elif temporal is None:
        train, remainder = train_test_split(data, test_size=0.4, stratify=data[label], random_state=split_seed)
        validation, test = train_test_split(remainder, test_size=0.5, stratify=remainder[label], random_state=split_seed)
        calibration, threshold = train_test_split(validation, test_size=0.5, stratify=validation[label], random_state=split_seed)
        parts = (train, calibration, threshold, test)
    else:
        if temporal not in data or data[temporal].isna().any():
            raise ValueError('Temporal values are missing')
        ordered = data.sort_values(temporal, kind='stable')
        group_sizes = ordered.groupby(temporal, sort=True, observed=True).size().to_numpy()
        targets = (0.5, 0.6, 0.7, 0.8) if include_selection else (0.6, 0.7, 0.8)
        if len(group_sizes) <= len(targets):
            raise ValueError(f'At least {len(targets) + 1} timestamp groups are required')
        boundaries = np.cumsum(group_sizes)[:-1]
        selected = []
        previous = -1
        for index, proportion in enumerate(targets):
            valid = np.arange(previous + 1, len(boundaries) - (len(targets) - 1 - index))
            position = int(valid[np.argmin(np.abs(boundaries[valid] - len(data) * proportion))])
            selected.append(int(boundaries[position]))
            previous = position
        parts = tuple(ordered.iloc[start:end].copy() for start, end in zip([0] + selected, selected + [len(data)]))
    if any(part.empty or part[label].nunique() < 2
           for part in (parts if validate_test_classes else parts[:-1])):
        raise ValueError('Each partition must contain both target classes')
    return parts
