import unittest

import pandas as pd

from benchmark.factorial_split import split_factorial_data


class FactorialSplitTests(unittest.TestCase):
    def test_five_way_temporal_split_keeps_selection_separate(self):
        data = pd.DataFrame({'time': [value // 10 for value in range(100)],
                             'label': [0, 1] * 50})
        parts = split_factorial_data(data, 'label', 'time', include_selection=True)
        self.assertEqual([len(part) for part in parts], [50, 10, 10, 10, 20])
        self.assertEqual(len(set().union(*(set(part.index) for part in parts))), 100)
        for earlier, later in zip(parts, parts[1:]):
            self.assertLess(earlier.time.max(), later.time.min())

    def test_temporal_groups_never_cross_boundaries(self):
        data = pd.DataFrame({'time': [value for value in range(10) for _ in range(10)],
                             'label': [0, 1] * 50})
        parts = split_factorial_data(data, 'label', 'time')
        self.assertEqual(sum(map(len, parts)), len(data))
        for earlier, later in zip(parts, parts[1:]):
            self.assertLess(earlier.time.max(), later.time.min())
        self.assertEqual([len(part) for part in parts], [60, 10, 10, 20])

    def test_stratified_is_reproducible(self):
        data = pd.DataFrame({'label': [0, 1] * 100})
        first = split_factorial_data(data, 'label', None)
        second = split_factorial_data(data, 'label', None)
        self.assertEqual([part.index.tolist() for part in first], [part.index.tolist() for part in second])
        self.assertEqual([len(part) for part in first], [120, 20, 20, 40])

    def test_rejects_insufficient_time_groups(self):
        data = pd.DataFrame({'time': [1, 2, 3] * 10, 'label': [0, 1] * 15})
        with self.assertRaisesRegex(ValueError, 'timestamp'):
            split_factorial_data(data, 'label', 'time')

    def test_rejects_missing_time(self):
        data = pd.DataFrame({'time': list(range(9)) + [None], 'label': [0, 1] * 5})
        with self.assertRaisesRegex(ValueError, 'missing'):
            split_factorial_data(data, 'label', 'time')
