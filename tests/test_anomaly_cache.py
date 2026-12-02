import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from model.anomaly import add_anomaly_scores
from model.anomaly_cache import cached_lof_scores


class AnomalyCacheTests(unittest.TestCase):
    def test_equivalent_and_cache_hit_skips_fit(self):
        rng = np.random.default_rng(42)
        frames = [pd.DataFrame(rng.normal(size=(40, 3))) for _ in range(3)]
        expected = add_anomaly_scores(*frames, method='LOF')
        with tempfile.TemporaryDirectory() as folder:
            first, miss = cached_lof_scores(*frames, cache_dir=folder)
            with patch('model.anomaly_cache.add_anomaly_scores', side_effect=AssertionError('refit')):
                second, hit = cached_lof_scores(*frames, cache_dir=folder)
            self.assertFalse(miss['anomaly_cache_hit'])
            self.assertTrue(hit['anomaly_cache_hit'])
            for wanted, actual, reused in zip(expected, first, second):
                pd.testing.assert_frame_equal(wanted, actual)
                pd.testing.assert_frame_equal(wanted, reused)
            for changed, options in [
                ([frames[0].iloc[::-1], *frames[1:]], {}),
                (frames, {'seed': 123}),
                (frames, {'contamination': 0.02}),
                ([frames[0].astype('float32'), *frames[1:]], {}),
                (frames, {'context': {'phase': 'final'}}),
            ]:
                _, info = cached_lof_scores(*changed, cache_dir=folder, **options)
                self.assertFalse(info['anomaly_cache_hit'])
            cached = Path(folder) / miss['anomaly_cache_key'] / 'train.npy'
            cached.write_bytes(b'incomplete')
            _, info = cached_lof_scores(*frames, cache_dir=folder)
            self.assertFalse(info['anomaly_cache_hit'])
            for original in frames:
                self.assertEqual(original.shape[1], 3)
