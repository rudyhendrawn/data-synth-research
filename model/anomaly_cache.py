"""Content-addressed LOF score cache; no model deserialisation."""

import hashlib
import inspect
import json
import logging
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from .anomaly import add_anomaly_scores

LOGGER = logging.getLogger(__name__)
COMPUTE_SOURCE = inspect.getsource(add_anomaly_scores)


def file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def frame_identity(frame):
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError('LOF caching requires DataFrames with unique columns')
    return {
        'shape': list(frame.shape),
        'schema': [(repr(column), str(dtype)) for column, dtype in zip(frame.columns, frame.dtypes)],
        'index_names': [repr(name) for name in frame.index.names],
        'values': hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).to_numpy().astype('<u8').tobytes()).hexdigest(),
    }


def cached_lof_scores(train, validation, evaluation, *, cache_dir, seed=42,
                      contamination=0.01, context=None):
    started = time.perf_counter()
    frames = (train, validation, evaluation)
    identity = {
        'version': 1, 'method': 'LOF', 'n_neighbors': 20, 'novelty': True,
        'seed': seed, 'contamination': contamination, 'context': context or {},
        'python': platform.python_version(), 'numpy': np.__version__,
        'pandas': pd.__version__, 'sklearn': sklearn.__version__,
        'implementation': hashlib.sha256((Path(__file__).read_text() + COMPUTE_SOURCE).encode()).hexdigest(),
        'frames': [frame_identity(frame) for frame in frames],
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = Path(cache_dir) / key
    column = 'anomaly_score_lof'

    def restore(source):
        manifest = json.loads((source / 'manifest.json').read_text())
        if manifest['key'] != key:
            raise ValueError('Cache identity mismatch')
        outputs = []
        for name, frame in zip(('train', 'validation', 'evaluation'), frames):
            path = source / f'{name}.npy'
            if file_digest(path) != manifest['sha256'][name]:
                raise ValueError('Cache checksum mismatch')
            scores = np.load(path, allow_pickle=False)
            if scores.shape != (len(frame),) or not np.isfinite(scores).all():
                raise ValueError('Invalid cached score array')
            output = frame.copy()
            output[column] = scores
            outputs.append(output)
        return tuple(outputs)

    hit = False
    try:
        outputs = restore(directory)
        hit = True
    except (OSError, ValueError, KeyError, TypeError):
        LOGGER.info('LOF cache miss or invalid entry: %s', key)
        outputs = add_anomaly_scores(*frames, method='LOF', random_state=seed, contamination=contamination)
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f'.{key}-', dir=directory.parent) as temporary:
            staging = Path(temporary)
            checksums = {}
            for name, output in zip(('train', 'validation', 'evaluation'), outputs):
                path = staging / f'{name}.npy'
                scores = output[column].to_numpy()
                if not np.isfinite(scores).all():
                    raise ValueError('Non-finite LOF scores cannot be cached')
                np.save(path, scores, allow_pickle=False)
                checksums[name] = file_digest(path)
            (staging / 'manifest.json').write_text(json.dumps({'key': key, 'identity': identity, 'sha256': checksums}, indent=2))
            directory.mkdir(exist_ok=True)
            for name in ('train.npy', 'validation.npy', 'evaluation.npy', 'manifest.json'):
                (staging / name).replace(directory / name)
    LOGGER.info('LOF cache %s: %s', 'hit' if hit else 'computed', key)
    return outputs, {'anomaly_cache_hit': hit, 'anomaly_cache_key': key,
                     'anomaly_elapsed_seconds': time.perf_counter() - started}
