"""Settings and frozen inputs shared by the final experiments."""

import hashlib
import json

import numpy as np

from experiments.prepare_pools import ROOT


POOL = 'heterogeneous'
SEEDS = tuple(range(2026, 2041))
BUDGETS = (1, 10, 25, 40)
VALIDATION_BUDGETS = BUDGETS
COMPARISON_BUDGET = 25
SCALING_BUDGET = 10
RANDOM_REPEATS = 20
REPEATS = 5
RESULTS = ROOT / 'results'
BUDGET_RESULTS = RESULTS / 'budget'
STOPPING_RESULTS = RESULTS / 'stopping'

METHOD_NAMES = {
    'full': 'Full',
    'random': 'Random',
    'top_k': 'Top-K',
    'forward': 'Forward',
    'drep': 'DREP',
    'comp': 'COMP',
    'mrmr': 'mRMR',
    'macro': 'Macro-COMP',
    'brier': 'Greedy Brier',
}
QUALITY_METHODS = tuple(METHOD_NAMES)
TIMED_METHODS = ('drep', 'comp', 'macro')


def read_predictions(path, *, check_splits=False):
    with np.load(path) as data:
        if check_splits:
            indices = np.concatenate([data[f'{part}_indices'] for part in ('train', 'val', 'test')])
            if len(indices) != len(np.unique(indices)):
                raise ValueError(f'Duplicate or overlapping split indices in {path}')
        return tuple(
            data[key]
            for key in ('val_predictions', 'val_labels', 'test_predictions', 'test_labels')
        )


def verified_prediction_path(case):
    path = ROOT / case['prediction_file']
    if hashlib.sha256(path.read_bytes()).hexdigest() != case['prediction_sha256']:
        raise ValueError(f'Frozen prediction checksum mismatch: {path}')
    return path


def prediction_source(path):
    return {
        'prediction_file': (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix(),
        'prediction_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def read_validation_case(dataset, seed, *, pool=POOL, records=BUDGET_RESULTS):
    """Benchmarks must time exactly the inputs used to select the archived members."""
    record = records / 'cases' / f'{dataset}__{pool}__{seed}.json'
    case = json.loads(record.read_text(encoding='utf-8'))
    with np.load(verified_prediction_path(case)) as data:
        return case['records'], data['val_predictions'], data['val_labels']


def write_case(output, case):
    name = f"{case['dataset']}__{case['pool']}__{case['seed']}"
    path = output / 'cases' / f'{name}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(case, separators=(',', ':')) + '\n', encoding='utf-8')
    temporary.replace(path)
    print(name, flush=True)
