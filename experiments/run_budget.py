"""Measure test quality against member budgets and time equivalent native selectors."""

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.prepare_pools import DATASETS, ROOT, frozen_path
from experiments.cases import (
    BUDGETS,
    POOL,
    RANDOM_REPEATS,
    REPEATS,
    SCALING_BUDGET,
    SEEDS,
    TIMED_METHODS,
    VALIDATION_BUDGETS,
    prediction_source,
    read_predictions,
    write_case,
)
from pool_ensemble.brier import brier_loss
from pool_ensemble.macro_comp import select_macro_comp
from pool_ensemble.selection import select, vote


def implementations(predictions, labels, budgets, method):
    if method == 'drep':
        return {
            name: partial(select, predictions, labels, budgets, method, drep_backend=backend)
            for name, backend in [('numpy', 'numpy_exact'), ('cpp', 'cpp')]
        }
    if method not in ('comp', 'macro'):
        raise ValueError(f'No paired timing protocol for {method!r}')
    return {
        backend: partial(
            select_macro_comp, predictions, labels, budgets, backend=backend, balanced=method == 'macro'
        )
        for backend in ('numpy', 'cpp')
    }


def assert_equivalent(a, b):
    assert a.subsets.keys() == b.subsets.keys()
    assert all(np.array_equal(a.subsets[k], b.subsets[k]) for k in a.subsets)
    assert a.trace == b.trace


def timed_pair(p, y, budgets, method, rng):
    runs = implementations(p, y, budgets, method)
    reference = runs['numpy']()
    assert_equivalent(reference, runs['cpp']())
    raw = []
    for repeat in range(REPEATS):
        for backend in rng.permutation(list(runs)):
            start = perf_counter()
            result = runs[backend]()
            seconds = perf_counter() - start
            assert_equivalent(reference, result)
            raw.append(
                {
                    'backend': str(backend),
                    'repeat': repeat,
                    'seconds': seconds,
                    'method': method,
                    'm': len(p),
                    'k_max': max(budgets),
                }
            )
    return reference, raw


def score_subsets(val_predictions, val_labels, test_predictions, test_labels, methods):
    groups = [test_labels == label for label in np.unique(test_labels)]
    rows = []
    for method, repeat, subsets in methods:
        errors = {
            k: int(np.count_nonzero(vote(val_predictions[ids]) != val_labels))
            for k, ids in subsets.items()
        }
        eligible = errors if method == 'full' else VALIDATION_BUDGETS
        chosen = min(eligible, key=lambda k: (errors[k], k))
        for k, members in subsets.items():
            predictions = test_predictions[members]
            correct = vote(predictions) == test_labels
            rows.append(
                {
                    'method': method,
                    'repeat': repeat,
                    'k': k,
                    'selected': k == chosen,
                    'members': list(map(int, members)),
                    'validation_errors': errors[k],
                    'test_accuracy': float(correct.mean()),
                    'balanced_accuracy': float(
                        np.mean([correct[group].mean() for group in groups])
                    ),
                    'test_brier': brier_loss(predictions, test_labels),
                }
            )
    return rows


def evaluate(dataset, seed, *, native, pool=POOL, predictions_dir=None):
    path = frozen_path(dataset, pool, seed, predictions_dir).resolve()
    val_predictions, val_labels, test_predictions, test_labels = read_predictions(path, check_splits=True)
    rng = np.random.default_rng(seed + 897)
    methods, timings, paths = [], [], {}
    for method in TIMED_METHODS:
        if native:
            result, raw = timed_pair(val_predictions, val_labels, BUDGETS, method, rng)
            timings.extend(raw)
            member_key = 'model_id' if method == 'drep' else 'member'
            paths[method] = [row[member_key] for row in result.trace]
        else:
            result = implementations(val_predictions, val_labels, BUDGETS, method)['numpy']()
        methods.append((method, 0, result.subsets))
    # The independent COMP path check runs in experiments.audit_rules.
    drep = select(val_predictions, val_labels, BUDGETS, 'drep')
    drep_subsets = next(subsets for method, _, subsets in methods if method == 'drep')
    assert all(np.array_equal(drep.subsets[k], drep_subsets[k]) for k in BUDGETS)

    for method in ('full', 'random', 'top_k', 'forward', 'mrmr', 'brier'):
        selector = 'forward_exact' if method == 'forward' else method
        budgets = (len(val_predictions),) if method == 'full' else BUDGETS
        for repeat in range(RANDOM_REPEATS if method == 'random' else 1):
            subsets = select(val_predictions, val_labels, budgets, selector,
                             random_seed=100 * seed + repeat).subsets
            methods.append((method, repeat, subsets))

    if native and seed in SEEDS[:5]:
        # A nested, label-independent subset at each size gives a cheaper scale check.
        order = rng.permutation(len(val_predictions))
        for size in (25, 50, 100):
            small = val_predictions[np.sort(order[:size])]
            for method in TIMED_METHODS:
                _, raw = timed_pair(small, val_labels, (SCALING_BUDGET,), method, rng)
                timings.extend(raw)
    return {
        'dataset': dataset,
        'pool': pool,
        'seed': seed,
        **prediction_source(path),
        'records': score_subsets(val_predictions, val_labels, test_predictions, test_labels, methods),
        'timings': timings,
        'paths': paths,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--pools', nargs='+', choices=('heterogeneous', 'bagging'), default=(POOL,))
    parser.add_argument('--predictions', type=Path, help='Read pools from a separate training run')
    parser.add_argument('--output', type=Path, default=ROOT / 'build' / 'replay' / 'quality')
    parser.add_argument('--numpy-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    cases = []
    with threadpool_limits(limits=1):
        for dataset in args.datasets:
            for pool in args.pools:
                for seed in args.seeds:
                    result = evaluate(
                        dataset, seed, native=not args.numpy_only, pool=pool, predictions_dir=args.predictions
                    )
                    write_case(args.output, result)
                    cases.append(result)
    for key, name in [('records', 'accuracy.csv'), ('timings', 'timing.csv')]:
        pd.DataFrame(
            [
                {**{k: c[k] for k in ('dataset', 'pool', 'seed')}, **row}
                for c in cases
                for row in c[key]
            ]
        ).to_csv(args.output / name, index=False)
    build = (
        json.loads((ROOT / 'build/comp_native/build.json').read_text(encoding='utf-8'))
        if not args.numpy_only
        else {}
    )
    result = {
        'cases': len(cases),
        'wall_seconds': perf_counter() - start,
        'budgets': BUDGETS,
        'validation_budgets': VALIDATION_BUDGETS,
        'seeds': args.seeds,
        'pools': args.pools,
        'repeats': REPEATS,
        'build': build,
    }
    (args.output / 'run.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(result)


if __name__ == '__main__':
    main()
