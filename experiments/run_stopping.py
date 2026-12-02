"""Evaluate validation-only stopping and measure speed over fixed member budgets."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.prepare_pools import DATASETS, ROOT, frozen_path
from experiments.run_budget import timed_pair
from experiments.cases import (
    BUDGETS,
    POOL,
    SEEDS,
    TIMED_METHODS,
    read_predictions,
    write_case,
)
from pool_ensemble.macro_comp import select_macro_comp
from pool_ensemble.selection import vote


PATIENCE = 5


def adaptive_case(p, y, test, truth, *, balanced):
    groups = [truth == label for label in np.unique(truth)]
    complete = select_macro_comp(p, y, balanced=balanced)
    early = select_macro_comp(p, y, balanced=balanced, patience=PATIENCE)
    assert early.trace == complete.trace[: len(early.trace)]
    rows = []
    for name, result in [('scan', complete), ('early', early)]:
        k, ids = next(iter(result.subsets.items()))
        hit = vote(test[ids]) == truth
        rows.append(
            {
                'method': 'macro' if balanced else 'comp',
                'policy': name,
                'k': k,
                'evaluated': result.metadata['evaluated_prefixes'],
                'members': ids.tolist(),
                'validation_balanced_accuracy': result.trace[k - 1]['validation_balanced_accuracy'],
                'balanced_accuracy': float(np.mean([hit[group].mean() for group in groups])),
                'test_accuracy': float(hit.mean()),
            }
        )
    return rows


def evaluate(dataset, seed, *, speed, predictions_dir=None):
    path = frozen_path(dataset, POOL, seed, predictions_dir).resolve()
    inputs = read_predictions(path)
    p, y = inputs[:2]
    adaptive = adaptive_case(*inputs, balanced=False) + adaptive_case(*inputs, balanced=True)
    timings = []
    if speed:
        rng = np.random.default_rng(seed + 890173)
        budget_methods = [(k, method) for k in BUDGETS for method in TIMED_METHODS]
        for index in rng.permutation(len(budget_methods)):
            k, method = budget_methods[index]
            _, raw = timed_pair(p, y, (k,), method, rng)
            timings.extend(raw)
    return {
        'dataset': dataset,
        'seed': seed,
        'prediction_file': (
            path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        ).as_posix(),
        'prediction_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'adaptive': adaptive,
        'timings': timings,
    }


def export_table(path, cases, key):
    rows = [{'dataset': c['dataset'], 'seed': c['seed'], **r} for c in cases for r in c[key]]
    if rows:
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--predictions', type=Path, help='Read pools from a separate training run')
    parser.add_argument('--output', type=Path, default=ROOT / 'build' / 'replay' / 'stopping')
    parser.add_argument('--no-timing', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    cases = []
    with threadpool_limits(limits=1):
        for dataset in args.datasets:
            for seed in args.seeds:
                case = evaluate(
                    dataset, seed, speed=not args.no_timing, predictions_dir=args.predictions
                )
                write_case(args.output, case)
                cases.append(case)
    export_table(args.output / 'adaptive.csv', cases, 'adaptive')
    export_table(args.output / 'timing_k.csv', cases, 'timings')
    meta = {
        'cases': len(cases),
        'wall_seconds': perf_counter() - start,
        'budgets': BUDGETS,
        'patience': PATIENCE,
    }
    if not args.no_timing:
        meta['build'] = json.loads(
            (ROOT / 'build/comp_native/build.json').read_text(encoding='utf-8')
        )
    (args.output / 'run.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print(meta)


if __name__ == '__main__':
    main()
