"""Compare an independent training or selection run with the published experiment."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.prepare_pools import DATASETS
from experiments.cases import BUDGET_RESULTS, STOPPING_RESULTS, POOL, SEEDS, verified_prediction_path


def compare_pools(reference, replay):
    fields = (
        'train_indices',
        'val_indices',
        'test_indices',
        'val_labels',
        'test_labels',
        'val_predictions',
        'test_predictions',
    )
    with np.load(reference) as expected, np.load(replay) as actual:
        for key in fields:
            if actual[key].dtype != expected[key].dtype or not np.array_equal(
                actual[key], expected[key]
            ):
                raise ValueError(f'{replay}: {key} differs')


def compare_case(reference, replay, fields):
    actual = json.loads(replay.read_text(encoding='utf-8'))
    for key in ('dataset', 'seed', *fields):
        observed = actual[key]
        if key == 'records' and 'test_brier' not in reference[key][0]:
            # Earlier archives have eight selectors and no per-subset Brier metric.
            observed = [{k: v for k, v in row.items() if k != 'test_brier'}
                        for row in observed if row['method'] != 'brier']
        if observed != reference[key]:
            raise ValueError(f'{replay}: {key} differs')
    # Two archives can hold identical arrays in a different order or compression format.
    compare_pools(verified_prediction_path(reference), verified_prediction_path(actual))
    expected_times, times = reference['timings'], actual['timings']
    if len(times) != len(expected_times):
        raise ValueError(f'{replay}: different number of measurements')
    for original, repeated in zip(expected_times, times):
        protocol = {k: v for k, v in repeated.items() if k != 'seconds'}
        if (
            protocol != {k: v for k, v in original.items() if k != 'seconds'}
            or not repeated['seconds'] > 0
        ):
            raise ValueError(f'{replay}: invalid timing or different measurement order')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pools', type=Path, help='Independent experiments.prepare_pools output')
    parser.add_argument(
        '--quality', type=Path, help='Independent native experiments.run_budget output'
    )
    parser.add_argument(
        '--stopping', type=Path, help='Independent timed experiments.run_stopping output'
    )
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    if not (args.pools or args.quality or args.stopping):
        parser.error('Specify at least one of --pools, --quality or --stopping')
    for dataset in args.datasets:
        for seed in args.seeds:
            name = f'{dataset}__{POOL}__{seed}'
            reference = json.loads((BUDGET_RESULTS / 'cases' / f'{name}.json').read_text(encoding='utf-8'))
            if args.pools:
                compare_pools(
                    verified_prediction_path(reference), args.pools / name / 'predictions.npz'
                )
            if args.quality:
                compare_case(reference, args.quality / 'cases' / f'{name}.json', ('pool', 'records', 'paths'))
            if args.stopping:
                stopping = json.loads(
                    (STOPPING_RESULTS / 'cases' / f'{name}.json').read_text(encoding='utf-8')
                )
                compare_case(stopping, args.stopping / 'cases' / f'{name}.json', ('adaptive',))
        print(f'{dataset}: {len(args.seeds)} pools verified')


if __name__ == '__main__':
    main()
