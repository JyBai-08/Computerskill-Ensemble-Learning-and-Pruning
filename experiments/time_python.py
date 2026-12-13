"""Time the Python selectors on the same frozen pools as the accuracy experiment."""

import argparse
from pathlib import Path
from functools import partial
from time import perf_counter_ns

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.prepare_pools import DATASETS, ROOT
from experiments.cases import BUDGETS, BUDGET_RESULTS, METHOD_NAMES, POOL, QUALITY_METHODS, REPEATS, SEEDS, read_validation_case
from pool_ensemble.selection import select
from pool_ensemble.macro_comp import select_macro_comp


NUMPY_METHODS = {'mrmr': 'mrmr_numpy_lookup', 'forward': 'forward_lookup'}


def time_case(dataset, seed, *, pool=POOL, quality=BUDGET_RESULTS):
    records, predictions, labels = read_validation_case(dataset, seed, pool=pool, records=quality)
    present = {row['method'] for row in records}

    target_sizes = {
        method: len(predictions) if method == 'full' else max(BUDGETS) for method in QUALITY_METHODS if method in present
    }
    expected = {
        row['method']: row['members']
        for row in records
        if row['repeat'] == 0 and row['k'] == target_sizes[row['method']]
    }
    runs = {}
    for method, k in target_sizes.items():
        if method in ('comp', 'macro'):
            runs[method] = partial(
                select_macro_comp,
                predictions,
                labels,
                (k,),
                backend='numpy_bitset',
                balanced=method == 'macro',
            )
        elif method == 'drep':
            runs[method] = partial(
                select, predictions, labels, (k,), 'drep', drep_backend='numpy_incremental'
            )
        else:
            runs[method] = partial(
                select,
                predictions,
                labels,
                (k,),
                NUMPY_METHODS.get(method, method),
                random_seed=100 * seed,
            )
    budget = target_sizes['drep']
    runs['drep_cpp'] = partial(
        select, predictions, labels, (budget,), 'drep', drep_backend='cpp_incremental'
    )
    target_sizes['drep_cpp'] = budget
    expected['drep_cpp'] = expected['drep']
    warmed = {method: run() for method, run in runs.items()}
    for method, result in warmed.items():
        if result.subsets[target_sizes[method]].tolist() != expected[method]:
            raise ValueError(f'{method} selected a different subset for {dataset}, seed {seed}')
    if warmed['drep_cpp'].trace != warmed['drep'].trace:
        raise ValueError(f'DREP C++ selected a different path for {dataset}, seed {seed}')

    rng = np.random.default_rng(seed + 44201)
    for repeat in range(REPEATS):
        for method in rng.permutation(list(runs)):
            run = runs[method]
            start = perf_counter_ns()
            result = run()
            elapsed = perf_counter_ns() - start
            budget = target_sizes[method]
            assert result.subsets[budget].tolist() == expected[method]
            yield (dataset, seed, str(method), budget, repeat, elapsed)


def write_timing_table(python_timings, table_path):
    keys = ['dataset', 'seed', 'method', 'repeat']
    methods = [method for method in QUALITY_METHODS if method in set(python_timings.method)]
    expected = pd.MultiIndex.from_product(
        [DATASETS, SEEDS, methods, range(REPEATS)], names=keys
    )
    observed = pd.MultiIndex.from_frame(python_timings[keys])
    budgets = np.where(python_timings.method == 'full', 100, max(BUDGETS))
    if (
        not observed.is_unique
        or len(expected.difference(observed))
        or len(observed) != len(expected)
        or not python_timings.nanoseconds.gt(0).all()
        or not np.array_equal(python_timings.k, budgets)
    ):
        raise ValueError('Incomplete Python timing grid or incorrect member budget')
    case_medians = python_timings.groupby(['dataset', 'seed', 'method']).nanoseconds.median()
    medians_ms = case_medians.groupby(['dataset', 'method']).median() / 1_000_000
    table = [
        r'\begin{tabular*}{.82\linewidth}{@{\extracolsep{\fill}}lrrr@{}}\toprule',
        r'方法 & Breast Cancer & Dry Bean & Pen Digits \\ \midrule',
    ]
    for method in methods:
        label = r'Full（$K=100$）' if method == 'full' else METHOD_NAMES[method]
        values = [f'{medians_ms[dataset, method]:.3f}' for dataset in DATASETS]
        table.append(' & '.join([label, *values]) + r' \\')
    table.extend([r'\bottomrule', r'\end{tabular*}'])
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text('\n'.join(table) + '\n', encoding='utf-8')
    return medians_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'build' / 'replay' / 'timing' / 'python')
    parser.add_argument('--table', type=Path, help='TeX table location (defaults to the output directory)')
    parser.add_argument('--quality', type=Path, default=BUDGET_RESULTS, help='Budget experiment directory')
    parser.add_argument('--pool', choices=('heterogeneous', 'bagging'), default=POOL)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        records = [
            row for dataset in DATASETS for seed in SEEDS
            for row in time_case(dataset, seed, pool=args.pool, quality=args.quality)
        ]
    timings = pd.DataFrame(
        records, columns=['dataset', 'seed', 'method', 'k', 'repeat', 'nanoseconds']
    )
    python_timings = timings[timings.method.ne('drep_cpp')]
    python_timings.to_csv(args.output / 'all_methods.csv', index=False)
    timings[timings.method.isin(['drep', 'drep_cpp'])].to_csv(
        args.output / 'drep_pair.csv',
        index=False,
    )
    medians_ms = write_timing_table(python_timings, args.table or args.output / 'python_timing.tex')
    print(
        medians_ms.unstack()
        .reindex(columns=[method for method in QUALITY_METHODS if method in set(python_timings.method)])
        .to_string(float_format='{:.3f}'.format)
    )


if __name__ == '__main__':
    main()
