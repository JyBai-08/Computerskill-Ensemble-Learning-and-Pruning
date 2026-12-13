"""Verify the two-pool comparison and produce tables for the final report."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.cases import BUDGETS, BUDGET_RESULTS, METHOD_NAMES, SEEDS, verified_prediction_path
from experiments.prepare_pools import DATASETS, ROOT
from experiments.run_brier import direct_selection


POOLS = ('heterogeneous', 'bagging')


def check_cases(root):
    matches = 0
    for dataset in DATASETS:
        for seed in SEEDS:
            records = [json.loads((root / 'cases' / f'{dataset}__{pool}__{seed}.json').read_text(encoding='utf-8'))
                       for pool in POOLS]
            reference = json.loads((BUDGET_RESULTS / 'cases' / f'{dataset}__heterogeneous__{seed}.json').read_bytes())
            archived_methods = [{k: v for k, v in row.items() if k != 'test_brier'}
                                for row in records[0]['records'] if row['method'] != 'brier']
            if archived_methods != reference['records']:
                raise ValueError(f'Archived quality results changed for {dataset}/{seed}')
            results = [verified_prediction_path(case) for case in records]
            with np.load(results[0]) as left, np.load(results[1]) as right:
                for key in ('train_indices', 'val_indices', 'test_indices', 'val_labels', 'test_labels'):
                    np.testing.assert_array_equal(left[key], right[key])
                for case, pool in zip(records, (left, right), strict=True):
                    p, y = pool['val_predictions'], pool['val_labels']
                    exhaustive = direct_selection(p, y, max(BUDGETS))
                    brier = {row['k']: row for row in case['records'] if row['method'] == 'brier'}
                    for k in BUDGETS:
                        np.testing.assert_array_equal(brier[k]['members'], exhaustive[:k])
                    matches += 1
    return matches


def quality_tables(root):
    metrics = ['test_accuracy', 'balanced_accuracy', 'test_brier']
    raw = pd.read_csv(root / 'accuracy.csv')
    fixed = raw.groupby(['dataset', 'pool', 'seed', 'method', 'k'])[metrics].mean()
    chosen = raw[raw.selected].groupby(['dataset', 'pool', 'seed', 'method'])[[*metrics, 'k']].mean()
    expected = len(DATASETS) * len(POOLS) * len(SEEDS)
    assert len(fixed) == expected * (1 + (len(METHOD_NAMES) - 1) * len(BUDGETS))
    assert len(chosen) == expected * len(METHOD_NAMES)
    fixed.groupby(level=['dataset', 'pool', 'method', 'k']).agg(['mean', 'std']).to_csv(root / 'fixed_summary.csv')
    chosen.groupby(level=['dataset', 'pool', 'method']).agg(['mean', 'std']).to_csv(root / 'chosen_summary.csv')
    for name, table in [('fixed', fixed), ('chosen', chosen)]:
        wide = table.unstack('pool')
        paired = wide.xs('bagging', axis=1, level='pool') - wide.xs('heterogeneous', axis=1, level='pool')
        summary = paired.groupby(level=[level for level in paired.index.names if level != 'seed']).agg(['mean', 'std'])
        summary.to_csv(root / f'{name}_bagging_minus_heterogeneous.csv')
    return fixed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'results/final/classification')
    args = parser.parse_args()
    count = check_cases(args.input)
    fixed = quality_tables(args.input)
    print(f'{count} greedy Brier paths matched independent rescoring; {count // 2} pool pairs used identical splits.')
    print(fixed.xs(10, level='k').groupby(level=['pool', 'method']).mean().round(4).to_string())
    payload = {'verified_brier_paths': count, 'paired_splits': count // 2, 'archived_heterogeneous_replays': count // 2,
               'methods': list(METHOD_NAMES), 'budgets': list(BUDGETS), 'selection_ties': 'smallest model index'}
    (args.input / 'verification.json').write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
