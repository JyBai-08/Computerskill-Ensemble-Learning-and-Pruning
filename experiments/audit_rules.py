"""Audit COMP decisions and the effect of DREP's binary tie-scoring convention."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat

from experiments.prepare_pools import DATASETS, ROOT, frozen_path
from experiments.cases import (
    BUDGETS,
    POOL,
    SEEDS,
    REPEATS,
    read_predictions,
    verified_prediction_path,
)
from pool_ensemble.selection import vote


MATLAB = ROOT / 'build' / 'drep_author'


def reference_order(p, y, size):
    """Score uncovered samples directly to check the optimized COMP path."""
    order = []
    wrong = np.ones(len(y), dtype=bool)
    remaining = set(range(len(p)))
    for _ in range(size):
        selected = min(remaining, key=lambda j: (-sum(p[j, wrong] == y[wrong]), j))
        order.append(selected)
        remaining.remove(selected)
        wrong = vote(p[order]) != y
    return order


def load_case(dataset, seed):
    return read_predictions(frozen_path(dataset, POOL, seed))


def binary_data(seed, case=None):
    p, y, test, truth = (
        load_case('breast_cancer', seed)
        if case is None
        else read_predictions(verified_prediction_path(case))
    )
    positive = np.unique(y)[-1]
    return np.where(p.T == positive, 1.0, -1.0), np.where(y == positive, 1.0, -1.0), test, truth


def prepare_drep(archive):
    MATLAB.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        data = z.read('DREP/DREP.m')
        (MATLAB / 'DREP.m').write_bytes(data)
    binary, truth = [], []
    for seed in SEEDS:
        h, y, _, _ = binary_data(seed)
        binary.append(h)
        truth.append(y)
    savemat(
        MATLAB / 'inputs.mat',
        {'H': np.stack(binary, axis=2), 'y': np.stack(truth, axis=1), 'seeds': SEEDS},
    )
    print(f'Prepared {len(binary)} binary cases for original MATLAB DREP in {MATLAB}')


def drep_binary_order(h, y, size, *, ties_free=False, package=False, rho=0.25):
    """Binary sensitivity analysis, or a literal mirror of the author package for the audit."""
    _, m = h.shape
    selected = np.zeros(m, dtype=bool)
    order = np.empty(size, dtype=np.int32)
    order[0] = np.argmin(np.count_nonzero(h * y[:, None] < 0, axis=0))
    selected[order[0]] = True
    votes = h[:, order[0]].copy()
    for k in range(1, len(order)):
        agreement = np.where(selected, np.inf, (votes[:, None] * h).sum(axis=0))
        available = np.argsort(agreement, kind='stable')[: int(np.ceil((m - k) * rho))]
        if not package:
            available = np.sort(available)
        trial = votes[:, None] + h[:, available]
        wrong = trial * y[:, None] < 0 if ties_free else np.where(trial >= 0, 1, -1) != y[:, None]
        position = np.argmin(np.count_nonzero(wrong, axis=0))
        # Only the released-file mirror uses a shortlist position as a pool index.
        order[k] = position if package else available[position]
        selected[order[k]] = True
        votes += h[:, order[k]]
    return order


def collect_drep(out):
    mat_file = MATLAB / 'results.mat'
    results = loadmat(mat_file, squeeze_me=True) if mat_file.exists() else None
    if results is not None:
        assert np.array_equal(np.asarray(results['seeds']).ravel(), SEEDS)
    records = []
    for j, seed in enumerate(SEEDS):
        case = json.loads((out / 'cases' / f'breast_cancer__{POOL}__{seed}.json').read_text(encoding='utf-8'))
        h, y, test, truth = binary_data(seed, case)
        clean = case['paths']['drep']
        assert np.array_equal(clean, drep_binary_order(h, y, len(clean)))
        tie_free = drep_binary_order(h, y, len(clean), ties_free=True)
        standard = vote(test[clean[:11]]) == truth
        alternate = vote(test[tie_free[:11]]) == truth
        difference = 100 * np.mean(
            [
                alternate[truth == label].mean() - standard[truth == label].mean()
                for label in np.unique(truth)
            ]
        )
        row = {
            'seed': seed,
            'hard_vote_path': clean,
            'tie_free_path': tie_free.tolist(),
            'matches_only_tie_changed_first_11': np.array_equal(tie_free[:11], clean[:11]),
            'tie_free_test_balanced_change_pp': difference,
        }
        if results is not None:
            observed = results['orders'][:, j] - 1
            elapsed = []
            for _ in range(REPEATS):
                start = perf_counter()
                mirror = drep_binary_order(h, y, len(observed), ties_free=True, package=True)
                elapsed.append(perf_counter() - start)
                assert np.array_equal(observed, mirror)
            row.update(
                author_path=observed.tolist(),
                numpy_mirror_seconds=elapsed,
                matlab_author_seconds=results['seconds'][:, j].tolist(),
                unique_first_11=len(np.unique(observed[:11])),
                unique_first_31=len(np.unique(observed[:31])),
            )
        records.append(row)
    frame = pd.DataFrame(records)
    frame.to_csv(out / 'drep_binary_audit.csv', index=False)
    summary = {
        'binary_cases': len(frame),
        'author_matlab_cases': 0,
        'matches_only_tie_changed_first_11': int(frame.matches_only_tie_changed_first_11.sum()),
        'tie_free_test_balanced_change_pp': float(frame.tie_free_test_balanced_change_pp.mean()),
    }
    if results is not None:
        ratio = [
            np.median(r['matlab_author_seconds']) / np.median(r['numpy_mirror_seconds'])
            for r in records
        ]
        summary.update(
            author_matlab_cases=len(frame),
            version=str(results['matlab_version']),
            repeated_first_11=int((frame.unique_first_11 < 11).sum()),
            unique_first_11_median=float(frame.unique_first_11.median()),
            matlab_over_numpy_mirror=float(np.median(ratio)),
            source_sha256=hashlib.sha256((MATLAB / 'DREP.m').read_bytes()).hexdigest(),
        )
    return summary


def collect(out):
    for dataset in DATASETS:
        for seed in SEEDS:
            case = json.loads((out / 'cases' / f'{dataset}__{POOL}__{seed}.json').read_text(encoding='utf-8'))
            p, y, _, _ = read_predictions(verified_prediction_path(case))
            assert reference_order(p, y, max(BUDGETS)) == case['paths']['comp']
    meta = {
        'drep': collect_drep(out),
        'comp': {'independent_reference_matches': len(DATASETS) * len(SEEDS)},
    }
    (out / 'baseline_rule_audit.json').write_text(
        json.dumps(meta, indent=2) + '\n', encoding='utf-8'
    )
    print(meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        '--drep-zip', type=Path, help='Prepare the unmodified author archive and MATLAB input'
    )
    mode.add_argument(
        '--collect',
        action='store_true',
        help='Audit project rules and collect any optional MATLAB results',
    )
    parser.add_argument('--output', type=Path, default=ROOT / 'build' / 'replay' / 'quality', help='Budget study directory to audit')
    args = parser.parse_args()
    if args.drep_zip:
        prepare_drep(args.drep_zip)
    else:
        collect(args.output)


if __name__ == '__main__':
    main()
