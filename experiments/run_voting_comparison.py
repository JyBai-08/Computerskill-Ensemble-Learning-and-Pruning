"""Compare hard-label voting and probability averaging on the same subsets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from itertools import product, repeat
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from experiments.cases import BUDGETS, QUALITY_METHODS, RANDOM_REPEATS, SEEDS, write_case
from experiments.prepare_pools import DATASETS, ROOT, fit_pool_predictions, frozen_path, load_pen_digits
from experiments.run_budget import evaluate
from pool_ensemble.data import load_data, split_indices


EXTRA_DATA = {
    'spambase': ('spambase.zip', 'spambase.data', ',', 0,
                 'https://archive.ics.uci.edu/static/public/94/spambase.zip'),
    'wine_quality_red': ('wine+quality.zip', 'winequality-red.csv', ';', 1,
                         'https://archive.ics.uci.edu/static/public/186/wine+quality.zip'),
}
POOLS = ('bagging', 'heterogeneous')
METRICS = ('accuracy', 'balanced_accuracy', 'brier')
VOTING = ('hard', 'soft')
FORMAL = ROOT / 'results/final/classification/cases'


def load_extra(dataset, inputs):
    archive, filename, delimiter, skiprows, url = EXTRA_DATA[dataset]
    archive = inputs / archive
    with ZipFile(archive) as source:
        member = next(entry for entry in source.namelist() if Path(entry).name == filename)
        contents = source.read(member)
    data = np.loadtxt(BytesIO(contents), delimiter=delimiter, skiprows=skiprows)
    finite = np.isfinite(data).all(axis=1)
    x, y = data[finite, :-1], data[finite, -1].astype(np.int32)
    # Identical feature rows supply the same evidence. Remove conflicting
    # labels and keep one occurrence of each remaining feature row.
    _, first, group = np.unique(x, axis=0, return_index=True, return_inverse=True)
    low = np.full(len(first), y.max(), dtype=y.dtype)
    high = np.full(len(first), y.min(), dtype=y.dtype)
    np.minimum.at(low, group, y)
    np.maximum.at(high, group, y)
    ambiguous = low != high
    indices = np.sort(first[~ambiguous])
    meta = {'dataset': dataset, 'source': url, 'archive_sha256': sha256(archive.read_bytes()).hexdigest(),
            'raw_rows': len(data), 'missing_rows': int((~finite).sum()),
            'conflicting_rows': int(ambiguous[group].sum()), 'rows': len(indices), 'features': x.shape[1],
            'class_counts': {int(c): int(n) for c, n in zip(*np.unique(y[indices], return_counts=True), strict=True)}}
    return x[indices], y[indices], meta


def aligned_probabilities(models, x, classes):
    probabilities = np.zeros((len(models), len(x), len(classes)), dtype=float)
    for i, model in enumerate(models):
        order = len(classes) - 1 - np.searchsorted(classes[::-1], model.classes_)
        probabilities[i][:, order] = model.predict_proba(x)
    return probabilities


def aggregate_scores(hard, soft, classes, labels, selected):
    actual = classes == labels[:, None]
    counts = actual.sum(axis=0)
    for name, values in zip(VOTING, (hard, soft), strict=True):
        shares = values[selected].mean(axis=0)
        chosen = shares.argmax(axis=1)
        correct = actual[np.arange(len(labels)), chosen]
        recall = (actual & correct[:, None]).sum(axis=0)[counts > 0] / counts[counts > 0]
        yield name, {'accuracy': correct.mean(), 'balanced_accuracy': recall.mean(),
                     'brier': np.square(shares - actual).sum(axis=1).mean()}


def load_or_fit_voting_pool(dataset, pool, seed, inputs, cache):
    if dataset in DATASETS:
        x, y = load_pen_digits()[:2] if dataset == 'pen_digits' else load_data(dataset)
        with np.load(frozen_path(dataset, pool, seed)) as previous:
            train, valid, test = (previous[f'{part}_indices'] for part in ('train', 'val', 'test'))
    else:
        x, y, _ = load_extra(dataset, inputs)
        train, valid, test = split_indices(y, seed)
    folder = cache / f'{dataset}__{pool}__{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    hard_path, soft_path = folder / 'predictions.npz', folder / 'probabilities.npz'
    if hard_path.is_file() and soft_path.is_file():
        return hard_path, soft_path
    models, validation_predictions, test_predictions = fit_pool_predictions(x, y, train, valid, test, pool, seed)
    classes = np.unique(y)[::-1]
    probabilities = aligned_probabilities(models, x[test], classes)
    np.testing.assert_allclose(probabilities.sum(axis=2), 1., atol=1e-10, rtol=0)
    np.savez_compressed(hard_path, val_predictions=validation_predictions, test_predictions=test_predictions,
                        val_labels=y[valid], test_labels=y[test], train_indices=train, val_indices=valid, test_indices=test)
    np.savez_compressed(soft_path, classes=classes, probabilities=probabilities)
    return hard_path, soft_path


def run_case(dataset, pool, seed, inputs, cache):
    start = perf_counter()
    core_dataset = dataset in DATASETS
    with threadpool_limits(limits=1):
        hard_path, soft_path = load_or_fit_voting_pool(dataset, pool, seed, inputs, cache)
        if core_dataset:
            case = json.loads((FORMAL / f'{hard_path.parent.name}.json').read_bytes())
        else:
            case = evaluate(dataset, seed, pool=pool, native=False, predictions_dir=cache)
        with np.load(hard_path) as hard, np.load(soft_path) as soft:
            if core_dataset:
                with np.load(frozen_path(dataset, pool, seed)) as previous:
                    for key in hard.files:
                        np.testing.assert_array_equal(hard[key], previous[key])
            labels, test_predictions = hard['test_labels'], hard['test_predictions']
            classes, probabilities = soft['classes'], soft['probabilities']
            np.testing.assert_allclose(probabilities.sum(axis=2), 1., atol=1e-10, rtol=0)
            indicators = (test_predictions[:, :, None] == classes).astype(np.int64)
            rows = []
            for rating in case['records']:
                members = np.asarray(rating['members'])
                subset = {key: rating[key] for key in ('method', 'repeat', 'k', 'selected')}
                for rule, metrics in aggregate_scores(indicators, probabilities, classes, labels, members):
                    if rule == 'hard':
                        original = [rating[key] for key in ('test_accuracy', 'balanced_accuracy', 'test_brier')]
                        np.testing.assert_allclose([metrics[key] for key in METRICS], original, rtol=0, atol=1e-12)
                    rows.append({'dataset': dataset, 'pool': pool, 'seed': seed, **subset, 'voting': rule, **metrics})
    print(hard_path.parent.name, f'{perf_counter() - start:.1f}s', flush=True)
    return rows, None if core_dataset else case


def verify_coverage(table, datasets, seeds):
    keys = ['dataset', 'pool', 'seed', 'method', 'repeat', 'k', 'voting']
    records = [(method, repeat, k, rule) for method in QUALITY_METHODS
               for repeat in range(RANDOM_REPEATS if method == 'random' else 1)
               for k in ((100,) if method == 'full' else BUDGETS) for rule in VOTING]
    expected = {(*case, *record) for case in product(datasets, POOLS, seeds) for record in records}
    actual = set(table[keys].itertuples(index=False, name=None))
    if len(actual) != len(table) or expected != actual:
        raise ValueError(f'Voting grid mismatch: {len(expected - actual)} missing, {len(actual - expected)} extra, '
                         f'{len(table) - len(actual)} duplicate')
    decisions = table.groupby(keys[:5]).selected.sum()
    if not decisions.eq(len(VOTING)).all() or not table.groupby(keys[:-1]).selected.nunique().eq(1).all():
        raise ValueError('Expected exactly one identical validation-selected budget for each rule')


def summarize(table, out):
    table.to_csv(out / 'scores.csv', index=False)
    keys = ['dataset', 'pool', 'voting', 'method']
    fixed = table.groupby([*keys, 'k', 'seed'])[list(METRICS)].mean()
    fixed.groupby(level=[*keys, 'k']).agg(['mean', 'std']).to_csv(out / 'fixed_summary.csv')
    selected = table[table.selected].groupby([*keys, 'seed'])[[*METRICS, 'k']].mean()
    selected.groupby(level=keys).agg(['mean', 'std']).to_csv(out / 'validation_selected_summary.csv')
    votes = fixed.unstack('voting')
    baseline = votes.xs('hard', axis=1, level='voting')
    delta = {'soft': votes.xs('soft', axis=1, level='voting') - baseline}
    paired = pd.concat(delta, names=['voting'])
    paired.to_csv(out / 'paired_minus_hard.csv')
    paired.groupby(level=[*keys, 'k']).agg(['mean', 'std']).to_csv(out / 'paired_summary.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=ROOT / 'build/voting-inputs')
    parser.add_argument('--cache', type=Path, default=ROOT / 'build/voting-pools')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/final/voting')
    parser.add_argument('--datasets', nargs='+', choices=(*DATASETS, *EXTRA_DATA), default=(*DATASETS, *EXTRA_DATA))
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    start = perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    meta = [load_extra(data, args.inputs)[2] for data in args.datasets if data in EXTRA_DATA]
    cases = list(product(args.datasets, POOLS, args.seeds))
    datasets, pools, seeds = zip(*cases, strict=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:
        rows = []
        for scores, case in workers.map(run_case, datasets, pools, seeds, repeat(args.inputs), repeat(args.cache)):
            rows.extend(scores)
            if case is not None:
                write_case(args.output / 'new_datasets', case)
    table = pd.DataFrame(rows)
    verify_coverage(table, args.datasets, args.seeds)
    summarize(table, args.output)
    manifest = {'cases': len(cases), 'prediction_jobs': args.jobs, 'threads_per_job': 1, 'seeds': args.seeds,
                'new_datasets': meta, 'datasets': args.datasets, 'pools': POOLS, 'numpy': np.__version__,
                'sklearn': sklearn.__version__, 'seconds': perf_counter() - start,
                'methods': QUALITY_METHODS, 'voting': VOTING, 'fixed_budgets': BUDGETS, 'full_budget': 100,
                'random_repeats': RANDOM_REPEATS, 'score_rows': len(table), 'grid_verified': True,
                'voting_definition': {'hard': 'Uniform class-label votes', 'soft': 'Uniform mean of predict_proba'},
                'selection': 'All voting rules share the hard-vote selected members and validation-selected budget.'}
    (args.output / 'run.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
