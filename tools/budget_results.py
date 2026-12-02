"""Verify frozen-pool outcomes and summarize test quality across budgets."""

import json
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.prepare_pools import DATASET_NAMES as DATASETS, load_pen_digits
from pool_ensemble.data import load_data
from experiments.cases import (
    BUDGETS,
    COMPARISON_BUDGET,
    BUDGET_RESULTS as OUT,
    METHOD_NAMES as LABELS,
    QUALITY_METHODS,
    RANDOM_REPEATS,
    RESULTS,
    SEEDS,
    TIMED_METHODS,
    VALIDATION_BUDGETS,
    read_predictions,
    verified_prediction_path,
)
from pool_ensemble.selection import vote


COLORS = dict(
    zip(
        QUALITY_METHODS,
        ('#99948f', '#bbb3a9', '#69747b', '#31475a', '#3c7a9a', '#a67531', '#657d58', '#8b2d44'),
    )
)
MARKERS = {'top_k': 'x', 'forward': 'o', 'drep': 'v', 'comp': 's', 'mrmr': '^', 'macro': 'D'}
METRICS = ('balanced_accuracy', 'test_accuracy')
BUDGET_FIGURE_STYLE = {
    'font.family': 'DejaVu Sans',
    'font.size': 11.5,
    'pdf.fonttype': 42,
    'axes.spines.top': False,
    'axes.spines.right': False,
}


def audit_budget_results():
    metadata = json.loads((OUT / 'run.json').read_text(encoding='utf-8'))
    assert tuple(metadata['budgets']) == BUDGETS
    assert tuple(metadata['validation_budgets']) == VALIDATION_BUDGETS
    cases = [
        json.loads(path.read_text(encoding='utf-8')) for path in sorted((OUT / 'cases').glob('*.json'))
    ]
    assert len(cases) == len(DATASETS) * len(SEEDS)
    assert {(c['dataset'], c['seed']) for c in cases} == {(d, s) for d in DATASETS for s in SEEDS}
    metrics, times = [], []
    for case in cases:
        keys = {k: case[k] for k in ('dataset', 'seed')}
        p, y, test, truth = read_predictions(verified_prediction_path(case))
        expected = {
            (method, repeat, k)
            for method in QUALITY_METHODS
            for repeat in range(RANDOM_REPEATS if method == 'random' else 1)
            for k in ((len(p),) if method == 'full' else BUDGETS)
        }
        observed = {(row['method'], row['repeat'], row['k']) for row in case['records']}
        assert observed == expected and len(case['records']) == len(expected)
        groups = [truth == label for label in np.unique(truth)]
        for row in case['records']:
            ids = row['members']
            assert len(ids) == len(set(ids)) == row['k']
            assert int(np.count_nonzero(vote(p[ids]) != y)) == row['validation_errors']
            success = vote(test[ids]) == truth
            assert np.isclose(success.mean(), row['test_accuracy'])
            assert np.isclose(
                np.mean([success[g].mean() for g in groups]), row['balanced_accuracy']
            )
            metrics.append({**keys, 'prediction_file': case['prediction_file'], **row})
        assert set(case['paths']) == set(TIMED_METHODS)
        assert all(len(set(path)) == len(path) == max(BUDGETS) for path in case['paths'].values())
        expected_timings = 120 if case['seed'] in SEEDS[:5] else 30
        assert len(case['timings']) == expected_timings
        for row in case['timings']:
            assert row['seconds'] > 0
            times.append({**keys, **row})
    return pd.DataFrame(metrics), pd.DataFrame(times)


def save(fig, name):
    outfile = RESULTS / 'figures' / f'{name}.pdf'
    fig.savefig(outfile, bbox_inches='tight', pad_inches=0.06, facecolor='white')
    plt.close(fig)


def plot_datasets():
    rng = np.random.default_rng(2026)
    with plt.rc_context(
        {'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False}
    ):
        fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.5), layout='constrained')
        for ax, dataset, xlabel, ylabel in (
            (axes[0], 'breast_cancer', 'Mean radius', 'Mean texture'),
            (axes[1], 'dry_bean', 'Area', 'Perimeter'),
        ):
            features, labels = load_data(dataset)
            subset = rng.choice(len(labels), min(320, len(labels)), replace=False)
            ax.scatter(
                features[subset, 0],
                features[subset, 1],
                c=labels[subset],
                cmap='tab10',
                s=11,
                alpha=0.64,
                linewidths=0,
            )
            ax.set(xlabel=xlabel, ylabel=ylabel, title=DATASETS[dataset])
            ax.locator_params(nbins=4)
        features, labels, _ = load_pen_digits()
        for digit, offset, color in ((1, 0, '#765c79'), (4, 105, '#46657d'), (7, 210, '#8b2e46')):
            points = features[np.flatnonzero(labels == digit)[3]].reshape(8, 2)
            axes[2].plot(points[:, 0] + offset, points[:, 1], '-o', color=color, ms=4)
        axes[2].set(title='Pen Digits', aspect='equal', xticks=[], yticks=[])
        for spine in axes[2].spines.values():
            spine.set_visible(False)
        fig.savefig(RESULTS / 'figures' / 'datasets.pdf', bbox_inches='tight', pad_inches=0.06)
        plt.close(fig)


def plot_budget_curves(cases, metric):
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.35), layout='constrained')
    averages = cases.groupby(['dataset', 'method', 'k'])[metric].mean() * 100
    for ax, (dataset, title) in zip(axes, DATASETS.items()):
        for method in QUALITY_METHODS:
            values = averages.loc[dataset, method]
            if method == 'full':
                ax.axhline(
                    values.iloc[0], color=COLORS[method], lw=1.1, ls=':', label='Full (K=100)'
                )
            else:
                ax.plot(
                    values.index,
                    values,
                    label=LABELS[method],
                    color=COLORS[method],
                    lw=2.2 if method == 'macro' else 1.25,
                    ms=4.0,
                    marker=MARKERS.get(method),
                    linestyle='--' if method == 'random' else '-',
                    zorder=4 if method == 'macro' else 2,
                )
        ax.set(title=title, xlabel='Members K', xticks=BUDGETS, xlim=(0.5, max(BUDGETS) + 1))
        ax.grid(axis='y', alpha=0.16)
    axes[0].set_ylabel('Balanced accuracy (%)' if metric == 'balanced_accuracy' else 'Accuracy (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc='outside lower center',
        ncols=8,
        frameon=False,
        fontsize=10,
        columnspacing=1.2,
        handletextpad=0.44,
    )
    save(fig, 'balanced_accuracy_by_budget' if metric == 'balanced_accuracy' else 'accuracy_by_budget')


def paired(frame):
    pairs = frame[frame.method.isin(['comp', 'macro'])].pivot(
        index=['dataset', 'seed'], columns='method', values=list(METRICS)
    )
    return 100 * (pairs.xs('macro', axis=1, level=1) - pairs.xs('comp', axis=1, level=1))


def plot_paired(fixed, selected):
    fig, axes = plt.subplots(
        1, 2, figsize=(9.8, 2.78), sharey=True, sharex=True, layout='constrained'
    )
    for ax, frame, title in zip(
        axes, (fixed, selected), (f'Fixed K = {COMPARISON_BUDGET}', 'K chosen on validation')
    ):
        for i, dataset in enumerate(DATASETS):
            vals = frame.loc[dataset, 'balanced_accuracy'].to_numpy()
            ax.scatter(
                vals,
                i + np.linspace(-0.16, 0.16, len(vals)),
                s=24,
                color='#9e6e7c',
                alpha=0.6,
                zorder=3,
            )
            ax.plot([vals.min(), vals.max()], [i, i], color='#d2b1bc', lw=1.6)
            ax.scatter(
                vals.mean(),
                i,
                marker='D',
                s=49,
                color=COLORS['macro'],
                edgecolor='white',
                lw=0.65,
                zorder=4,
            )
        ax.axvline(0, color='#90888b', ls='--', lw=1)
        ax.set(
            title=title,
            xlabel='Difference in balanced accuracy (pp)',
            yticks=range(len(DATASETS)),
            yticklabels=list(DATASETS.values()),
        )
        ax.grid(axis='x', alpha=0.16)
    axes[0].invert_yaxis()
    save(fig, 'macro_comp_paired')


def speed_data(times):
    medians = (
        times.groupby(['dataset', 'seed', 'method', 'm', 'k_max', 'backend'])
        .seconds.median()
        .unstack()
    )
    return (medians.numpy / medians.cpp).rename('speed')


def summarize_budget_results(raw, times):
    per_seed = raw.groupby(['dataset', 'seed', 'method', 'k'], as_index=False)[list(METRICS)].mean()
    chosen = (
        raw[raw.selected]
        .groupby(['dataset', 'seed', 'method'], as_index=False)[list(METRICS) + ['k']]
        .mean()
    )
    fixed, selected = paired(per_seed[per_seed.k == COMPARISON_BUDGET]), paired(chosen)
    speed = speed_data(times)
    with plt.rc_context(BUDGET_FIGURE_STYLE):
        for metric in METRICS:
            plot_budget_curves(per_seed, metric)
        plot_paired(fixed, selected)
    per_seed.groupby(['dataset', 'method', 'k'])[list(METRICS)].agg(['mean', 'std']).to_csv(
        OUT / 'budget_summary.csv'
    )
    chosen.groupby(['dataset', 'method'])[list(METRICS) + ['k']].agg(['mean', 'std']).to_csv(
        OUT / 'validation_chosen_summary.csv'
    )
    speed.groupby(['dataset', 'method', 'm', 'k_max']).agg(['median', 'min', 'max']).to_csv(
        OUT / 'speed_summary.csv'
    )
    for name, frame in [(f'fixed_{COMPARISON_BUDGET}', fixed), ('validation_chosen', selected)]:
        frame.groupby('dataset').agg(['mean', 'std']).to_csv(OUT / f'paired_{name}.csv')
    meta = json.loads((OUT / 'run.json').read_text(encoding='utf-8'))
    stats = {
        'Seeds': len(SEEDS),
        'Cases': meta['cases'],
        'Rows': len(raw),
        'RawTimings': len(times),
        'Wall': f"{meta['wall_seconds']:.0f}",
        'ComparisonK': COMPARISON_BUDGET,
        'MaxK': max(BUDGETS),
    }
    dry_bean = (
        per_seed[per_seed.dataset == 'dry_bean'].groupby(['method', 'k']).balanced_accuracy.mean()
    )
    for method, label in [('random', 'Random'), ('macro', 'Macro')]:
        for k, endpoint in [(min(BUDGETS), 'First'), (max(BUDGETS), 'Last')]:
            stats[f'Dry{label}{endpoint}'] = f'{100 * dry_bean.loc[method, k]:.2f}'
    for name, frame in [('Fixed', fixed), ('Selected', selected)]:
        ba = frame.balanced_accuracy
        for field, average in [('BA', ba.mean()), ('Accuracy', frame.test_accuracy.mean())]:
            stats[name + field] = '0.00' if abs(average) < 0.005 else f'{average:+.2f}'
        stats.update(
            {
                name + 'Win': int((ba > 1e-9).sum()),
                name + 'Loss': int((ba < -1e-9).sum()),
                name + 'Tie': int((ba.abs() <= 1e-9).sum()),
            }
        )
    for method, macro in [('drep', 'Drep'), ('comp', 'Comp'), ('macro', 'Macro')]:
        ratios = speed.xs((method, 100, max(BUDGETS)), level=('method', 'm', 'k_max'))
        stats[macro + 'Speed'] = f'{ratios.median():.2f}'
        stats[macro + 'Faster'] = int((ratios > 1).sum())
    for dataset, suffix in [
        ('breast_cancer', 'Breast'),
        ('dry_bean', 'Dry'),
        ('pen_digits', 'Pen'),
    ]:
        stats['Fixed' + suffix] = f'{fixed.xs(dataset).balanced_accuracy.mean():+.2f}'
    authors = json.loads((OUT / 'baseline_rule_audit.json').read_text(encoding='utf-8'))
    drep = authors['drep']
    stats.update(
        {
            'AuthorDrepCases': drep['author_matlab_cases'],
            'AuthorCompCases': authors['comp']['independent_reference_matches'],
            'DrepTiePathMatches': drep['matches_only_tie_changed_first_11'],
            'DrepTieBA': f"{drep['tie_free_test_balanced_change_pp']:+.2f}",
        }
    )
    if drep['author_matlab_cases']:
        stats.update(
            {
                'AuthorDrepRepeated': drep['repeated_first_11'],
                'AuthorDrepUnique': f"{drep['unique_first_11_median']:.0f}",
            }
        )
    else:
        stats.update(AuthorDrepRepeated='--', AuthorDrepUnique='--')
    (OUT / 'audit.json').write_text(json.dumps(stats, indent=2) + '\n', encoding='utf-8')
    (RESULTS / 'tables' / 'budget_numbers.tex').write_text(
        ''.join(rf'\newcommand{{\V{k}}}{{{v}}}' + '\n' for k, v in stats.items()), encoding='utf-8'
    )
    print(stats)
