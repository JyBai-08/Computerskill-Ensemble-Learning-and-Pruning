"""Verify the frozen experiments and regenerate their tables and figures."""

import argparse
import json
import subprocess
import sys
import numpy as np
import pandas as pd

from tools.budget_results import (
    DATASETS,
    LABELS,
    audit_budget_results,
    paired,
    plot_datasets,
    speed_data,
    summarize_budget_results,
)
from experiments.cases import (
    BUDGETS,
    COMPARISON_BUDGET,
    REPEATS,
    RESULTS,
    SEEDS,
    STOPPING_RESULTS,
    TIMED_METHODS,
    VALIDATION_BUDGETS,
    read_predictions,
    verified_prediction_path,
)
from experiments.time_python import write_timing_table
import matplotlib.pyplot as plt
from pool_ensemble.data import load_data
from pool_ensemble.selection import vote
from experiments.prepare_pools import ROOT


def audit_stopping():
    cases = [
        json.loads(p.read_text(encoding='utf-8'))
        for p in sorted((STOPPING_RESULTS / 'cases').glob('*.json'))
    ]
    assert len(cases) == len(DATASETS) * len(SEEDS)
    assert {(c['dataset'], c['seed']) for c in cases} == {(d, s) for d in DATASETS for s in SEEDS}
    values, timings = [], []
    pairs = {(method, policy) for method in ('comp', 'macro') for policy in ('scan', 'early')}
    for case in cases:
        fields = {k: case[k] for k in ('dataset', 'seed')}
        p, y, test, truth = read_predictions(verified_prediction_path(case))
        assert {(r['method'], r['policy']) for r in case['adaptive']} == pairs
        for r in case['adaptive']:
            ids = r['members']
            assert len(set(ids)) == len(ids) == r['k'] <= r['evaluated'] <= len(p)
            if r['policy'] == 'scan':
                assert r['evaluated'] == len(p)
            for labels, pred, metric in [
                (y, p, 'validation_balanced_accuracy'),
                (truth, test, 'balanced_accuracy'),
            ]:
                correct = vote(pred[ids]) == labels
                recalls = [correct[labels == label].mean() for label in np.unique(labels)]
                assert np.isclose(np.mean(recalls), r[metric])
                if metric == 'balanced_accuracy':
                    assert np.isclose(correct.mean(), r['test_accuracy'])
            values.append({**fields, **r})
        keys = {(r['method'], r['k_max'], r['backend'], r['repeat']) for r in case['timings']}
        expected = {
            (m, k, b, i)
            for m in TIMED_METHODS
            for k in BUDGETS
            for b in ('numpy', 'cpp')
            for i in range(REPEATS)
        }
        assert keys == expected and len(case['timings']) == len(expected)
        assert all(r['seconds'] > 0 and r['m'] == len(p) for r in case['timings'])
        timings.extend({**fields, **r} for r in case['timings'])
    return pd.DataFrame(values), pd.DataFrame(timings)


def write_tex(name, lines):
    (RESULTS / 'tables' / name).write_text('\n'.join(lines) + '\n', encoding='utf-8')


def accuracy_table(raw):
    methods = ('random', 'top_k', 'forward', 'drep', 'comp', 'mrmr', 'macro')
    keys = ['dataset', 'seed', 'method', 'repeat']
    eligible = raw[raw.k.isin(VALIDATION_BUDGETS) | (raw.method == 'full')]
    chosen = raw[raw.selected]
    expected = eligible.sort_values(['validation_errors', 'k']).drop_duplicates(keys)
    assert expected.set_index(keys).k.sort_index().equals(chosen.set_index(keys).k.sort_index())
    grouped = chosen.groupby(['dataset', 'seed', 'method']).test_accuracy.mean()
    means = grouped.groupby(['dataset', 'method']).mean() * 100
    lines = [
        r'\begin{tabular}{@{}l*{7}{r}|r@{}}\toprule',
        '数据集 & ' + ' & '.join(LABELS[m] for m in methods) + r' & Full \\ \midrule',
    ]
    for dataset, title in DATASETS.items():
        values = [round(means[dataset, method], 2) for method in methods]
        entries = [rf'\textbf{{{v:.2f}}}' if v == max(values) else f'{v:.2f}' for v in values]
        entries.append(f"{means[dataset, 'full']:.2f}")
        lines.append(title + ' & ' + ' & '.join(entries) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    write_tex('accuracy.tex', lines)

    example = chosen[(chosen.dataset == 'breast_cancer') & (chosen.seed == SEEDS[0])].set_index(
        'method'
    )
    return {
        'ExampleCompK': int(example.loc['comp', 'k']),
        'ExampleTopK': int(example.loc['top_k', 'k']),
    }


def macro_comp_comparison(raw):
    gains = pd.concat({k: paired(raw[raw.k == k]).balanced_accuracy for k in BUDGETS}, axis=1)
    means = gains.groupby(level='dataset').mean().reindex(DATASETS)
    means.index = list(DATASETS.values())
    rows = [
        r'\newcommand{\MacroComparisonTable}{%',
        r'\begin{tabular*}{.84\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule',
        '数据集 & ' + ' & '.join(rf'$K={k}$' for k in BUDGETS) + r' \\ \midrule',
    ]
    for dataset, row in means.iterrows():
        cells = [f'{x:+.2f}' if abs(x) >= 0.005 else '0.00' for x in row]
        rows.append(dataset + ' & ' + ' & '.join(cells) + r' \\')
    rows.extend([r'\bottomrule', r'\end{tabular*}}'])

    # Compare class recalls within the same seed and rank class sizes on the training split.
    dataset, budget = 'dry_bean', 10
    _, dataset_labels = load_data(dataset)
    examples = raw[
        (raw.dataset == dataset) & (raw.k == budget) & raw.method.isin(['comp', 'macro'])
    ]
    recall_gains = []
    for _, group in examples.groupby('seed'):
        with np.load(ROOT / group.prediction_file.iat[0]) as frozen:
            train_labels = dataset_labels[frozen['train_indices']]
            labels = frozen['test_labels']
            predictions = frozen['test_predictions']
        classes, sizes = np.unique(train_labels, return_counts=True)
        classes = classes[np.argsort(sizes, kind='stable')]
        recalls = {}
        for record in group.itertuples():
            correct = vote(predictions[record.members]) == labels
            recalls[record.method] = np.array([correct[labels == c].mean() for c in classes])
            assert np.isclose(recalls[record.method].mean(), record.balanced_accuracy)
        recall_gains.append(100 * (recalls['macro'] - recalls['comp']))
    class_gains = np.asarray(recall_gains)
    rows.extend(
        [
            rf'\newcommand{{\MacroTenModelGain}}{{{gains[budget].mean():.2f}}}',
            rf'\newcommand{{\DryBeanSmallerClassGain}}{{{class_gains[:, :3].mean():.2f}}}',
            rf'\newcommand{{\DryBeanOtherClassGain}}{{{class_gains[:, 3:].mean():.2f}}}',
        ]
    )
    write_tex('macro_comp_comparison.tex', rows)


def ranking_protocol(raw):
    methods = ('comp', 'mrmr', 'top_k')
    restricted = raw[raw.method.isin(methods)]
    first = restricted[restricted.seed.isin(SEEDS[:5])]
    settings = [
        ('five_selected', '5 个种子，验证集选人数', first[first.selected]),
        (
            'five_fixed',
            f'同 5 个种子，固定 {COMPARISON_BUDGET} 位',
            first[first.k == COMPARISON_BUDGET],
        ),
        (
            'fifteen_fixed',
            f'15 个种子，固定 {COMPARISON_BUDGET} 位',
            restricted[restricted.k == COMPARISON_BUDGET],
        ),
        ('fifteen_selected', '15 个种子，验证集选人数', restricted[restricted.selected]),
    ]
    metrics = ['test_accuracy', 'balanced_accuracy']
    comparison = pd.concat(
        {
            key: frame.groupby(['dataset', 'method'])[metrics].mean() * 100
            for key, _, frame in settings
        },
        names=['protocol'],
    )
    comparison.to_csv(STOPPING_RESULTS / 'ranking_protocol.csv')
    lines = [r'\begin{tabular}{@{}lrrr@{}}\toprule', r'比较口径 & COMP & mRMR & Top-K \\ \midrule']
    for key, label, _ in settings:
        scores = [
            round(comparison.loc[(key, 'breast_cancer', m), 'test_accuracy'], 2) for m in methods
        ]
        cells = [rf'\textbf{{{v:.2f}}}' if v == max(scores) else f'{v:.2f}' for v in scores]
        lines.append(label + ' & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    write_tex('ranking_protocol.tex', lines)
    return {
        f'{prefix}{label}': f"{comparison.loc[(key, 'breast_cancer', method), 'test_accuracy']:.2f}"
        for key, prefix in [
            ('five_selected', 'OldBreast'),
            ('five_fixed', 'FiveBreast'),
            ('fifteen_fixed', 'NewBreast'),
            ('fifteen_selected', 'SelectedBreast'),
        ]
        for method, label in [('comp', 'Comp'), ('top_k', 'Top')]
    }


def stopping_table(frame):
    grouped = frame.groupby(['method', 'policy'])
    rows = [
        r'\begin{tabular}{@{}llrrr@{}}\toprule',
        r'选组方法 & 验证策略 & 输出成员数中位数 & 检查前缀数中位数 & 测试平衡准确率 \\ \midrule',
    ]
    for m in ('comp', 'macro'):
        for name, label in [('scan', '检查全部'), ('early', '提前停止')]:
            group = grouped.get_group((m, name))
            fields = [
                LABELS[m],
                label,
                f'{group.k.median():.0f}',
                f'{group.evaluated.median():.0f}',
                rf'{100 * group.balanced_accuracy.mean():.3f}\%',
            ]
            rows.append(' & '.join(fields) + r' \\')
    rows += [r'\bottomrule', r'\end{tabular}']
    write_tex('stopping.tex', rows)
    stats = {}
    for method, macro in [('comp', 'Comp'), ('macro', 'Macro')]:
        scan = grouped.get_group((method, 'scan')).set_index(['dataset', 'seed'])
        early = grouped.get_group((method, 'early')).set_index(['dataset', 'seed'])
        for field in ('balanced_accuracy', 'test_accuracy'):
            suffix = 'BA' if field == 'balanced_accuracy' else 'Acc'
            stats[macro + 'StopDelta' + suffix] = (
                f'{100 * (early[field] - scan[field]).mean():+.2f}'
            )
        stats[macro + 'EarlyK'] = f'{early.k.median():.0f}'
        stats[macro + 'ScannedK'] = f'{scan.k.median():.0f}'
        stats[macro + 'Examined'] = f'{early.evaluated.median():.0f}'
        stats[macro + 'SameK'] = int((early.k == scan.k).sum())
    grouped[['k', 'evaluated', 'balanced_accuracy', 'test_accuracy']].agg(
        ['mean', 'median', 'std']
    ).to_csv(STOPPING_RESULTS / 'stopping_summary.csv')
    return stats


def selector_times(experiment, expected_variants):
    folder = RESULTS / 'timing' / experiment
    timings = pd.read_csv(folder / 'timings.csv')
    verification = pd.read_csv(folder / 'verification.csv')
    keys = ['dataset', 'k', 'method', 'seed', 'backend']
    groups = timings.groupby(keys).nanoseconds
    expected_rows = len(DATASETS) * len(BUDGETS) * len(SEEDS) * expected_variants
    if (
        len(groups) != expected_rows
        or len(verification) != expected_rows
        or not timings.nanoseconds.gt(0).all()
        or not groups.size().eq(REPEATS).all()
        or timings.duplicated(keys + ['repeat']).any()
        or set(groups.size().index) != set(verification.set_index(keys).index)
        or not verification.max_score_error_nats.between(0, 1e-12).all()
        or set(timings.seed) != set(SEEDS)
        or set(timings.k) != set(BUDGETS)
        or set(timings.dataset) != set(DATASETS)
    ):
        raise ValueError(f'Incomplete or invalid timing evidence for {experiment}')
    return groups.median().unstack('backend') / 1e6, len(timings)


def selector_speed_figure():
    direct, _ = selector_times('selectors', 10)
    coverage, coverage_rows = selector_times('comp_macro', 12)
    dry = direct.xs('dry_bean', level='dataset')
    base = dry.xs(40, level='k')
    macro = coverage.xs('macro', level='method')
    comp = coverage.xs('comp', level='method')
    dry_macro = macro.xs(('dry_bean', 40), level=('dataset', 'k'))
    methods = ('mrmr', 'drep', 'forward')
    labels = ('mRMR', 'DREP', 'Forward')
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9), sharey=True, layout='constrained')
    for ax, numerator, denominator, title in zip(
        axes,
        ('python_direct', 'python_optimized'),
        ('python_optimized', 'cpp_optimized'),
        ('1 → 2   Direct to NumPy', '2 → 3   NumPy to C++'),
    ):
        ratios = (dry[numerator] / dry[denominator]).groupby(['method', 'k'])
        for method, label, color, marker in zip(
            methods,
            labels,
            ('#8d3246', '#466678', '#646368'),
            ('o', 's', '^'),
        ):
            q = ratios.quantile([0.25, 0.5, 0.75]).loc[method].unstack()
            ax.plot(BUDGETS, q[0.5], marker=marker, color=color, label=label)
            ax.fill_between(BUDGETS, q[0.25], q[0.75], color=color, alpha=0.13, linewidth=0)
        ax.axhline(1, color='.5', ls='--', lw=1)
        ax.set(
            title=title,
            xlabel='Selected members $K$',
            xticks=BUDGETS,
            yscale='log',
            ylim=(0.72, 28),
        )
        ax.set_yticks([1, 2, 4, 8, 16], labels=['1', '2', '4', '8', '16'])
        ax.grid(axis='y', alpha=0.16)
    axes[0].set_ylabel('Time before / time after (×)')
    axes[1].legend(frameon=False, fontsize=9, loc='upper left')

    original_ratio = (comp.cpp_prior / macro.cpp_optimized).groupby(['dataset', 'k']).median()
    fig.savefig(RESULTS / 'figures' / 'selector_speed.pdf', facecolor='white')
    plt.close(fig)

    rows = [
        '\\begin{tabular}{lrrr}\\toprule',
        r'方法 & 直接实现 & 改进 NumPy & 改进 C++ \\ \midrule',
    ]
    for method, label in zip(methods, labels):
        values = base.loc[method]
        cells = [
            f'{values[col].median():.1f}'
            for col in ('python_direct', 'python_optimized', 'cpp_optimized')
        ]
        rows.append(' & '.join([label, *cells]) + r' \\')
    write_tex('selector_speed.tex', [*rows, r'\bottomrule\end{tabular}'])
    three_stage_rows = (
        direct[['python_direct', 'python_optimized', 'cpp_optimized']].count().sum() * REPEATS
    )
    stats = {'Rows': f'{three_stage_rows:,}', 'MacroRows': f'{coverage_rows:,}'}
    for dataset, name in zip(DATASETS, ('Breast', 'Dry', 'Pen')):
        stats[name] = f'{original_ratio.loc[(dataset, 40)]:.2f}'
    for column, name in zip(
        ('python_direct', 'python_optimized', 'cpp_optimized'), ('Direct', 'NumPy', 'Cpp')
    ):
        stats['Macro' + name] = f'{dry_macro[column].median():.1f}'
    forward = base.loc['forward']
    stats['ForwardStageTwo'] = f'{(forward.python_direct / forward.python_optimized).median():.2f}'
    stats['ForwardStageThree'] = (
        f'{(forward.python_optimized / forward.cpp_optimized).median():.2f}'
    )
    write_tex(
        'selector_speed_numbers.tex',
        [rf'\newcommand{{\Speed{k}}}{{{v}}}' for k, v in stats.items()],
    )


def slide_engineering_comparisons():
    author = RESULTS / 'timing' / 'author'
    paths = pd.read_csv(author / 'mrmr_paths.csv')
    timings = pd.read_csv(author / 'mrmr_timings.csv')
    groups = timings.groupby(['dataset', 'seed', 'k', 'backend']).nanoseconds
    if not groups.size().eq(REPEATS).all() or not timings.nanoseconds.gt(0).all():
        raise ValueError('Incomplete author mRMR timings')
    medians = groups.median().unstack() / 1e6
    macros = []
    measurements = []
    for dataset, label, name in (
        ('dry_bean', 'Dry Bean', 'Dry'),
        ('pen_digits', 'Pen Digits', 'Pen'),
    ):
        verified = paths.loc[(paths.dataset == dataset) & (paths.k == max(BUDGETS))]
        paired = medians.xs((dataset, max(BUDGETS)), level=('dataset', 'k'))
        if (
            len(verified) != len(SEEDS)
            or set(verified.seed) != set(SEEDS)
            or not verified.same_order.eq(True).all()
            or set(paired.index) != set(SEEDS)
        ):
            raise ValueError(f'Incomplete path-equivalence evidence for mRMR on {dataset}')
        older = paired.author_cpp
        newer = paired.project_cpp
        ratio = (older / newer).median()
        measurements.append((label, older.median(), newer.median(), ratio))
        macros.append(rf'\newcommand{{\Mrmr{name}Speed}}{{{ratio:.2f}}}')
    plot_mrmr_author_times(measurements)

    drep, _ = selector_times('drep_openmp', 5)
    plot_drep_openmp(drep)
    dry = drep.xs(('dry_bean', max(BUDGETS), 'drep'), level=('dataset', 'k', 'method'))
    serial_ratio = (dry.cpp_optimized / dry.cpp_path_1).median()
    thread_ratio = (dry.cpp_path_1 / dry.cpp_path_4).median()
    macros.extend(
        [
            rf'\newcommand{{\DrepDrySerial}}{{{serial_ratio:.2f}}}',
            rf'\newcommand{{\DrepDryParallel}}{{{thread_ratio:.2f}}}',
        ]
    )
    write_tex('native_timing_numbers.tex', macros)


def plot_mrmr_author_times(measurements):
    fig, ax = plt.subplots(figsize=(8.2, 1.78), layout='constrained')
    ax.set_xscale('log')
    for index, (label, author, project, ratio) in enumerate(measurements):
        ax.hlines(index, project, author, color='#aba0a1', linewidth=2)
        ax.scatter(author, index, color='#516371', marker='s', s=43, zorder=3)
        ax.scatter(project, index, color='#8d3246', marker='o', s=43, zorder=3)
        ax.annotate(
            f'Project {project:,.1f}',
            (project, index),
            xytext=(0, 6),
            textcoords='offset points',
            ha='center',
            fontsize=10,
            color='#8d3246',
        )
        ax.annotate(
            f'Author {author:,.1f}',
            (author, index),
            xytext=(0, 6),
            textcoords='offset points',
            ha='center',
            fontsize=10,
            color='#516371',
        )
        ax.annotate(
            f'{ratio:.2f}×',
            (np.sqrt(project * author), index),
            xytext=(0, -12),
            textcoords='offset points',
            ha='center',
            fontsize=10,
            color='#32292b',
        )
    ax.set_yticks(range(len(measurements)), [row[0] for row in measurements], fontsize=11)
    ax.set_ylim(len(measurements) - 0.56, -0.53)
    ax.set_xlim(13, 3200)
    ax.set_xticks(
        [20, 50, 100, 200, 500, 1000, 2000], ['20', '50', '100', '200', '500', '1,000', '2,000']
    )
    ax.set_xlabel('Median selection time (ms, log scale)', fontsize=11)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', alpha=0.2)
    ax.spines[['left', 'top', 'right']].set_visible(False)
    fig.savefig(RESULTS / 'figures' / 'mrmr_author_timing.pdf', facecolor='white')
    plt.close(fig)


def plot_drep_openmp(drep):
    verification = pd.read_csv(RESULTS / 'timing' / 'drep_openmp' / 'verification.csv')
    for threads in (1, 2, 4):
        backend = f'cpp_path_{threads}'
        observed = verification.loc[verification.backend == backend, 'threads']
        if (
            len(observed) != len(DATASETS) * len(SEEDS) * len(BUDGETS)
            or not observed.eq(threads).all()
        ):
            raise ValueError(f'Unverified OpenMP team size for {backend}')
    moved = (drep.cpp_optimized / drep.cpp_path_1).groupby(['dataset', 'k']).median()
    fixed = drep.xs(max(BUDGETS), level='k')
    threaded = fixed[['cpp_path_1', 'cpp_path_2', 'cpp_path_4']].rdiv(fixed.cpp_path_1, axis=0)
    threaded = threaded.groupby('dataset').median()
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.7, 2.22), layout='constrained')
    for dataset, color, marker in zip(DATASETS, ('#696777', '#852f45', '#3c6276'), ('s', 'o', '^')):
        style = dict(
            label=DATASETS[dataset], color=color, marker=marker, linewidth=1.7, markersize=4.5
        )
        left.plot(BUDGETS, moved.loc[dataset], **style)
        right.plot([1, 2, 4], threaded.loc[dataset], **style)
    left.set(
        title='A  Full loop in C++',
        xlabel='Selected members',
        ylabel='Per-round / full C++ (×)',
        xticks=BUDGETS,
    )
    right.set(
        title='B  OpenMP at $K=40$',
        xlabel='Threads',
        ylabel='Serial / threaded C++ (×)',
        xticks=[1, 2, 4],
    )
    for ax in (left, right):
        ax.axhline(1, color='.55', ls='--', lw=1)
        ax.grid(axis='y', alpha=0.17)
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, frameon=False, loc='outside upper center', fontsize=9.5)
    fig.savefig(RESULTS / 'figures' / 'drep_openmp_timing.pdf', facecolor='white')
    plt.close(fig)


def build_tables_and_figures():
    (RESULTS / 'figures').mkdir(exist_ok=True)
    (RESULTS / 'tables').mkdir(exist_ok=True)
    raw, budget_timings = audit_budget_results()
    plot_datasets()
    summarize_budget_results(raw, budget_timings)
    python_timings = pd.read_csv(RESULTS / 'timing' / 'python' / 'all_methods.csv')
    write_timing_table(python_timings, RESULTS / 'tables' / 'python_timing.tex')
    adaptive, timings = audit_stopping()
    quartiles = speed_data(timings).groupby(['method', 'k_max']).quantile([.5, .25, .75]).unstack()
    quartiles[[.5, .25, .75]].rename(
        columns={.5: 'median', .25: 'first_quartile', .75: 'third_quartile'}
    ).to_csv(STOPPING_RESULTS / 'speed_by_k_summary.csv')
    stats = stopping_table(adaptive)
    stats.update(accuracy_table(raw))
    macro_comp_comparison(raw)
    stats.update(ranking_protocol(raw))
    selector_speed_figure()
    slide_engineering_comparisons()
    metadata = json.loads((STOPPING_RESULTS / 'run.json').read_text(encoding='utf-8'))
    stats.update(NewTimeRows=len(timings), NewWall=f"{metadata['wall_seconds']:.0f}")
    write_tex('validation_numbers.tex', [rf'\newcommand{{\W{k}}}{{{v}}}' for k, v in stats.items()])
    (STOPPING_RESULTS / 'audit.json').write_text(
        json.dumps(stats, indent=2) + '\n', encoding='utf-8'
    )
    print(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--pdf',
        action='store_true',
        help='Also compile the report and slides in the local course submission',
    )
    args = parser.parse_args()
    compiler = ROOT / 'course' / 'compile_pdfs.py'
    if args.pdf and not compiler.is_file():
        parser.error('--pdf requires the local course submission with its TeX sources')
    build_tables_and_figures()
    if args.pdf:
        subprocess.run([sys.executable, str(compiler)], check=True)


if __name__ == '__main__':
    main()
