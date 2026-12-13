"""Regenerate final experiment tables and figures from recorded results."""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

from experiments.cases import BUDGETS, REPEATS, RESULTS, SEEDS
from experiments.prepare_pools import DATASET_NAMES, ROOT

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


FINAL = RESULTS / 'final'
DATASETS = tuple(DATASET_NAMES.items())
METHODS = [('random', 'Random'), ('top_k', 'Top-K'), ('forward', 'Forward'), ('drep', 'DREP'),
           ('comp', 'COMP'), ('mrmr', 'mRMR'), ('macro', 'Macro-COMP'), ('brier', 'Brier'), ('full', 'Full')]


def write_classification(scores, output):
    grouped = scores[scores.selected].groupby(['dataset', 'pool', 'seed', 'method']).test_accuracy.mean()
    chosen = grouped.groupby(level=['dataset', 'pool', 'method']).mean()
    rows = [r'\begin{tabular}{llrrrrrrrrr}\toprule',
            ' & '.join(['数据', '模型池', *(label for _, label in METHODS)]) + r' \\ \midrule']
    for dataset, label in DATASETS:
        for pool, pool_label in [('heterogeneous', '异质'), ('bagging', '同质')]:
            values = [f'{100 * chosen[dataset, pool, method]:.2f}' for method, _ in METHODS]
            rows.append(' & '.join([label, pool_label, *values]) + r' \\')
    rows.extend([r'\bottomrule', r'\end{tabular}'])
    (output / 'final_quality_table.tex').write_text('\n'.join(rows) + '\n', encoding='utf-8')

    seed_means = scores.groupby(['dataset', 'pool', 'method', 'k', 'seed']).balanced_accuracy.mean()
    curves = seed_means.groupby(level=['dataset', 'pool', 'method', 'k']).mean()
    colors = ['#7c7c7c', '#6267a0', '#37806f', '#ba8b40', '#986761', '#40739b', '#682079', '#a42541', '#424242']
    fig, panels = plt.subplots(2, 3, figsize=(9, 3.45), sharex=True, sharey='col')
    for j, (dataset, name) in enumerate(DATASETS):
        for i, pool in enumerate(('heterogeneous', 'bagging')):
            ax = panels[i, j]
            for (method, label), color in zip(METHODS, colors, strict=True):
                values = curves[dataset, pool, method]
                if method == 'full':
                    ax.axhline(values.iloc[0], color=color, linestyle='--', linewidth=.9, label=label)
                else:
                    ax.plot(values.index, values, color=color, linewidth=1.8 if method == 'brier' else 1.0,
                            marker='o', markersize=2.5, label=label)
            ax.tick_params(labelsize=8)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_xticks([1, 10, 25, 40])
            ax.grid(axis='y', alpha=.2)
            ax.spines[['top', 'right']].set_visible(False)
            if i == 0:
                ax.set_title(name, fontsize=9)
            if j == 0:
                ax.set_ylabel('Heterogeneous' if i == 0 else 'CART bagging', fontsize=8)
    fig.supxlabel('Number of selected members', y=.12, fontsize=8.5)
    handles, labels = panels[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=9, frameon=False, fontsize=7, columnspacing=.9)
    fig.subplots_adjust(left=.08, right=.985, bottom=.21, top=.91, wspace=.18, hspace=.18)
    fig.savefig(output / 'figures/final_balanced_curves.pdf')
    plt.close(fig)


def write_report_table(path, columns, headings, rows):
    lines = [rf'\begin{{tabular}}{{{columns}}}\toprule', ' & '.join(headings) + r' \\ \midrule']
    lines.extend(' & '.join(row) + r' \\' for row in rows)
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_conflict_chart(scores, output):
    conflicts = scores.query(
        "protocol == 'crossfit' and panel == 'availability' and k == 5 "
        "and scope == 'complete_strongest_vs_plurality'"
    ).set_index(['dataset', 'method'])
    bars = []
    for dataset, label, y in [('gpqa', 'GPQA', 1), ('mmlu_pro', 'MMLU-Pro', 0)]:
        strongest = conflicts.loc[(dataset, 'strongest')]
        total, first = int(strongest.n), int(strongest.correct)
        second = int(conflicts.loc[(dataset, 'plurality'), 'correct'])
        # When the two answers differ, at most one can be correct.
        bars.append(f'{label}/{y}/{first}/{second}/{total - first - second}/{total}')
    chart = r'''\begin{tikzpicture}[x=11cm,y=.59cm,font=\small]
\foreach \name/\y/\a/\b/\d/\n in {%s}{
  \node[anchor=east] at (0,\y) {\name{}（\n{} 题）};
  \fill[teal!75!black] (0,\y-.39) rectangle (\a/\n,\y+.39);
  \fill[orange!65] (\a/\n,\y-.39) rectangle ({(\a+\b)/\n},\y+.39);
  \fill[black!14] ({(\a+\b)/\n},\y-.39) rectangle (1,\y+.39);
  \node[white] at ({.5*\a/\n},\y) {\a};
  \node at ({(\a+.5*\b)/\n},\y) {\b};
  \node at ({1-.5*\d/\n},\y) {\d};
}
\end{tikzpicture}
''' % ','.join(bars)
    (output / 'report_conflict.tex').write_text(chart, encoding='utf-8')


def write_report_assets(output):
    (output / 'figures').mkdir(parents=True, exist_ok=True)
    write_classification(pd.read_csv(FINAL / 'classification/accuracy.csv'), output)

    votes = pd.read_csv(FINAL / 'voting/paired_minus_hard.csv')
    settings = votes.groupby(['dataset', 'pool', 'method', 'k']).accuracy.mean().round(12)
    by_seed = votes[votes.k == 25].groupby(['dataset', 'pool', 'seed'])[['accuracy', 'brier']].mean()
    at_25 = by_seed.groupby(['dataset', 'pool']).agg(['mean', 'std'])
    datasets = [*DATASETS, ('spambase', 'Spambase'), ('wine_quality_red', 'Wine Quality Red')]
    rows = []
    for dataset, name in datasets:
        bagging = at_25.loc[dataset, 'bagging']
        heterogeneous = at_25.loc[dataset, 'heterogeneous']
        rows.append([name, *(rf'${100 * pool["accuracy", "mean"]:+.2f}\pm{100 * pool["accuracy", "std"]:.2f}$'
                             for pool in (bagging, heterogeneous)),
                     f'{bagging["brier", "mean"]:+.4f}', f'{heterogeneous["brier", "mean"]:+.4f}'])
    write_report_table(output / 'report_voting.tex', 'lrrrr',
                       ('数据集', '同质 $\\Delta$Acc', '异质 $\\Delta$Acc',
                        '同质 $\\Delta$Brier', '异质 $\\Delta$Brier'), rows)

    answer_scores = pd.read_csv(FINAL / 'llm_disagreement/summary.csv')
    write_conflict_chart(answer_scores, output)
    main_results = (answer_scores.query("panel == 'availability' and k == 5 and scope == 'all_present'")
                    .set_index(['protocol', 'dataset', 'method']).sort_index())
    groups = [('crossfit', 'gpqa', 'GPQA 五折'), ('crossfit', 'mmlu_pro', 'MMLU-Pro 五折'),
              ('crossfit', 'math_hard', 'MATH-Hard 五折'),
              ('transfer_from_gpqa', 'mmlu_pro', r'GPQA $\to$ MMLU-Pro'),
              ('transfer_from_mmlu_pro', 'gpqa', r'MMLU-Pro $\to$ GPQA')]
    methods = ['strongest', 'plurality', 'accuracy_weighted', 'coerror_adjusted', 'full_ranker', 'oracle']
    rows = []
    for protocol, dataset, label in groups:
        score = main_results.loc[(protocol, dataset), :]
        rows.append([label, str(score.n.iloc[0]), *score.loc[methods, 'correct'].astype(str)])
    write_report_table(output / 'report_disagreement.tex', 'lrrrrrrr',
                       ('留出数据', '题数', '最强成员', '多数票', '准确率加权', '共同错答修正', '完整重排', '候选上限'), rows)

    timing = pd.read_csv(FINAL / 'llm_disagreement/timing_summary.csv').set_index(['k', 'batch'])
    rows = [(f'{batch:,}', f'{1e6 * row.python:,.0f}', f'{1e6 * row.numpy:,.0f}',
             f'{row.python_over_numpy:.2f}') for batch, row in timing.loc[5].iterrows()]
    write_report_table(output / 'report_disagreement_timing.tex', 'rrrr',
                       ('题数', 'Python（微秒）', 'NumPy（微秒）', 'Python / NumPy'), rows)

    macros = dict(ReportVoteHigher=(settings > 0).sum(), ReportVoteLower=(settings < 0).sum(),
                  ReportVoteTie=(settings == 0).sum())
    code = ''.join(f'\\newcommand{{\\{key}}}{{{value}}}\n' for key, value in macros.items())
    (output / 'report_extension_numbers.tex').write_text(code, encoding='utf-8')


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
        or set(timings.dataset) != set(DATASET_NAMES)
    ):
        raise ValueError(f'Incomplete or invalid timing evidence for {experiment}')
    return groups.median().unstack('backend') / 1e6, len(timings)


def write_selector_speed_table(path, base):
    methods = ('mrmr', 'drep', 'forward')
    labels = ('mRMR', 'DREP', 'Forward')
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
    rows.append(r'\bottomrule\end{tabular}')
    path.write_text('\n'.join(rows) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'build/final-report-assets')
    args = parser.parse_args()
    write_report_assets(args.output)
    direct, _ = selector_times('selectors', 10)
    write_selector_speed_table(args.output / 'selector_speed_table.tex',
                               direct.xs(('dry_bean', 40), level=('dataset', 'k')))


if __name__ == '__main__':
    main()
