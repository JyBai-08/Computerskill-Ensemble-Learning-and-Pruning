"""Evaluate disagreement-aware answer selection with question-level cross-fitting."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.run_disagreement_selection import (BUDGETS, POOL, candidates_for_question,
                                                     disagreement_shape, fit_panel, load_cases)
from experiments.run_reasoning_ensemble import REVISION


DATASETS = ('gpqa', 'mmlu_pro', 'math_hard')
N_FOLDS = 5
SEED = 20261206
RANKERS = ('agreement_ranker', 'strength_ranker', 'length_ranker', 'full_ranker')
POLICIES = ('anchor_only', 'highest_available', 'plurality', 'weighted', *RANKERS, 'oracle')
FEATURES = ('vote_share', 'vote_margin', 'available_share', 'distinct_share', 'anchor_support',
            'mean_support_accuracy', 'max_support_accuracy', 'relative_completion_length')


def question_folds(cases, dataset):
    groups = defaultdict(list)
    for uid, row in cases.items():
        if row['dataset'] == dataset:
            groups[' '.join(row['prompt'].casefold().split())].append(uid)
    keys = sorted(groups, key=lambda key: sha256(f'{SEED}/{key}'.encode()).digest())
    return [sorted(uid for key in keys[i::N_FOLDS] for uid in groups[key]) for i in range(N_FOLDS)]


def answer_features(row, members, accuracy):
    supported = defaultdict(list)
    for model in members:
        value = row['answers'][model]
        if value is not None:
            supported[value].append(model)
    available = sum(map(len, supported.values()))
    lengths = {model: np.log1p(row['tokens'][model]) for group in supported.values() for model in group}
    average_length = np.mean(list(lengths.values())) if lengths else 0.0
    values, features = [], []
    for value, group in supported.items():
        count = len(group)
        opposition = max((len(other) for rival, other in supported.items() if rival != value), default=0)
        reliability = [accuracy[model] for model in group]
        values.append(value)
        features.append((count / available, (count - opposition) / available, available / len(members),
                         len(supported) / len(members), members[0] in group, float(np.mean(reliability)),
                         max(reliability), float(np.mean([lengths[model] for model in group]) - average_length)))
    return values, np.asarray(features, dtype=float).reshape(-1, len(FEATURES))


def fit_rankers(cases, development, members):
    correct = {model: sum(cases[uid]['answers'][model] == cases[uid]['gold'] for uid in development)
               for model in members}
    rows, labels, question_weight = [], [], []
    for uid in development:
        row = cases[uid]
        # The current development question contributes neither to these
        # reliability features nor to the number of observations in their denominator.
        loo = {model: (correct[model] - int(row['answers'][model] == row['gold']) + 1) /
               (len(development) + 1) for model in members}
        values, x = answer_features(row, members, loo)
        if len(values) < 2:
            continue
        rows.extend(x)
        labels.extend(value == row['gold'] for value in values)
        question_weight.extend([1. / len(values)] * len(values))
    fits = []
    if len(set(labels)) == 2:
        subsets = (tuple(range(5)), tuple(range(7)), (0, 1, 2, 3, 4, 7), tuple(range(len(FEATURES))))
        for columns in subsets:
            pipeline = make_pipeline(StandardScaler(), LogisticRegression(C=1., solver='liblinear'))
            pipeline.fit(np.asarray(rows)[:, columns], labels, logisticregression__sample_weight=question_weight)
            fits.append((columns, pipeline))
    statistics = {'disputed_development_questions': round(sum(question_weight)), 'candidate_rows': len(rows),
                  'correct_candidates': sum(labels), 'rankers_fitted': bool(fits)}
    return fits, statistics


def choose(row, members, accuracy, fits):
    original = [row['answers'][model] for model in members]
    highest, plurality, weighted = candidates_for_question(original, [accuracy[model] for model in members])
    values, features = answer_features(row, members, accuracy)
    if len(values) >= 2 and fits:
        ranked = [values[np.argmax(model.decision_function(features[:, columns]))] for columns, model in fits]
    else:
        ranked = [weighted] * len(RANKERS)
    return dict(zip(POLICIES[:-1], [original[0], highest, plurality, weighted, *ranked], strict=True)), values


def evaluate_split(cases, development, test, dataset, protocol, fold):
    accuracy, top, complement, forward = fit_panel(cases, development)
    rows, info = [], []
    for panel, selected in [('top_k', top), ('complement', complement), ('forward_vote', forward)]:
        for k in BUDGETS:
            members = [model for model in top if model in selected[:k]]
            fits, stats = fit_rankers(cases, development, members)
            info.append({'dataset': dataset, 'protocol': protocol, 'fold': fold, 'panel': panel, 'k': k,
                         'members': members, **stats})
            for uid in test:
                row = cases[uid]
                predicted, available = choose(row, members, accuracy, fits)
                predicted['oracle'] = row['gold'] if row['gold'] in available else predicted['highest_available']
                item = {'qid': uid, 'dataset': dataset, 'protocol': protocol, 'fold': fold, 'panel': panel, 'k': k,
                        'gold': row['gold'], 'shape': disagreement_shape([row['answers'][model] for model in members]),
                        'distinct': len(available), 'candidate_answers': json.dumps({m: row['answers'][m] for m in members}),
                        'all_answers_present': all(row['answers'][m] is not None for m in members),
                        'archive_grade_concordant': all((row['answers'][m] == row['gold']) == row['released_grade'][m]
                                                        for m in members),
                        'anchor_tokens': row['tokens'][members[0]], 'panel_tokens': sum(row['tokens'][m] for m in members),
                        'panel_archived_cost': sum(row['spend'][m] for m in members)}
                rows.append({**item, **predicted, **{f'{name}_correct': int(value == row['gold'])
                                                       for name, value in predicted.items()}})
    return rows, info


def summarize(table):
    results = []
    for key, frame in table.groupby(['protocol', 'dataset', 'panel', 'k']):
        disputed = frame[frame.distinct >= 2]
        for split, rows in [('all', frame), ('disputed', disputed),
                            ('disputed_all_parsed', disputed[disputed.all_answers_present])]:
            if rows.empty:
                continue
            rng = np.random.default_rng(SEED)
            samples = rng.integers(len(rows), size=(3000, len(rows)))
            for method in POLICIES:
                correct = rows[f'{method}_correct']
                delta = (correct - rows.highest_available_correct).to_numpy()
                lo, hi = np.quantile(delta[samples].mean(axis=1), [.025, .975])
                results.append(dict(zip(('protocol', 'dataset', 'panel', 'k'), key), scope=split, method=method,
                                    n=len(rows), correct=int(correct.sum()), accuracy=correct.mean(),
                                    gains=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                                    delta=delta.mean(), lower=lo, upper=hi,
                                    mean_output_tokens=rows.anchor_tokens.mean() if method == 'anchor_only'
                                    else rows.panel_tokens.mean()))
    return pd.DataFrame(results)


def audit_data(cases, datasets):
    return pd.DataFrame([{'dataset': dataset, 'model': model,
                          'n': len(rows), 'parsed': sum(row['answers'][model] is not None for row in rows),
                          'correct': sum(row['answers'][model] == row['gold'] for row in rows),
                          'released_correct': sum(row['released_grade'][model] for row in rows),
                          'grade_agreement': sum((row['answers'][model] == row['gold']) == row['released_grade'][model]
                                                 for row in rows)}
                         for dataset in datasets for rows in [[row for row in cases.values() if row['dataset'] == dataset]]
                         for model in POOL])


def ranker_vs_vote(table):
    results = []
    retained = table[(table.panel == 'top_k') & (table.k == 5) & (table.distinct >= 2)]
    for (protocol, dataset), frame in retained.groupby(['protocol', 'dataset']):
        scopes = [('disputed', frame), ('all_answers_present', frame[frame.all_answers_present]),
                  ('archive_grade_concordant', frame[frame.archive_grade_concordant])]
        for scope, rows in scopes:
            if rows.empty:
                continue
            rng = np.random.default_rng(SEED)
            indices = rng.integers(len(rows), size=(3000, len(rows)))
            for policy in RANKERS:
                delta = (rows[f'{policy}_correct'] - rows.plurality_correct).to_numpy()
                low, high = np.quantile(delta[indices].mean(axis=1), [.025, .975])
                results.append({'protocol': protocol, 'dataset': dataset, 'scope': scope,
                                'method': policy, 'n': len(rows), 'gain': int((delta > 0).sum()),
                                'loss': int((delta < 0).sum()), 'delta': delta.mean(), 'lower': low, 'upper': high})
    return pd.DataFrame(results)


def plot_disputed(summary, out):
    import matplotlib

    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    keys = [('crossfit', 'gpqa', 'disputed', 'GPQA / cross-fit'),
            ('crossfit', 'mmlu_pro', 'disputed', 'MMLU-Pro / cross-fit'),
            ('transfer_from_gpqa', 'mmlu_pro', 'disputed', 'MMLU-Pro / transfer'),
            ('transfer_from_gpqa', 'mmlu_pro', 'disputed_all_parsed', 'Transfer / all five parsed')]
    restricted = summary[(summary.panel == 'top_k') & (summary.k == 5)]
    available = [(prot, data, scope, title) for prot, data, scope, title in keys
                 if (restricted.protocol.eq(prot) & restricted.dataset.eq(data) & restricted.scope.eq(scope)).any()]
    if not available:
        return
    methods = ('highest_available', 'plurality', 'agreement_ranker', 'full_ranker', 'oracle')
    labels = ('Strongest available', 'Plurality', 'Agreement ranker', 'Full ranker', 'Candidate oracle')
    colors = ('#667386', '#29688b', '#359384', '#16785b', '#ccd4db')
    fig, panels = plt.subplots(1, len(available), figsize=(3.5 * len(available), 3.45), sharey=True, squeeze=False)
    for ax, (protocol, dataset, scope, title) in zip(panels.ravel(), available, strict=True):
        data = restricted[(restricted.protocol == protocol) & (restricted.dataset == dataset) &
                          (restricted.scope == scope)].set_index('method')
        n = int(data.iloc[0]['n'])
        values = data.loc[list(methods), 'accuracy']
        ax.barh(labels[::-1], values.to_numpy()[::-1], color=colors[::-1], height=.64)
        for i, (label, value) in enumerate(zip(labels[::-1], values.to_numpy()[::-1], strict=True)):
            ax.text(value + .016, i, f'{value:.1%}', va='center', fontsize=8)
        ax.set_title(f'{title}\n{n} disputed questions', loc='left', fontsize=9, pad=9)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlim(0, 1.13)
        ax.set_xticks(np.linspace(0, 1, 5))
        ax.grid(axis='x', color='#e8edf0', zorder=0)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.set_xlabel('Accuracy among disputed questions', fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'disputed_accuracy.png', dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=Path('build/llm-reasoning-source'))
    parser.add_argument('--output', type=Path, default=Path('results/supplement/llm_disagreement_final'))
    parser.add_argument('--datasets', choices=DATASETS, nargs='+', default=DATASETS)
    args = parser.parse_args()
    start = perf_counter()
    cases = load_cases(args.inputs, extended=True)
    folds = {dataset: question_folds(cases, dataset) for dataset in args.datasets}
    records, metadata = [], []
    with threadpool_limits(limits=1):
        for dataset, blocks in folds.items():
            for i, test in enumerate(blocks):
                development = [qid for j, block in enumerate(blocks) if j != i for qid in block]
                scores, panels = evaluate_split(cases, development, test, dataset, 'crossfit', i)
                records.extend(scores)
                metadata.extend(panels)
        if 'gpqa' in folds and 'mmlu_pro' in folds:
            development = [qid for f in folds['gpqa'] for qid in f]
            test = [qid for f in folds['mmlu_pro'] for qid in f]
            scores, panels = evaluate_split(cases, development, test, 'mmlu_pro', 'transfer_from_gpqa', 0)
            records.extend(scores)
            metadata.extend(panels)
    args.output.mkdir(parents=True, exist_ok=True)
    predictions = pd.DataFrame(records)
    assert not predictions.duplicated(['protocol', 'dataset', 'panel', 'k', 'qid']).any()
    predictions.to_csv(args.output / 'predictions.csv', index=False)
    summary = summarize(predictions)
    summary.to_csv(args.output / 'summary.csv', index=False)
    ranker_vs_vote(predictions).to_csv(args.output / 'rankers_vs_plurality.csv', index=False)
    plot_disputed(summary, args.output)
    audit_data(cases, args.datasets).to_csv(args.output / 'parser_audit.csv', index=False)
    manifest = {'source_revision': REVISION, 'seed': SEED, 'models': POOL, 'features': FEATURES, 'folds': folds,
                'panel_choices': metadata, 'sklearn': sklearn.__version__, 'python': platform.python_version(),
                'files': {name: sha256((args.inputs / name).read_bytes()).hexdigest() for name in
                          ('responses.jsonl.gz', 'items_snapshot.json')}, 'wall_seconds': perf_counter() - start}
    (args.output / 'run.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
