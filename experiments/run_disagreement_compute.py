"""Compare answer combiners on existing LLM disagreements and benchmark their kernels."""

import argparse
from collections import defaultdict
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_info, threadpool_limits

from experiments.run_disagreement_final import DATASETS, SEED, choose, fit_rankers, question_folds
from experiments.run_disagreement_selection import BUDGETS, fit_panel, load_cases
from experiments.run_reasoning_ensemble import REVISION


RULES = ('plurality', 'accuracy_weighted', 'coerror_adjusted')
METHODS = ('strongest', *RULES, 'strength_ranker', 'full_ranker', 'oracle')
TOP_LARGE = 8
PANEL_FIELDS = ('protocol', 'dataset', 'panel', 'k')
BOOTSTRAP_REPEATS = 3000


def encode(rows):
    """Encode each candidate in member order and use -1 for an abstention."""
    members = np.full((len(rows), len(rows[0])), -1, dtype=np.int64)
    candidates = []
    for i, row in enumerate(rows):
        order = {}
        for j, answer in enumerate(row):
            if answer is not None:
                members[i, j] = order.setdefault(answer, len(order))
        candidates.append(tuple(order))
    return members, candidates


def fit_coerrors(rows, gold):
    """For each pair, estimate same-wrong / either-wrong on jointly valid answers."""
    k = len(rows[0])
    wrong_union = np.zeros((k, k), dtype=np.int64)
    wrong_agreement = np.zeros_like(wrong_union)
    pairs = tuple(combinations(range(k), 2))
    for row, target in zip(rows, gold, strict=True):
        for left, right in pairs:
            a, b = row[left], row[right]
            if a is not None and b is not None and (a != target or b != target):
                wrong_union[left, right] += 1
                wrong_agreement[left, right] += a == b
    # Two pseudocounts in the denominator shrink sparse co-error estimates to zero.
    upper = wrong_agreement / (wrong_union + 2)
    return upper + upper.T


def vote_reference(encoded, reliability, coerror):
    winners = np.full((len(RULES), len(encoded)), -1, dtype=np.int64)
    weights, coerrors = reliability.tolist(), coerror.tolist()
    for i, row in enumerate(encoded.tolist()):
        support = defaultdict(list)
        for member, candidate in enumerate(row):
            if candidate >= 0:
                support[candidate].append(member)
        if not support:
            continue
        scores = [[], [], []]
        for candidate, group in support.items():
            scores[0].append((candidate, len(group)))
            scores[1].append((candidate, sum(weights[j] for j in group)))
            scores[2].append((candidate, sum(weights[j] / (1 + sum(coerrors[j][t] for t in group))
                                             for j in group)))
        for method, values in enumerate(scores):
            winners[method, i] = max(values, key=lambda value: round(value[1], 12))[0]
    return winners


def vote_batch(encoded, reliability, coerror):
    n, k = encoded.shape
    valid = encoded >= 0
    bins = (np.arange(n)[:, None] * k + encoded)[valid]
    weights = np.broadcast_to(reliability, (n, k))
    agreeing = encoded[:, :, None] == encoded[:, None, :]
    discount = 1 + (agreeing * coerror).sum(axis=2)
    counts = np.bincount(bins, minlength=n * k)
    weighted = np.bincount(bins, weights[valid], minlength=n * k)
    adjusted = np.bincount(bins, (weights / discount)[valid], minlength=n * k)
    scores = np.stack((counts, weighted, adjusted)).reshape(len(RULES), n, k)
    winners = np.round(scores, 12).argmax(axis=2)
    winners[:, ~valid.any(axis=1)] = -1
    return winners


def fit_availability_panel(cases, development, top):
    """Prefer members that jointly finish on development, breaking ties by accuracy."""
    valid = np.array([[cases[uid]['answers'][model] is not None for uid in development] for model in top])
    remaining = list(range(len(top)))
    chosen, joint = [], np.ones(len(development), dtype=bool)
    for _ in range(max(BUDGETS)):
        winner = max(remaining, key=lambda i: np.count_nonzero(joint & valid[i]))
        remaining.remove(winner)
        chosen.append(top[winner])
        joint &= valid[winner]
    return chosen


def evaluate(cases, development, test, protocol, dataset, fold, pool):
    reliability, top, complement, forward = fit_panel(cases, development, pool)
    availability = fit_availability_panel(cases, development, top)
    panel_options = [(name, k, path) for name, path in
                     [('top_k', top), ('complement', complement), ('forward_vote', forward),
                      ('availability', availability)] for k in BUDGETS]
    panel_options.append(('top_k', TOP_LARGE, top))
    predictions, panel_fits, benchmark_inputs = [], [], []
    for panel, k, path in panel_options:
        included = set(path[:k])
        members = [model for model in top if model in included]
        dev_rows = [[cases[uid]['answers'][model] for model in members] for uid in development]
        strengths = np.array([reliability[m] for m in members])
        coerror = fit_coerrors(dev_rows, [cases[uid]['gold'] for uid in development])
        fits, stats = fit_rankers(cases, development, members)
        # Use the same candidate set for every combiner and retain only actual conflicts.
        conflicts = []
        for uid in test:
            values = [cases[uid]['answers'][model] for model in members]
            if len({value for value in values if value is not None}) >= 2:
                conflicts.append((uid, values))
        panel_key = {'protocol': protocol, 'dataset': dataset, 'fold': fold, 'panel': panel, 'k': k}
        panel_fits.append({**panel_key, 'members': members, 'n_test': len(test), 'n_disputed': len(conflicts),
                           'reliability': strengths.tolist(), 'coerror': coerror.tolist(), **stats})
        if not conflicts:
            continue
        encoded, candidates = encode([values for _, values in conflicts])
        winners = vote_batch(encoded, strengths, coerror)
        np.testing.assert_array_equal(winners, vote_reference(encoded, strengths, coerror))
        if protocol == 'crossfit' and dataset == 'gpqa' and panel == 'top_k':
            benchmark_inputs.append((encoded, strengths, coerror))
        for i, ((uid, values), choices) in enumerate(zip(conflicts, candidates, strict=True)):
            row = cases[uid]
            gold = row['gold']
            ranked, _ = choose(row, members, reliability, fits)
            selected = {method: choices[winners[j, i]] for j, method in enumerate(RULES)}
            strongest = ranked['highest_available']
            counts = np.sort(np.bincount(encoded[i, encoded[i] >= 0]))
            available = int(counts.sum())
            selected.update(strongest=strongest, strength_ranker=ranked['strength_ranker'],
                            full_ranker=ranked['full_ranker'], oracle=gold if gold in choices else strongest)
            item = {**panel_key, 'qid': uid,
                    'gold': gold, 'answers': json.dumps(dict(zip(members, values, strict=True))), 'available': available,
                    'all_present': available == k, 'present_choices': len(choices), 'margin': int(counts[-1] - counts[-2]),
                    'plurality_support': int(counts[-1]), 'strongest_support': values.count(strongest),
                    'archive_grade_concordant': all((value == gold) == row['released_grade'][model]
                                                    for model, value in zip(members, values, strict=True)),
                    'baseline_conflict': selected['plurality'] != strongest,
                    **selected, **{f'{policy}_correct': int(value == gold) for policy, value in selected.items()}}
            predictions.append(item)
    return predictions, panel_fits, benchmark_inputs


def paired_change(correct, baseline, resample):
    change = correct - baseline
    low, high = np.quantile(change[resample].mean(axis=1), [.025, .975])
    return int((change > 0).sum()), int((change < 0).sum()), change.mean(), low, high


def summarize(table):
    result = []
    for key, rows in table.groupby(list(PANEL_FIELDS)):
        complete = rows[rows.all_present]
        scopes = {'all_present': complete, 'complete_tie': complete[complete.margin == 0],
                  'complete_one_vote_lead': complete[complete.margin == 1],
                  'complete_larger_lead': complete[complete.margin >= 2],
                  'complete_strongest_vs_plurality': complete[complete.baseline_conflict],
                  'complete_grade_concordant': complete[complete.archive_grade_concordant],
                  'with_abstentions': rows[~rows.all_present], 'all_disputed': rows}
        for scope, subset in scopes.items():
            if subset.empty:
                continue
            rng = np.random.default_rng(SEED)
            resample = rng.integers(len(subset), size=(BOOTSTRAP_REPEATS, len(subset)))
            plurality = subset.plurality_correct.to_numpy()
            strongest = subset.strongest_correct.to_numpy()
            oracle = subset.oracle_correct.to_numpy()
            for policy in METHODS:
                correct = subset[f'{policy}_correct'].to_numpy()
                gains, losses, delta, low, high = paired_change(correct, plurality, resample)
                s_gains, s_losses, s_delta, s_low, s_high = paired_change(correct, strongest, resample)
                result.append(dict(zip(PANEL_FIELDS, key, strict=True), scope=scope, method=policy,
                                   n=len(subset), correct=int(correct.sum()), accuracy=correct.mean(),
                                   gains_vs_plurality=gains, losses_vs_plurality=losses,
                                   delta_vs_plurality=delta, lower=low, upper=high,
                                   gains_vs_strongest=s_gains, losses_vs_strongest=s_losses,
                                   delta_vs_strongest=s_delta, strongest_lower=s_low, strongest_upper=s_high,
                                   wrong_with_gold_present=int((oracle - correct).sum())))
    return pd.DataFrame(result)


def time_kernels(benchmark, repeats):
    rng = np.random.default_rng(SEED)
    result = []
    for k in sorted({encoded.shape[1] for encoded, _, _ in benchmark}):
        batches = [(encoded, accuracy, coerror) for encoded, accuracy, coerror in benchmark if encoded.shape[1] == k]
        # Each benchmark batch uses one fitted panel. Tile held-out conflicts to control batch size.
        encoded, accuracy, coerror = max(batches, key=lambda batch: len(batch[0]))
        for n in (1, 16, 128, 1024, 8192):
            sample = encoded[np.arange(n) % len(encoded)]
            args = (sample, accuracy, coerror)
            runners = (vote_reference, vote_batch)
            np.testing.assert_array_equal(runners[0](*args), runners[1](*args))
            calls = max(1, 256 // n)
            for repeat in range(repeats):
                for i in rng.permutation(len(runners)):
                    start = perf_counter_ns()
                    for _ in range(calls):
                        runners[i](*args)
                    elapsed = perf_counter_ns() - start
                    result.append({'k': k, 'batch': n, 'repeat': repeat, 'calls': calls,
                                   'backend': ('python', 'numpy')[i], 'seconds_per_batch': elapsed / calls / 1e9})
    return pd.DataFrame(result)


def plot_results(summary, timing, output):
    import matplotlib

    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    main = summary.query("panel == 'availability' and k == 5 and scope == 'all_present' and dataset != 'math_hard'")
    fig, (quality, compute) = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
    styles = {'strongest': ('Strongest', '#68778d'), 'plurality': ('Plurality', '#236686'),
              'coerror_adjusted': ('Co-error adjusted', '#1c9274'), 'full_ranker': ('Full ranker', '#a35b2c'),
              'oracle': ('Candidate oracle', '#bbc4ce')}
    order = (('crossfit', 'gpqa', 'GPQA'), ('crossfit', 'mmlu_pro', 'MMLU-Pro'),
             ('transfer_from_gpqa', 'mmlu_pro', 'GPQA to MMLU-Pro'),
             ('transfer_from_mmlu_pro', 'gpqa', 'MMLU-Pro to GPQA'))
    blocks = [main[(main.protocol == protocol) & (main.dataset == dataset)].set_index('method').reindex(METHODS)
              for protocol, dataset, _ in order]
    x = np.arange(len(blocks))
    for j, (method, (label, color)) in enumerate(styles.items()):
        quality.bar(x + (j - 2) * .15, [block.loc[method, 'accuracy'] for block in blocks],
                    .15, label=label, color=color)
    quality.set_xticks(x, [f'{label}\n(n={int(block["n"].fillna(0).iloc[0])})' for (_, _, label), block in
                           zip(order, blocks, strict=True)], fontsize=8)
    quality.set_title('All five answered and disagreed', loc='left')
    quality.set_ylabel('Accuracy on disputed questions')
    quality.yaxis.set_major_formatter(PercentFormatter(1))
    quality.set_ylim(0, 1.04)
    quality.legend(loc='lower center', ncol=3, fontsize=7, framealpha=.94)
    for k, block in timing.reset_index().groupby('k'):
        compute.plot(block.batch, block.python_over_numpy, marker='o', label=f'{k} models')
    compute.axhline(1, color='#68778d', linestyle='--', linewidth=1)
    compute.set(xscale='log', yscale='log', xlabel='Questions per batch', ylabel='Python time / NumPy time')
    compute.set_title('Three-vote kernel, one CPU thread', loc='left')
    compute.legend(frameon=False)
    for ax in (quality, compute):
        ax.grid(axis='y', alpha=.25)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(output / 'disagreement_and_batching.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=Path('build/llm-reasoning-source'))
    parser.add_argument('--output', type=Path, default=Path('results/final/llm_disagreement'))
    parser.add_argument('--repeats', type=int, default=9)
    args = parser.parse_args()
    cases = load_cases(args.inputs, extended=True, datasets=DATASETS, pool=None)
    pool = tuple(next(iter(cases.values()))['answers'])
    folds = {dataset: question_folds(cases, dataset) for dataset in DATASETS}
    records, metadata, benchmark = [], [], []
    protocols = [('crossfit', dataset, i, [uid for j, block in enumerate(blocks) if j != i for uid in block], test)
                 for dataset, blocks in folds.items() for i, test in enumerate(blocks)]
    for source, target in (('gpqa', 'mmlu_pro'), ('mmlu_pro', 'gpqa')):
        protocols.append((f'transfer_from_{source}', target, 0, sum(folds[source], []), sum(folds[target], [])))
    with threadpool_limits(limits=1):
        for protocol, dataset, fold, development, test in protocols:
            scores, panels, samples = evaluate(cases, development, test, protocol, dataset, fold, pool)
            records.extend(scores)
            metadata.extend(panels)
            benchmark.extend(samples)
        timings = time_kernels(benchmark, args.repeats)
        libraries = threadpool_info()
    table = pd.DataFrame(records)
    assert not table.duplicated(['protocol', 'dataset', 'panel', 'k', 'qid']).any()
    assert table.available.ge(2).all() and table.present_choices.ge(2).all()
    assert all((table[f'{method}_correct'] <= table.oracle_correct).all() for method in METHODS)
    assert len(metadata) == len(protocols) * (4 * len(BUDGETS) + 1)
    assert int(sum(panel['n_disputed'] for panel in metadata)) == len(table)
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / 'predictions.csv', index=False)
    summary = summarize(table)
    summary.to_csv(args.output / 'summary.csv', index=False)
    timings.to_csv(args.output / 'timing.csv', index=False)
    timing_summary = timings.groupby(['k', 'batch', 'backend']).seconds_per_batch.median().unstack('backend')
    timing_summary['python_over_numpy'] = timing_summary.python / timing_summary.numpy
    timing_summary.to_csv(args.output / 'timing_summary.csv')
    plot_results(summary, timing_summary, args.output)
    manifest = {'source_revision': REVISION, 'folds': folds, 'seed': SEED, 'candidate_pool': pool, 'panel_fits': metadata,
                'ranking': 'Round scores to 12 decimal places and break ties by first supporting member',
                'benchmark': {'timer': 'perf_counter_ns', 'warmup': 'Both kernels with equality check for every input size',
                              'scope': 'Three votes on aligned encoded candidate IDs including allocation and argmax',
                              'threads': 1, 'repeats': args.repeats, 'python': platform.python_version(),
                              'numpy': np.__version__, 'sklearn': sklearn.__version__, 'platform': platform.platform(),
                              'processor': platform.processor(), 'libraries': libraries}}
    manifest['input_sha256'] = {}
    for name in ('items_snapshot.json', 'responses.jsonl.gz'):
        with (args.inputs / name).open('rb') as stream:
            manifest['input_sha256'][name] = file_digest(stream, 'sha256').hexdigest()
    (args.output / 'run.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
