"""Re-score stored outputs under the same cap and remove one draft at a time."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.dialogue_fusion import WORD, exact_cover, fusion_problem, render, words
from experiments.run_dialogue import rouge, sample


def cap_words(text, limit):
    matches = list(WORD.finditer(text))
    return text if len(matches) <= limit else text[:matches[limit - 1].end()]


def paired(left, right):
    difference = (left - right).to_numpy(dtype=float)
    rng = np.random.default_rng(20261206)
    bootstrap = rng.choice(difference, (4000, len(difference)), replace=True).mean(axis=1)
    lower, upper = np.quantile(bootstrap, (.025, .975))
    return {'n': len(difference), 'delta': difference.mean(), 'lower': lower, 'upper': upper,
            'wins': int((difference > 1e-12).sum()), 'ties': int((abs(difference) <= 1e-12).sum()),
            'losses': int((difference < -1e-12).sum())}


def write_caps(dialogue, data, manifest, out):
    rows = []
    for rating in dialogue.itertuples(index=False):
        if rating.method not in {'lead', 'best_single', 'greedy', 'exact', 'vanilla_fusion'}:
            continue
        answer = cap_words(rating.final_answer, manifest['limit'])
        rows.append({'id': rating.id, 'method': rating.method, 'drafts': rating.drafts,
                     'raw_words': len(words(rating.final_answer)), 'capped_words': len(words(answer)),
                     **rouge(answer, data[rating.id]['summary'])})
    scored = pd.DataFrame(rows)
    scored.to_csv(out / 'same_length_scores.csv', index=False)
    scored.groupby(['method', 'drafts'])[['capped_words', 'rouge1', 'rouge2', 'rouge_l']].mean().to_csv(
        out / 'same_length_summary.csv')
    table = scored.pivot(index='id', columns=['method', 'drafts'], values='rouge_l')
    targets = [('lead', 0), ('greedy', 2), ('exact', 3), ('vanilla_fusion', 3)]
    pd.DataFrame([{'method': method, 'drafts': k, **paired(table[method, k], table['best_single', 1])}
                  for method, k in targets]).to_csv(out / 'same_length_paired.csv', index=False)


def write_ablation(dialogue, drafts, data, manifest, out):
    original = dialogue[(dialogue.method == 'exact') & (dialogue.drafts == 3)].set_index('id')
    saved = drafts[drafts.split == 'test'].pivot(index='id', columns='draft', values='answer').fillna('')
    order = manifest['draft_order']
    rows = []
    for uid, example in data.items():
        reference = example['summary']
        for removed in [None, *order]:
            answers = [saved.loc[uid, choice] for choice in order if choice != removed]
            lines, candidates, weights = fusion_problem(example['dialogue'], answers, manifest['limit'])
            selected, _ = exact_cover(candidates, weights, manifest['limit'])
            rendered = render(lines, selected)
            if removed is None:
                assert rendered == original.loc[uid, 'final_answer'], uid
            turn_ids = ' '.join(str(index + 1) for index in selected)
            original_ids = original.loc[uid, 'evidence_turn_ids']
            rows.append({'id': uid, 'removed': removed or 'none', 'evidence_turn_ids': turn_ids,
                         'source_turns_changed': turn_ids != original_ids,
                         'delta_rouge_l': rouge(rendered, reference)['rouge_l'] -
                         rouge(original.loc[uid, 'final_answer'], reference)['rouge_l']})
    scored = pd.DataFrame(rows)
    scored.to_csv(out / 'remove_one_draft.csv', index=False)
    scored.groupby('removed').agg(n=('id', 'size'), changed=('source_turns_changed', 'sum'),
                                  average_delta_rouge_l=('delta_rouge_l', 'mean')).to_csv(
        out / 'remove_one_draft_summary.csv')


def write_rank_checks(ranking, out):
    data = pd.read_csv(ranking / 'prompt_scores.csv')
    comparisons = [(3, 1), (5, 3), (11, 5), (11, 3)]
    rows = [{'candidate_count': new, 'baseline_count': old,
             **paired(data[f'{new}/top_k/ridge'], data[f'{old}/top_k/ridge'])}
            for new, old in comparisons]
    pd.DataFrame(rows).to_csv(out / 'ranking_budget_pairs.csv', index=False)
    rows = [{'k': k, 'different_prompt_scores':
             int((data[f'{k}/top_k/ridge'] != data[f'{k}/coverage/ridge']).sum())}
            for k in (1, 3, 5, 11)]
    pd.DataFrame(rows).to_csv(out / 'ranking_coverage_vs_top_k.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', type=Path, default=Path('build/samsum-test.csv'))
    parser.add_argument('--dialogue', type=Path, default=Path('results/final/dialogue'))
    parser.add_argument('--ranking', type=Path, default=Path('results/final/response_ranking'))
    parser.add_argument('--output', type=Path, default=Path('results/supplement/generation'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.dialogue / 'run.json').read_bytes())
    assert hashlib.sha256(args.test.read_bytes()).hexdigest() == manifest['dataset_sha256']['test']
    dataset = {row['id']: row for row in sample(args.test, manifest['n_test'], 'test')}
    answer = pd.read_csv(args.dialogue / 'answers.csv', dtype={'id': str}, keep_default_na=False)
    draft = pd.read_csv(args.dialogue / 'drafts.csv', dtype={'id': str}, keep_default_na=False)
    write_caps(answer, dataset, manifest, args.output)
    write_ablation(answer, draft, dataset, manifest, args.output)
    write_rank_checks(args.ranking, args.output)


if __name__ == '__main__':
    main()
