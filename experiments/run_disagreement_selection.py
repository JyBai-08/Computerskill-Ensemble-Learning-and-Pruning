"""Select among conflicting LLM answers and audit complementary members."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from experiments.run_reasoning_ensemble import AIME_POOL, REVISION, final_answer, integer, vote


POOL = (*AIME_POOL, 'openai/gpt-5.1', 'z-ai/glm-5', 'mistralai/mistral-large-2512')
BUDGETS = (3, 5)
POLICIES = ('strongest', 'anchor_only', 'majority', 'weighted', 'validated_override', 'oracle')
def choice_answer(text, letters='ABCD'):
    token = f'([{re.escape(letters)}])'
    markup = list(re.finditer(r'\\boxed\s*\{\s*(?:\\text\{\s*)?' + token + r'\s*\}?\s*\}|'
                             r'####\s*[*$]*\s*(?:\(\s*)?' + token + r'\b', text, re.I))
    if markup:
        first, second = markup[-1].groups()
        return (first or second).upper()
    lines = re.findall(r'\b(?:final\s+)?answer(?:\s+is\s*[:：=]?|\s*[:：=])\s*[*$]*\s*(?:\(\s*)?' + token + r'\b',
                       text, re.I)
    if lines:
        return lines[-1].upper()
    bare = re.fullmatch(r'\s*[*$]*(?:\(\s*)?' + token + r'\s*[*$.)]*\s*', text, re.I)
    return bare[1].upper() if bare else None


def load_cases(data, *, extended=False, datasets=None, pool=POOL):
    items = json.loads((data / 'items_snapshot.json').read_bytes())
    defaults = {'math500': 'matrix_marketE3_final.json', 'aime24': 'matrix_marketE3_final.json',
                'aime25': 'matrix_marketE3_final.json', 'gpqa': 'matrix_marketE2_final.json'}
    extra = {'mmlu_pro': 'matrix_marketE2_final.json', 'math_hard': 'matrix_marketMH_final.json'}
    matrices = {**defaults, **extra} if extended else defaults
    if datasets is not None:
        matrices = {dataset: matrices[dataset] for dataset in datasets}
    gold = {qid: (item['gold'] if item['kind'] == 'mc' else integer(item.get('gold')))
            for qid, item in items.items() if item.get('dataset') in matrices}
    records = defaultdict(dict)
    with gzip.open(data / 'responses.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            raw = json.loads(line)
            qid, model = raw['qid'], raw['model']
            if (pool is not None and model not in pool) or gold.get(qid) is None or raw['matrix'] != matrices[items[qid]['dataset']]:
                continue
            previous = records[qid].get(model)
            if previous is None or int(raw['max_tokens']) > int(previous['max_tokens']):
                records[qid][model] = raw
    if pool is None:
        # Select from archive coverage alone. No gold answers, parsed results, or
        # accuracy scores determine which models enter this candidate universe.
        pool = sorted(set.intersection(*(set(models) for models in records.values())))
    common = {qid: {model: models[model] for model in pool} for qid, models in records.items()
              if all(model in models for model in pool)}
    return {qid: {
        'gold': gold[qid],
        'dataset': items[qid]['dataset'],
        'prompt': items[qid]['prompt'],
        'answers': {model: (choice_answer(raw['content'], 'ABCDEFGHIJ' if qid.startswith('mmlupro:') else 'ABCD')
                            if items[qid]['kind'] == 'mc' else final_answer(raw['content']))
                    for model, raw in models.items()},
        'tokens': {model: int(raw['tok_out']) for model, raw in models.items()},
        'spend': {model: float(raw['cost']) for model, raw in models.items()},
        'released_grade': {model: bool(int(raw['correct'])) for model, raw in models.items()},
    } for qid, models in common.items()}


def split_cases(cases):
    splits = {}
    for label, prefix in [('math500_integer', 'math500:'), ('gpqa', 'gpqa:')]:
        ordered = sorted((qid for qid in cases if qid.startswith(prefix)),
                         key=lambda qid: sha256(f'20261206/disagreement/{qid}'.encode()).digest())
        boundary = len(ordered) // 3
        splits[label] = ordered[:boundary], ordered[boundary:]
    splits['aime'] = tuple(sorted(qid for qid in cases if qid.startswith(year)) for year in ('aime24:', 'aime25:'))
    return splits


def fit_panel(cases, development, pool=POOL):
    correct = {model: {qid for qid in development if cases[qid]['answers'][model] == cases[qid]['gold']}
               for model in pool}
    strength = {model: (len(values) + 1) / (len(development) + 2) for model, values in correct.items()}
    ranking = sorted(pool, key=lambda model: (-strength[model], model))
    complement = [ranking[0]]
    covered = correct[ranking[0]].copy()
    while len(complement) < max(BUDGETS):
        model = max((candidate for candidate in ranking if candidate not in complement),
                    key=lambda candidate: len(correct[candidate] - covered))
        complement.append(model)
        covered.update(correct[model])
    forward = [ranking[0]]
    while len(forward) < max(BUDGETS):
        def vote_accuracy(candidate):
            members = [model for model in ranking if model in forward or model == candidate]
            return sum(vote(cases[qid]['answers'][model] for model in members) == cases[qid]['gold']
                       for qid in development)

        forward.append(max((model for model in ranking if model not in forward), key=vote_accuracy))
    return strength, ranking, complement, forward


def candidates_for_question(answers, weights):
    strongest = next((value for value in answers if value is not None), None)
    majority = vote(answers)
    totals = Counter()
    for value, weight in zip(answers, weights, strict=True):
        if value is not None:
            totals[value] += weight
    weighted = max(totals, key=totals.__getitem__) if totals else None
    return strongest, majority, weighted


def disagreement_shape(answers):
    counts = Counter(value for value in answers if value is not None)
    if len(counts) < 2:
        return {0: 'empty', 1: 'single_answer'}[len(counts)]
    first, *rest = sorted(counts.values(), reverse=True)
    return 'clear_plurality' if first > rest[0] else 'tied_plurality'


def choose_override(cases, development, panel, weights):
    totals = Counter()
    for qid in development:
        row = cases[qid]
        values = [row['answers'][model] for model in panel]
        strongest, majority, _ = candidates_for_question(values, weights)
        if strongest != majority:
            shape = disagreement_shape(values)
            totals[shape, 'n'] += 1
            totals[shape, 'gain'] += int(majority == row['gold']) - int(strongest == row['gold'])
    accept = {shape: totals[shape, 'n'] >= 3 and totals[shape, 'gain'] > 0
              for shape in ('clear_plurality', 'tied_plurality')}
    return accept, {shape: {'events': totals[shape, 'n'], 'net_correct': totals[shape, 'gain']}
                    for shape in accept}


def score_panel(cases, development, test, strength, ranking, selected):
    order = [model for model in ranking if model in selected]
    weights = [strength[model] for model in order]
    accept, validation = choose_override(cases, development, order, weights)
    rows = []
    for qid in test:
        row = cases[qid]
        values = [row['answers'][model] for model in order]
        shape = disagreement_shape(values)
        highest, simple, weighted = candidates_for_question(values, weights)
        decision = simple if accept.get(shape, False) else highest
        oracle = row['gold'] if row['gold'] in values else highest
        winners = (highest, values[0], simple, weighted, decision, oracle)
        rows.append({'qid': qid, 'shape': shape, 'gold': row['gold'],
                     'candidate_answers': json.dumps(dict(zip(order, values, strict=True))),
                     **{name: value for name, value in zip(POLICIES, winners, strict=True)},
                     **{f'{name}_correct': int(value == row['gold'])
                        for name, value in zip(POLICIES, winners, strict=True)}})
    return rows, validation, accept


def rescue_table(cases, test, anchor, ranking):
    rows = []
    correct_anchor = {qid for qid in test if cases[qid]['answers'][anchor] == cases[qid]['gold']}
    for model in ranking:
        correct = {qid for qid in test if cases[qid]['answers'][model] == cases[qid]['gold']}
        rescue = correct - correct_anchor
        rows.append({'model': model, 'test_questions': len(test), 'anchor': anchor,
                     'correct': len(correct), 'accuracy': len(correct) / len(test),
                     'rescues_anchor_errors': len(rescue), 'anchor_errors': len(test) - len(correct_anchor),
                     'fails_when_anchor_correct': len(correct_anchor - correct),
                     'rescue_qids': ' '.join(sorted(rescue)),
                     'released_grade_agreement': sum((qid in correct) == cases[qid]['released_grade'][model]
                                                     for qid in test)})
    return rows


def summary(rows):
    table = pd.DataFrame(rows)
    grouped = []
    for keys, panel in table.groupby(['dataset', 'selection', 'k']):
        disputed = panel[panel['shape'].isin(('clear_plurality', 'tied_plurality'))]
        for scope, subset in [('all', panel), ('disagreement', disputed)]:
            if subset.empty:
                continue
            rng = np.random.default_rng(20261206)
            resample = rng.integers(len(subset), size=(4000, len(subset)))
            for method in POLICIES:
                correct = subset[f'{method}_correct']
                delta = correct - subset['strongest_correct']
                lo, hi = np.quantile(delta.to_numpy()[resample].mean(axis=1), [.025, .975])
                grouped.append(dict(zip(('dataset', 'selection', 'k'), keys), scope=scope,
                                    method=method, n=len(subset), correct=int(correct.sum()),
                                    accuracy=correct.mean(), gains=int((delta > 0).sum()),
                                    losses=int((delta < 0).sum()), delta=delta.mean(), lower=lo, upper=hi))
    return table, pd.DataFrame(grouped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=Path('build/llm-reasoning-source'))
    parser.add_argument('--output', type=Path, default=Path('results/supplement/llm_disagreement'))
    args = parser.parse_args()
    cases = load_cases(args.inputs)
    results, rescues = [], []
    manifest = {'source_revision': REVISION, 'candidate_pool': POOL, 'budgets': BUDGETS, 'datasets': {}}
    for dataset, (dev, test) in split_cases(cases).items():
        strength, ranking, complement, forward = fit_panel(cases, dev)
        rescues.extend({'dataset': dataset, **row} for row in rescue_table(cases, test, ranking[0], ranking))
        manifest['datasets'][dataset] = {'development': dev, 'test': test, 'validation_strength': strength, 'panels': {}}
        for selection, route in [('top_k', ranking), ('complement', complement), ('forward_vote', forward)]:
            for k in BUDGETS:
                rows, validation, accepted = score_panel(cases, dev, test, strength, ranking, route[:k])
                results.extend({'dataset': dataset, 'selection': selection, 'k': k, **row} for row in rows)
                manifest['datasets'][dataset]['panels'][f'{selection}/{k}'] = {
                    'members': route[:k], 'override_validation': validation, 'majority_override_enabled': accepted}
    args.output.mkdir(parents=True, exist_ok=True)
    table, evaluation = summary(results)
    for name, entries in [('per_question', table), ('summary', evaluation), ('rescue', pd.DataFrame(rescues))]:
        entries.to_csv(args.output / f'{name}.csv', index=False)
    (args.output / 'run.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
