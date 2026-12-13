"""Replay equal-call reasoning ensembles and agreement-based model cascades."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


REVISION = 'f2dd304420cfe48bf8e5c10dcb6735ec3dd5252c'
INTEGER = re.compile(r'[+-]?\d+')
AIME_POOL = ('anthropic/claude-sonnet-4.6', 'google/gemini-3.5-flash', 'deepseek/deepseek-v4-pro',
             'qwen/qwen3-max', 'moonshotai/kimi-k2.7-code')


def integer(text):
    value = str(text).strip().strip('$').strip().replace('\u2212', '-')
    return int(value) if INTEGER.fullmatch(value) else None


def final_answer(text):
    starts = list(re.finditer(r'\\boxed\s*\{', text))
    marker = text.rfind('####')
    if marker >= 0 and (not starts or marker > starts[-1].start()):
        tail = text[marker + 4:].strip().splitlines()
        if tail:
            marked = re.fullmatch(r'\s*[*$\\()\[\]]*\s*([+-]?\d+)\s*[*$\\()\[\].!]*\s*', tail[0])
            if marked:
                return integer(marked[1])
    if not starts:
        return integer(text)
    position = starts[-1].end()
    depth = 1
    for stop in range(position, len(text)):
        depth += (text[stop] == '{') - (text[stop] == '}')
        if depth == 0:
            token = re.sub(r'\\(?:text|mathrm)\s*\{([^{}]+)\}', r'\1', text[position:stop])
            return integer(token)
    return None


def vote(answers):
    """Ignore abstentions and break ties using the pre-frozen member order."""
    counts = Counter(x for x in answers if x is not None)
    return max(counts, key=counts.__getitem__) if counts else None


def scores_and_intervals(rows, path):
    table = pd.DataFrame(rows)
    table.to_csv(path / 'per_question.csv', index=False)
    group = table.groupby(['method', 'qid'])[['correct', 'calls', 'cost_usd', 'answer_tokens']].mean()
    group.groupby(level='method').agg(n=('correct', 'size'), accuracy=('correct', 'mean'),
                                      mean_calls=('calls', 'mean'), mean_cost_usd=('cost_usd', 'mean'),
                                      mean_completion_tokens=('answer_tokens', 'mean')).to_csv(path / 'summary.csv')
    wide = group.correct.unstack('method')
    rng = np.random.default_rng(20261206)
    indices = rng.integers(len(wide), size=(3000, len(wide)))
    def compare(method, baseline):
        delta = (wide[method] - wide[baseline]).to_numpy()
        low, high = np.quantile(delta[indices].mean(axis=1), [.025, .975])
        return {'method': method, 'baseline': baseline, 'accuracy_delta': delta.mean(), 'lower': low, 'upper': high,
                'wins': int((delta > 1e-12).sum()), 'ties': int((abs(delta) <= 1e-12).sum()),
                'losses': int((delta < -1e-12).sum())}
    pd.DataFrame([compare(method, 'single') for method in wide if method != 'single']).to_csv(
        path / 'paired_vs_single.csv', index=False)
    contrasts = [compare('agreement_cascade', 'three_models')]
    if 'same_model_3' in wide:
        contrasts.append(compare('three_models', 'same_model_3'))
    pd.DataFrame(contrasts).to_csv(path / 'paired_budget.csv', index=False)


def math_replay(inputs, path):
    data = json.loads((inputs / 'fusion_eqq2_math_final.json').read_bytes())
    gold = {qid: integer(item['gold']) for qid, item in data['meta'].items()}
    candidates = [qid for qid in data['samples'] if gold[qid] is not None]
    ordered = sorted(candidates, key=lambda qid: sha256(f'20261206/{qid}'.encode()).digest())
    development, test = ordered[:len(ordered) // 3], ordered[len(ordered) // 3:]
    answers = {qid: {model: [integer(value) for value in values]
                     for model, values in data['samples'][qid].items()} for qid in candidates}
    ranking = sorted(data['models'], key=lambda m: (-np.mean([a == gold[qid] for qid in development
                                                              for a in answers[qid][m]]), m))
    # Take one model per provider in ranking order.
    providers = {}
    for model in ranking:
        providers.setdefault(model.split('/')[0], model)
    panel = list(providers.values())[:3]
    assert panel[0] == ranking[0] and len(panel) == 3
    rows = []
    for qid in test:
        for offset in range(data['S']):
            single = [(ranking[0], offset)]
            same = [(ranking[0], (offset + j) % data['S']) for j in range(3)]
            diverse = [(model, offset) for model in panel]
            gathered = [answers[qid][model][index] for model, index in diverse]
            adaptive = diverse[:2] if gathered[0] is not None and gathered[0] == gathered[1] else diverse
            assert vote(gathered) == vote(gathered[:len(adaptive)])
            for name, calls in [('single', single), ('same_model_3', same), ('three_models', diverse),
                                ('agreement_cascade', adaptive)]:
                values = [answers[qid][model][index] for model, index in calls]
                result = vote(values)
                rows.append({'qid': qid, 'method': name, 'offset': offset, 'calls': len(calls),
                             'prediction': result, 'gold': gold[qid], 'correct': int(result == gold[qid]),
                             'cost_usd': sum(float(data['costs'][qid][m][i]) for m, i in calls),
                             'answer_tokens': np.nan})
    scores_and_intervals(rows, path)
    return {'development': development, 'test': test, 'ranking': ranking, 'panel': panel,
            'trajectory_offsets': data['S'], 'target_population': 'Integer-answer slice of the released MATH-500 repeat panel'}


def aime_replay(inputs, path):
    items = json.loads((inputs / 'items_snapshot.json').read_bytes())
    cases = {qid: integer(row['gold']) for qid, row in items.items() if qid.startswith(('aime24:', 'aime25:'))}
    records = defaultdict(dict)
    with gzip.open(inputs / 'responses.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            qid, model = row['qid'], row['model']
            if qid not in cases or model not in AIME_POOL or row['matrix'] != 'matrix_marketE3_final.json':
                continue
            previous = records[qid].get(model)
            if previous and int(previous['max_tokens']) >= int(row['max_tokens']):
                continue
            records[qid][model] = row
    common = [qid for qid, row in sorted(records.items()) if set(row) == set(AIME_POOL)]
    development = [qid for qid in common if qid.startswith('aime24:')]
    test = [qid for qid in common if qid.startswith('aime25:')]
    answers = {qid: {model: final_answer(row['content']) for model, row in records[qid].items()} for qid in common}
    ranking = sorted(AIME_POOL, key=lambda model: (-sum(answers[qid][model] == cases[qid] for qid in development), model))
    panel = ranking[:3]
    rows = []
    for qid in test:
        values = [answers[qid][model] for model in panel]
        adaptive = panel[:2] if values[0] is not None and values[0] == values[1] else panel
        assert vote(values) == vote(values[:len(adaptive)])
        for name, calls in [('single', panel[:1]), ('three_models', panel), ('agreement_cascade', adaptive)]:
            result = vote([answers[qid][model] for model in calls])
            observed = [records[qid][model] for model in calls]
            rows.append({'qid': qid, 'method': name, 'calls': len(calls), 'prediction': result, 'gold': cases[qid],
                         'correct': int(result == cases[qid]), 'cost_usd': sum(float(r['cost']) for r in observed),
                         'answer_tokens': sum(int(r['tok_out']) for r in observed)})
    scores_and_intervals(rows, path)
    parser_audit = {model: {'parse_count': sum(answers[qid][model] is not None for qid in test),
                            'missing_and_hit_token_limit': sum(answers[qid][model] is None and
                                int(records[qid][model]['tok_out']) >= int(records[qid][model]['max_tokens']) - 4
                                for qid in test),
                            'grade_agreement': sum((answers[qid][model] == cases[qid]) ==
                                                   bool(int(records[qid][model]['correct'])) for qid in test)}
                    for model in AIME_POOL}
    return {'development': development, 'test': test, 'source_aime_total': len(cases), 'panel': panel,
            'ranking': ranking, 'integer_parser_audit': parser_audit, 'retry_rule': 'Keep largest archived token limit'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=Path('build/llm-reasoning-source'))
    parser.add_argument('--output', type=Path, default=Path('results/supplement/llm_reasoning'))
    args = parser.parse_args()
    manifest = {'source': 'https://huggingface.co/datasets/josefchen/co-failure-67-models', 'revision': REVISION,
                'matching': 'Exact integer on final answer; missing or noninteger answers abstain',
                'files': {name: sha256((args.inputs / name).read_bytes()).hexdigest() for name in
                          ('fusion_eqq2_math_final.json', 'items_snapshot.json', 'responses.jsonl.gz')}}
    for name, replay in [('math500_integer', math_replay), ('aime', aime_replay)]:
        out = args.output / name
        out.mkdir(parents=True, exist_ok=True)
        manifest[name] = replay(args.inputs, out)
    (args.output / 'run.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
