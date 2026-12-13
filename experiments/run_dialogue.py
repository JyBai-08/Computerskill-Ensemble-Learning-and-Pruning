"""Benchmark local dialogue summaries, candidate selection and evidence fusion."""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import platform
import subprocess
from time import perf_counter, sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from experiments.dialogue_fusion import exact_cover, fusion_problem, greedy_cover, render, turns, words


SEED = 20261206
LIMIT = 40
PROMPTS = {
    'direct': 'Summarize the main events and outcome. Use third person and keep the original names.',
    'actions': 'Focus on who plans or agrees to do what. Use third person and keep the original names.',
    'events': 'Summarize what happened and what remains unresolved. Use third person and keep the original names.',
}


def sample(path, count, split):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if 45 <= len(words(row['dialogue'])) <= 150
                and 4 <= len(turns(row['dialogue'])) <= 12]
    rows.sort(key=lambda row: sha256(f'{SEED}/{split}/{row["id"]}'.encode()).digest())
    return rows[:count]


@contextmanager
def model_server(cli, model, out, threads, port):
    base = f'http://127.0.0.1:{port}'
    argv = [str(cli), '-m', str(model), '--host', '127.0.0.1', '--port', str(port), '--ctx-size', '2048',
            '--threads', str(threads), '--threads-batch', str(threads), '--n-gpu-layers', '0', '--parallel', '1']
    with (out / 'server.log').open('wb') as log:
        process = subprocess.Popen(argv, cwd=cli.parent, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            for _ in range(100):
                if process.poll() is not None:
                    raise RuntimeError(f'Model server quit. See {out / "server.log"}.')
                try:
                    with urlopen(f'{base}/health', timeout=2) as response:
                        if json.load(response)['status'] == 'ok':
                            break
                except URLError:
                    sleep(.25)
            else:
                raise TimeoutError('Local model server did not finish loading')
            yield base
        finally:
            process.terminate()
            process.wait(timeout=10)


def completion(base, dialogue, instruction, drafts=()):
    context = '\n'.join(f'Draft {i}: {draft}' for i, draft in enumerate(drafts, 1))
    prompt = ('<|im_start|>system\nWrite one accurate English dialogue summary in at most 40 words. '
              'Output just the summary. Use only information in the dialogue.<|im_end|>\n'
              f'<|im_start|>user\n{instruction}\nDialogue:\n{dialogue}\n{context}<|im_end|>\n'
              '<|im_start|>assistant\n')
    body = {'prompt': prompt, 'n_predict': 60, 'temperature': 0, 'seed': SEED, 'cache_prompt': False}
    request = Request(f'{base}/completion', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    start = perf_counter()
    with urlopen(request, timeout=90) as response:
        result = json.load(response)
    return {'answer': result['content'].strip(), 'seconds': perf_counter() - start,
            'input_tokens': result['timings']['prompt_n'], 'output_tokens': result['timings']['predicted_n']}


def lcs(left, right):
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for j, other in enumerate(right, 1):
            current.append(previous[j - 1] + 1 if token == other else max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def rouge(answer, summary):
    left, right = words(answer), words(summary)
    scores = {}
    for n in (1, 2):
        a = Counter(zip(*(left[i:] for i in range(n))))
        b = Counter(zip(*(right[i:] for i in range(n))))
        scores[f'rouge{n}'] = 2 * sum((a & b).values()) / max(sum(a.values()) + sum(b.values()), 1)
    scores['rouge_l'] = 2 * lcs(left, right) / max(len(left) + len(right), 1)
    return scores


def consensus(drafts):
    vectors = [Counter(words(draft)) for draft in drafts]
    norms = [sqrt(sum(n * n for n in counter.values())) for counter in vectors]
    similarities = []
    for i, a in enumerate(vectors):
        similarities.append(sum(sum(n * b[token] for token, n in a.items()) / (norms[i] * norms[j])
                                for j, b in enumerate(vectors) if i != j and norms[i] and norms[j]))
    return max(range(len(vectors)), key=similarities.__getitem__)


def evaluate(row, drafts, order, vanilla):
    dialogue, reference = row['dialogue'], row['summary']
    answers = [drafts[name]['answer'] for name in order]
    duration = [drafts[name]['seconds'] for name in order]
    full = [('lead', 0, '', (), 0., 0., 0), ('best_single', 1, answers[0], (), 0., 0., 0)]
    for k in (0, 1, 2, 3):
        start = perf_counter()
        lines, candidates, weights = fusion_problem(dialogue, answers[:k], LIMIT)
        prep = perf_counter() - start
        if k == 0:
            left, keep = LIMIT, []
            for i, line in enumerate(lines):
                n = len(words(line))
                if n > left:
                    break
                left -= n
                keep.append(i)
            full[0] = ('lead', 0, render(lines, keep), keep, prep, 0., 0)
        if k:
            start = perf_counter()
            member = consensus(answers[:k])
            full.append(('consensus', k, answers[member], (), perf_counter() - start, 0., 0))
        objectives = {}
        for name, solve in [('exact', exact_cover), ('greedy', greedy_cover)]:
            start = perf_counter()
            selected, objective = solve(candidates, weights, LIMIT)
            seconds = prep + perf_counter() - start
            answer = render(lines, selected)
            assert len(words(answer)) <= LIMIT
            objectives[name] = objective
            full.append((name, k, answer, selected, seconds, objective, len(candidates)))
        assert objectives['exact'] + 1e-9 >= objectives['greedy']
    full.append(('vanilla_fusion', 3, vanilla['answer'], (), vanilla['seconds'], 0., 0))
    for name, k, text, selected, seconds, objective, candidates in full:
        generations = [drafts[member] for member in order[:k]]
        if name == 'vanilla_fusion':
            generations.append(vanilla)
        yield {'id': row['id'], 'method': name, 'drafts': k, 'generated_calls': len(generations),
               'input_tokens': sum(item['input_tokens'] for item in generations),
               'output_tokens': sum(item['output_tokens'] for item in generations),
               'words': len(words(text)), 'within_40': 0 < len(words(text)) <= LIMIT,
               'processing_seconds': seconds, 'end_to_end_seconds': sum(duration[:k]) + seconds,
               'final_answer': text, 'evidence_turn_ids': ' '.join(str(index + 1) for index in selected),
               'objective': objective, 'candidates': candidates, **rouge(text, reference)}


def summarize(scores, out):
    group = scores.groupby(['method', 'drafts'])
    summary = group.agg(n=('id', 'size'), rouge1=('rouge1', 'mean'), rouge2=('rouge2', 'mean'),
                        rouge_l=('rouge_l', 'mean'), rouge_l_sd=('rouge_l', 'std'),
                        within_40=('within_40', 'mean'), words=('words', 'median'),
                        model_calls=('generated_calls', 'mean'), input_tokens=('input_tokens', 'mean'),
                        output_tokens=('output_tokens', 'mean'), median_seconds=('end_to_end_seconds', 'median'),
                        processing_ms=('processing_seconds', lambda x: 1000 * x.median()))
    summary.to_csv(out / 'summary.csv')
    table = scores.pivot(index='id', columns=['method', 'drafts'], values='rouge_l')
    pairs = [(('exact', 3), ('exact', 0)), (('exact', 3), ('greedy', 3)),
             (('exact', 3), ('consensus', 3)), (('vanilla_fusion', 3), ('best_single', 1))]
    rng = np.random.default_rng(SEED)
    rows = []
    for left, right in pairs:
        delta = table[left] - table[right]
        low, high = np.quantile(rng.choice(delta.to_numpy(), (2000, len(delta)), replace=True).mean(axis=1), [.025, .975])
        rows.append({'method': left[0], 'drafts': left[1], 'baseline': right[0], 'baseline_drafts': right[1],
                     'mean_delta_rouge_l': delta.mean(), 'lower': low, 'upper': high,
                     'wins': int((delta > 0).sum()), 'ties': int((delta == 0).sum()), 'losses': int((delta < 0).sum())})
    pd.DataFrame(rows).to_csv(out / 'paired.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--server', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('results/final/dialogue'))
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--n-validation', type=int, default=16)
    parser.add_argument('--n-test', type=int, default=48)
    parser.add_argument('--port', type=int, default=18071)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    valid = sample(args.validation, args.n_validation, 'validation')
    test = sample(args.test, args.n_test, 'test')
    assert set(row['id'] for row in valid).isdisjoint(row['id'] for row in test)
    candidates, results = [], []
    with model_server(args.server.resolve(), args.model.resolve(), out, args.threads, args.port) as base:
        completion(base, valid[0]['dialogue'], PROMPTS['direct'])
        for row in valid:
            for method, prompt in PROMPTS.items():
                candidate = completion(base, row['dialogue'], prompt)
                candidates.append({'split': 'validation', 'id': row['id'], 'draft': method, **candidate,
                                   **rouge(candidate['answer'], row['summary'])})
        development = pd.DataFrame(candidates).groupby('draft').rouge_l.mean()
        order = sorted(PROMPTS, key=lambda name: -development[name])
        for i, row in enumerate(test, 1):
            drafts = {name: completion(base, row['dialogue'], PROMPTS[name]) for name in PROMPTS}
            vanilla = completion(base, row['dialogue'], 'Combine any useful information from the drafts.',
                                 [drafts[name]['answer'] for name in order])
            results.extend(evaluate(row, drafts, order, vanilla))
            candidates.extend({'split': 'test', 'id': row['id'], 'draft': name, **candidate,
                               **rouge(candidate['answer'], row['summary'])} for name, candidate in drafts.items())
            if i % 5 == 0 or i == len(test):
                print(f'{i}/{len(test)} dialogue summaries', flush=True)
    scores = pd.DataFrame(results)
    scores.drop(columns='final_answer').to_csv(out / 'scores.csv', index=False)
    scores[['id', 'method', 'drafts', 'final_answer', 'evidence_turn_ids']].to_csv(out / 'answers.csv', index=False)
    pd.DataFrame(candidates).to_csv(out / 'drafts.csv', index=False)
    summarize(scores, out)
    manifest = {'dataset': 'SAMSum', 'dataset_sha256': {split: sha256(path.read_bytes()).hexdigest() for split, path in
                                                       [('validation', args.validation), ('test', args.test)]},
                'n_validation': len(valid), 'n_test': len(test), 'draft_order': order, 'seed': SEED,
                'validation_rouge_l': development.to_dict(), 'limit': LIMIT, 'model': args.model.name, 'threads': args.threads,
                'python': platform.python_version(), 'timed_scope': 'warm local server, sequential request times plus solver or ranker'}
    (out / 'run.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
