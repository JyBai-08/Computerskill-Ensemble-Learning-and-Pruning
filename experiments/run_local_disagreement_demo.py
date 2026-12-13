"""Run two distinct CPU models and review only their disputed final answers."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter
from urllib.request import Request, urlopen

import pandas as pd

from experiments.run_dialogue import model_server
from experiments.run_disagreement_selection import choice_answer


def prompt_reply(base, instruction, task, options):
    prompt = (f'<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n{task}<|im_end|>\n'
              '<|im_start|>assistant\n')
    query = {'prompt': prompt, 'n_predict': 4, 'temperature': 0, 'cache_prompt': False,
             'grammar': f'root ::= [{options}]'}
    request = Request(f'{base}/completion', json.dumps(query).encode(), {'Content-Type': 'application/json'})
    start = perf_counter()
    with urlopen(request, timeout=90) as response:
        row = json.load(response)
    text = row['content'].strip()
    return {'text': text, 'answer': choice_answer(text, options), 'elapsed': perf_counter() - start,
            'input_tokens': row['timings']['prompt_n'], 'output_tokens': row['timings']['predicted_n']}


def solver(base, item):
    return prompt_reply(base, 'Answer the multiple-choice science question. Return one letter only.', item['prompt'], 'ABCD')


def verifier(base, item, drafts):
    task = f"{item['prompt']}\nTwo solvers proposed {drafts[0]} and {drafts[1]}, in that order."
    return prompt_reply(base, 'Check the question independently and choose one of the proposed letters.',
                        task, ''.join(sorted(drafts)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--items', type=Path, default=Path('build/llm-reasoning-source/items_snapshot.json'))
    parser.add_argument('--server', type=Path, required=True)
    parser.add_argument('--smol', type=Path, required=True)
    parser.add_argument('--qwen', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('results/supplement/llm_disagreement_final/local_demo'))
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument('--port', type=int, default=18072)
    parser.add_argument('--n-development', type=int, default=16)
    parser.add_argument('--n-test', type=int, default=24)
    parser.add_argument('--skip', type=int, default=0)
    args = parser.parse_args()
    models = {'smol': args.smol.resolve(), 'qwen': args.qwen.resolve()}
    items = json.loads(args.items.read_bytes())
    eligible = [qid for qid, item in items.items() if item.get('dataset') == 'arc' and item['gold'] in 'ABCD']
    count = args.n_development + args.n_test
    ids = sorted(eligible, key=lambda qid: sha256(f'local-demo-20261206/{qid}'.encode()).digest())[args.skip:args.skip + count]
    development, test = ids[:args.n_development], ids[args.n_development:]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    observed, reviews = {}, {}
    for name, model in models.items():
        logs = out / name
        logs.mkdir(exist_ok=True)
        with model_server(args.server.resolve(), model, logs, args.threads, args.port) as base:
            solver(base, items[development[0]])
            observed[name] = {qid: solver(base, items[qid]) for qid in ids}
            print(name, len(ids), 'generated answers', flush=True)
            if name == 'qwen':
                for qid in test:
                    a, b = (observed[member][qid]['answer'] for member in models)
                    if a is None or b is None or a == b:
                        continue
                    drafts = [b, a] if sha256(qid.encode()).digest()[0] % 2 else [a, b]
                    reviews[qid] = (verifier(base, items[qid], drafts), verifier(base, items[qid], drafts[::-1]))
    rank = sorted(models, key=lambda name: -sum(observed[name][qid]['answer'] == items[qid]['gold']
                                                 for qid in development))
    decisions, traces = [], []
    for qid in ids:
        gold = items[qid]['gold']
        split = 'development' if qid in development else 'test'
        for name in models:
            traces.append({'qid': qid, 'split': split, 'stage': name, **observed[name][qid]})
        for i, review in enumerate(reviews.get(qid, ()), 1):
            traces.append({'qid': qid, 'split': split, 'stage': f'review_order_{i}', **review})
        if split == 'development':
            continue
        first, second = [observed[name][qid] for name in rank]
        values = {first['answer'], second['answer']} - {None}
        backup = first['answer'] if first['answer'] is not None else second['answer']
        local_reviews = reviews.get(qid, ())
        reviewed = local_reviews[0]['answer'] if local_reviews and local_reviews[0]['answer'] in values else backup
        stable = reviewed if local_reviews and reviewed == local_reviews[1]['answer'] else backup
        methods = [('anchor', first['answer'], [first]), ('fallback', backup, [first, second]),
                   ('review', reviewed, [first, second, *local_reviews[:1]]),
                   ('stable_review', stable, [first, second, *local_reviews]),
                   ('oracle', gold if gold in values else backup, [first, second])]
        for method, answer, used in methods:
            decisions.append({'qid': qid, 'method': method, 'disagreement': len(values) > 1, 'gold': gold,
                              'answer': answer, 'correct': int(answer == gold), 'calls': len(used),
                              'elapsed_seconds': sum(row['elapsed'] for row in used),
                              'output_tokens': sum(row['output_tokens'] for row in used)})
    table = pd.DataFrame(decisions)
    table.to_csv(out / 'decisions.csv', index=False)
    pd.DataFrame(traces).to_csv(out / 'generation_trace.csv', index=False)
    table.groupby(['method', 'disagreement']).agg(n=('qid', 'size'), correct=('correct', 'sum'),
                                                   mean_calls=('calls', 'mean'),
                                                   mean_seconds=('elapsed_seconds', 'mean')).to_csv(out / 'summary.csv')
    manifest = {'dataset': 'ARC', 'rank': rank, 'threads': args.threads, 'skipped_pilot_questions': args.skip,
                'development': development, 'test': test,
                'model_files': {name: {'name': path.name, 'sha256': sha256(path.read_bytes()).hexdigest()}
                                for name, path in models.items()},
                'python': platform.python_version(), 'reviews': len(reviews),
                'review_order_flips': sum(first['answer'] != second['answer'] for first, second in reviews.values()),
                'timed_scope': 'Sequential warm server request times, excludes loading model and startup'}
    (out / 'run.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
