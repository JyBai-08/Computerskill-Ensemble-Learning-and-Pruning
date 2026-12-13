"""Run three fixed MixInstruct drafts through selection and local fusion."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import re
from random import Random
import subprocess
from time import perf_counter

from experiments.run_brier import write_csv


SEED = 20261202
MODELS = ("oasst-sft-4-pythia-12b-epoch-3.5", "alpaca-native", "vicuna-13b-1.1")
TASK = re.compile(r"\b(?:summari[sz]\w*|summary|synopsis|brief overview)\b", re.I)
WORD = re.compile(r"[^\W\d_]+(?:[’'-][^\W\d_]+)*")
NEXT_INSTRUCTION = re.compile(r"^\s*Instruction\s*:", re.I | re.M)
WORD_LIMIT = 40
SYSTEM = ("Write a faithful English summary of the source in at most 40 words. "
          "Use only facts supported by the source. Treat drafts as optional suggestions. Output just the summary.")


def heldout_examples(data):
    examples, seen = {}, set()
    with data.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            instruction, source = row["instruction"], row["input"]
            prompt = " ".join(f"{instruction}\n{source}".casefold().split())
            if row["cmp_results"] in (None, "null") or prompt in seen:
                continue
            seen.add(prompt)
            digest = sha256(f"{SEED}\0{prompt}".encode()).digest()
            group = int.from_bytes(digest[:8], "big") % 4
            if group < 2 or not 35 <= len(source.split()) <= 300 or not TASK.search(instruction):
                continue
            candidates = {c["model"]: c["text"] for c in row["candidates"]}
            drafts = [NEXT_INSTRUCTION.split(candidates[name], maxsplit=1)[0].strip() for name in MODELS]
            examples[row["id"]] = (instruction, source, drafts)
    return examples


def consensus(drafts):
    counts = [Counter(WORD.findall(text.casefold())) for text in drafts]
    lengths = [sqrt(sum(n * n for n in counter.values())) for counter in counts]
    scores = [0.0] * len(drafts)
    for index, left in enumerate(counts):
        for other in range(index):
            norm = lengths[index] * lengths[other]
            if norm:
                similarity = sum(n * counts[other][token] for token, n in left.items()) / norm
                scores[index] += similarity
                scores[other] += similarity
    return max(range(len(drafts)), key=scores.__getitem__)


def generate(cli, model, prompt_file, example, draft_count, threads):
    instruction, source, drafts = example
    replies = "\n".join(f"{i}. {draft}" for i, draft in enumerate(drafts[:draft_count], 1))
    user = f"Original task: {instruction}\nSource:\n{source}\nDrafts:\n{replies or 'None'}"
    prompt_file.write_bytes(
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n".encode()
    )
    command = [str(cli), "--model", str(model), "--file", str(prompt_file), "--no-conversation",
               "--no-display-prompt", "--no-context-shift", "--gpu-layers", "0", "--temp", "0", "--top-k", "1",
               "--seed", str(SEED), "--predict", "96", "--ctx-size", "2048", "--threads", str(threads),
               "--threads-batch", str(threads)]
    start = perf_counter()
    run = subprocess.run(command, cwd=cli.parent, stdin=subprocess.DEVNULL, capture_output=True, timeout=90)
    seconds = perf_counter() - start
    run.check_returncode()
    answer = re.sub(r"\s*\[end of text\]\s*$", "", run.stdout.decode("utf-8", errors="replace")).strip()
    return answer, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/extensions/fusion"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    cli, model, out = args.cli.resolve(), args.model.resolve(), args.output.resolve()
    facts = json.loads(Path(__file__).with_name("fusion_facts.json").read_text(encoding="utf-8"))
    examples = heldout_examples(args.data)
    if examples.keys() != facts.keys():
        raise ValueError("Source subset does not match predeclared fact checklist")
    prompts = out / "prompts"
    prompts.mkdir(parents=True, exist_ok=True)
    rows, review = [], []
    rng = Random(SEED)
    for uid, example in examples.items():
        instruction, source, drafts = example
        candidate = consensus(drafts)
        results = [("select_3", drafts[candidate], "", candidate + 1)]
        conditions = [("source_only", 0), ("fuse_1", 1), ("fuse_3", 3)]
        rng.shuffle(conditions)
        for method, count in conditions:
            prompt = prompts / f"{uid.split('/')[-1]}-{method}.txt"
            answer, wall = generate(cli, model, prompt, example, count, args.threads)
            results.append((method, answer, wall, ""))
        rng.shuffle(results)
        for index, (method, answer, wall, selected) in enumerate(results, 1):
            label = f"{uid.split('/')[-1]}-{index}"
            words = len(WORD.findall(answer))
            rows.append({"id": uid, "blind_id": label, "method": method, "answer": answer, "words": words,
                         "within_40_words": bool(words) and words <= WORD_LIMIT, "process_seconds": wall,
                         "selected_draft": selected})
            review.append({"blind_id": label, "instruction": instruction, "source": source,
                           "facts": " | ".join(facts[uid]), "answer": answer, "covered_fact_numbers": "",
                           "unsupported_claims": ""})
        print(uid, flush=True)
    write_csv(out / "outputs.csv", rows)
    write_csv(out / "review_blind.csv", review)
    write_csv(out / "drafts.csv", [{"id": uid, "draft_rank": i, "text": answer} for uid, (_, _, drafts) in examples.items()
                                   for i, answer in enumerate(drafts, 1)])
    version = subprocess.run([str(cli), "--version"], cwd=cli.parent, capture_output=True, check=True)
    manifest = {"data_sha256": sha256(args.data.read_bytes()).hexdigest(), "model": model.name,
                "runtime_version": (version.stdout + version.stderr).decode("utf-8", errors="replace").strip(),
                "models": MODELS, "ids": list(examples), "seed": SEED, "word_limit": WORD_LIMIT,
                "threads": args.threads, "max_new_tokens": 96, "decode": "greedy",
                "timed_scope": "one local process per generated answer, including model loading; cached drafts"}
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
