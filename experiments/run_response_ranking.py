"""Replay multi-LLM response selection on published MixInstruct pairwise preferences."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCE = "https://huggingface.co/datasets/llm-blender/mix-instruct/blob/main/test_data_prepared.jsonl"
EXPECTED_SHA256 = "eda4a320757876a37dfcecb21ec9a53a55bd4e3ad620216c3c777f5b542dfc78"
SEED = 20261202
WORD = re.compile(r"(?u)\b\w+\b")
PREFERENCE = {"A is better": 1.0, "B is better": 0.0, "Same good": 0.5, "Same bad": 0.5}
VECTORIZE = HashingVectorizer(
    token_pattern=WORD.pattern, ngram_range=(1, 2), alternate_sign=False, n_features=2**18
)


def prompt_partition(prompt):
    key = " ".join(prompt.casefold().split())
    if not key:
        raise ValueError("Missing instruction and input")
    digest = hashlib.sha256(f"{SEED}\0{key}".encode("utf-8")).digest()
    return key, int.from_bytes(digest[:8], "big") % 4


def encode_comparisons(comparisons, models):
    index = {model: i for i, model in enumerate(models)}
    duels = np.full((len(models), len(models)), np.nan)
    for pair, verdict in comparisons.items():
        a, b = pair.split(",")
        if a not in index or b not in index:
            continue
        i, j = index[a], index[b]
        if i == j or np.isfinite(duels[i, j]):
            raise ValueError(f"Repeated or self comparison: {pair}")
        duels[i, j] = PREFERENCE[verdict]
        duels[j, i] = 1.0 - duels[i, j]
    off_diagonal = ~np.eye(len(models), dtype=bool)
    assert np.isfinite(duels[off_diagonal]).all()
    assert np.all((duels + duels.T)[off_diagonal] == 1)
    return duels


def read_data(raw):
    if hashlib.sha256(raw.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise ValueError("The data file differs from the author's published SHA-256")
    groups = {0: [], 1: []}
    models = None
    seen_prompts = set()
    counts = Counter()
    for line in raw.open(encoding="utf-8"):
        row = json.loads(line)
        counts["raw"] += 1
        # The raw file includes both base MPT and instruction-tuned MPT.
        by_model = {c["model"]: c["text"] for c in row["candidates"] if c["model"] != "mpt-7b"}
        if models is None:
            models = tuple(sorted(by_model))
            assert len(models) == 11
        assert tuple(sorted(by_model)) == models
        comparisons = json.loads(row["cmp_results"])
        if comparisons is None:
            counts["without_judgments"] += 1
            continue
        prompt = f"{row['instruction']}\n{row['input']}".strip()
        key, partition = prompt_partition(prompt)
        if key in seen_prompts:
            counts["duplicate_scored_prompt"] += 1
            continue
        seen_prompts.add(key)
        if partition == 1:
            counts["previous_pilot"] += 1
            continue
        partition = 0 if partition == 0 else 1
        answers = [by_model[m] for m in models]
        vectors = VECTORIZE.transform([prompt, *answers])
        sims = (vectors @ vectors.T).toarray()
        assert sims.shape == (12, 12)
        # Selecting a smaller group below uses only that group's reply-to-reply similarities.
        lengths = np.array([len(tokens) for tokens in map(WORD.findall, answers)])
        type_counts = np.array([len(set(WORD.findall(a.casefold()))) for a in answers])
        log_lengths = np.log1p(lengths)
        features = np.column_stack((log_lengths, log_lengths**2,
                                    type_counts / np.maximum(lengths, 1), sims[0, 1:]))
        pair_sim = sims[1:, 1:].copy()
        np.fill_diagonal(pair_sim, 0)
        duels = encode_comparisons(comparisons, models)
        groups[partition].append((row["id"], pair_sim, features, duels))
    data = {}
    for key, rows in groups.items():
        ids, similarity, features, duels = zip(*rows, strict=True)
        duels = np.array(duels)
        quality = np.nansum(duels, axis=2) / (len(models) - 1)
        assert np.allclose(quality.mean(axis=1), 0.5)
        data[key] = (np.array(ids), np.array(similarity), np.array(features), duels, quality)
    counts.update({"development": len(data[0][0]), "held_out": len(data[1][0])})
    assert sum(counts[k] for k in counts if k != "raw") == counts["raw"]
    return models, data, counts


def consensus(similarity, members):
    among = similarity[:, members, :][:, :, members]
    return among.sum(axis=2) / max(1, len(members) - 1)


def consensus_pick(similarity, members):
    return members[consensus(similarity, members).argmax(axis=1)]


def rank_features(data, members):
    features = data[2][:, members, :]
    identifiers = np.broadcast_to(np.eye(data[2].shape[1])[members], (*features.shape[:2], data[2].shape[1]))
    agreement = consensus(data[1], members)
    return np.concatenate((identifiers, features, agreement[:, :, None]), axis=2)


def ridge_pick(dev, hold, members):
    dev_x = rank_features(dev, members)
    ranker = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ranker.fit(dev_x.reshape(-1, dev_x.shape[-1]), dev[4][:, members].ravel())
    hold_x = rank_features(hold, members)
    scores = ranker.predict(hold_x.reshape(-1, hold_x.shape[-1])).reshape(hold_x.shape[:2])
    return members[scores.argmax(axis=1)]


def coverage_order(quality):
    """Greedily improve the best available development candidate per prompt."""
    available = list(range(quality.shape[1]))
    current = np.zeros(len(quality))
    order = []
    while available:
        gains = np.maximum(quality[:, available], current[:, None]).mean(axis=0)
        member = available.pop(int(gains.argmax()))
        order.append(member)
        current = np.maximum(current, quality[:, member])
    return np.asarray(order)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/final/response_ranking"))
    args = parser.parse_args()
    start = perf_counter()
    models, data, counts = read_data(args.data)
    dev, hold = data[0], data[1]
    top = np.argsort(-dev[4].mean(axis=0), kind="stable")
    coverage = coverage_order(dev[4])
    hold_rows = np.arange(len(hold[0]))
    rng = np.random.default_rng(SEED)
    bootstrap = rng.integers(len(hold_rows), size=(1000, len(hold_rows)))
    reference = hold[4][:, top[0]]
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    raw = {}
    summary = []
    for k in (1, 3, 5, 11):
        for panel, order in (("top_k", top), ("coverage", coverage)):
            subset = np.sort(order[:k])
            picks = {"consensus": consensus_pick(hold[1], subset), "ridge": ridge_pick(dev, hold, subset),
                     "oracle": subset[hold[4][:, subset].argmax(axis=1)]}
            for rule, selected in picks.items():
                raw[(k, panel, rule)] = hold[4][hold_rows, selected]
        random_scores = []
        for _ in range(20):
            group = np.sort(rng.choice(len(models), k, replace=False))
            selected = consensus_pick(hold[1], group)
            random_scores.append(hold[4][hold_rows, selected])
        raw[k, "random_20", "consensus"] = np.mean(random_scores, axis=0)
    for (k, panel, rule), score in raw.items():
        delta = score - reference
        low, high = np.quantile(delta[bootstrap].mean(axis=1), (.025, .975))
        summary.append({"k": k, "panel": panel, "rule": rule, "n": len(score),
                        "win_share": score.mean(), "delta_single": delta.mean(),
                        "lower": low, "upper": high})
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    with (output / "prompt_scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["prompt_id", *(f"{k}/{p}/{r}" for k, p, r in raw)])
        writer.writerows(zip(hold[0], *raw.values(), strict=True))
    manifest = {"source": SOURCE, "sha256": EXPECTED_SHA256, "seed": SEED, "counts": counts,
                "top_order": [models[i] for i in top], "coverage_order": [models[i] for i in coverage],
                "test_partitions": [2, 3], "timed_scope": "offline replay of existing drafts",
                "seconds": perf_counter() - start}
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(manifest, flush=True)


if __name__ == "__main__":
    main()
