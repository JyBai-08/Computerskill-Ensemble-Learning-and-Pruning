"""Compare greedy Brier with the published selections on the same splits."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from pool_ensemble.brier import brier_loss, greedy_brier
from pool_ensemble.selection import vote


BASELINES = {"full", "top_k", "forward", "mrmr", "macro"}
BUDGETS = (1, 10, 25, 40)


def direct_selection(predictions, labels, size):
    """Score every trial ensemble from its full class-count matrix."""
    classes = np.union1d(predictions, labels)
    encoded = np.searchsorted(classes, predictions)
    rows = np.arange(len(labels))
    truth = classes == labels[:, None]
    counts = np.zeros(truth.shape, dtype=np.int64)
    members = []
    available = list(range(len(predictions)))
    for step in range(1, size + 1):
        scores = []
        target = step * truth
        for candidate in available:
            trial = counts.copy()
            trial[rows, encoded[candidate]] += 1
            scores.append(np.square(trial - target).sum())
        winner = available.pop(int(np.argmin(scores)))
        members.append(winner)
        counts[rows, encoded[winner]] += 1
    return np.asarray(members, dtype=np.intp)


def evaluate(predictions, labels, members):
    selected = predictions[members]
    correct = vote(selected) == labels
    return {
        "accuracy": correct.mean(),
        "balanced_accuracy": np.mean([correct[labels == label].mean() for label in np.unique(labels)]),
        "brier": brier_loss(selected, labels),
    }


def input_cases(baseline):
    return sorted((baseline / "results/budget/cases").glob("*__heterogeneous__*.json"))


def read_case(path, baseline):
    case = json.loads(path.read_text(encoding="utf-8"))
    inputs = baseline / case["prediction_file"]
    if hashlib.sha256(inputs.read_bytes()).hexdigest() != case["prediction_sha256"]:
        raise ValueError(f"Prediction checksum mismatch: {inputs}")
    return case, inputs


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def compare_case(case, inputs, repeats):
    with np.load(inputs) as data:
        pv, yv, pt, yt = (data[key] for key in ("val_predictions", "val_labels", "test_predictions", "test_labels"))
    members = greedy_brier(pv, yv, max(BUDGETS))
    np.testing.assert_array_equal(members, direct_selection(pv, yv, max(BUDGETS)))
    keys = {"dataset": case["dataset"], "seed": case["seed"]}
    scores = []
    for record in case["records"]:
        if record["method"] not in BASELINES:
            continue
        observed = evaluate(pt, yt, record["members"])
        np.testing.assert_allclose(observed["accuracy"], record["test_accuracy"], rtol=0, atol=1e-12)
        scores.append({**keys, "k": record["k"], "method": record["method"],
                       "members": " ".join(map(str, record["members"])), **observed})
    for k in BUDGETS:
        scores.append({**keys, "k": k, "method": "brier", "members": " ".join(map(str, members[:k])),
                       **evaluate(pt, yt, members[:k])})
    timings = []
    methods = (direct_selection, greedy_brier)
    if repeats:
        for k in (10, 40):
            if k != max(BUDGETS):
                for function in methods:
                    function(pv, yv, k)
            for repeat in range(repeats):
                for function in (methods if repeat % 2 == 0 else methods[::-1]):
                    start = perf_counter()
                    function(pv, yv, k)
                    timings.append({**keys, "k": k, "repeat": repeat, "method": function.__name__,
                                    "n_models": len(pv), "n_validation": len(yv),
                                    "seconds": perf_counter() - start})
    return scores, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("results/extensions/brier"))
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    rows, timings, cases = [], [], []
    with threadpool_limits(limits=1):
        for path in input_cases(args.baseline):
            case, inputs = read_case(path, args.baseline)
            if args.seeds and case["seed"] not in args.seeds:
                continue
            scores, run = compare_case(case, inputs, args.repeats)
            rows.extend(scores)
            timings.extend(run)
            cases.append({"dataset": case["dataset"], "seed": case["seed"], "sha256": case["prediction_sha256"]})
            print(path.stem, flush=True)
    if not cases:
        parser.error("no frozen cases matched")
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "scores.csv", rows)
    if timings:
        write_csv(args.output / "timings.csv", timings)
    manifest = {"cases": cases, "budgets": BUDGETS, "threads": 1, "repeats": args.repeats,
                "python": platform.python_version(), "numpy": np.__version__, "system": platform.platform(),
                "cpu": platform.processor(), "timed_scope": "from loaded validation predictions to ordered subset",
                "accuracy_check_atol": 1e-12, "integer_selection_order_agrees": True}
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
