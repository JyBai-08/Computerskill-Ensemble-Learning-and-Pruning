"""Compare paired CART and CART/ExtraTree pools on the published data splits."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
from threadpoolctl import threadpool_limits

from experiments.run_brier import evaluate, input_cases, read_case, write_csv
from pool_ensemble.brier import greedy_brier


def fit_pair(x, y, train, evaluation, depth, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 771]))
    cart, mixed = [], []
    for member in range(100):
        sample = rng.choice(train, size=len(train), replace=True)
        model_seed = int(rng.integers(0, 2**31))
        options = {"max_depth": depth, "min_samples_leaf": 2, "random_state": model_seed}
        prediction = DecisionTreeClassifier(**options).fit(x[sample], y[sample]).predict(evaluation)
        cart.append(prediction)
        if member % 2:
            prediction = ExtraTreeClassifier(**options).fit(x[sample], y[sample]).predict(evaluation)
        mixed.append(prediction)
    return {"cart": np.asarray(cart), "mixed": np.asarray(mixed)}


def error_overlap(predictions, labels):
    errors = predictions != labels
    n_models = len(errors)
    wrong_per_sample = errors.sum(axis=0)
    joint_error = np.mean(wrong_per_sample * (wrong_per_sample - 1)) / (n_models * (n_models - 1))
    rates = errors.mean(axis=1)
    independent = (rates.sum() ** 2 - np.square(rates).sum()) / (n_models * (n_models - 1))
    return {"mean_member_accuracy": 1 - rates.mean(), "joint_error": joint_error,
            "joint_error_excess": joint_error - independent}


def compare_case(case, frozen, data, out):
    with np.load(data) as raw, np.load(frozen) as split:
        x, y = raw["x"], raw["y"]
        train, valid, test = (split[f"{key}_indices"] for key in ("train", "val", "test"))
        np.testing.assert_array_equal(y[valid], split["val_labels"])
        np.testing.assert_array_equal(y[test], split["test_labels"])
    rows = []
    for depth in (4, 6):
        start = perf_counter()
        predictions = fit_pair(x, y, train, np.concatenate([x[valid], x[test]]), depth, case["seed"])
        seconds = perf_counter() - start
        np.testing.assert_array_equal(predictions["cart"][::2], predictions["mixed"][::2])
        for pool, combined in predictions.items():
            pv, pt = np.split(combined, [len(valid)], axis=1)
            rank = np.argsort(-(pv == y[valid]).sum(axis=1), kind="stable")
            brier = greedy_brier(pv, y[valid], 25)
            members = {"single": rank[:1], "top10": rank[:10], "brier10": brier[:10],
                       "brier25": brier, "full": np.arange(len(pv))}
            overlap = error_overlap(pt, y[test])
            for method, subset in members.items():
                rows.append({"dataset": case["dataset"], "seed": case["seed"], "depth": depth, "pool": pool,
                             "method": method, **evaluate(pt, y[test], subset), **overlap})
            name = f"{case['dataset']}__{case['seed']}__d{depth}__{pool}.npz"
            np.savez_compressed(out / name, val_predictions=pv, test_predictions=pt)
        print(case["dataset"], case["seed"], depth, f"{seconds:.2f} s", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("results/extensions/tree_pools"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(2031, 2041)))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, cases = [], []
    with threadpool_limits(limits=1):
        for path in input_cases(args.baseline):
            case, frozen = read_case(path, args.baseline)
            dataset = case["dataset"]
            if dataset in {"pen_digits", "dry_bean"} and case["seed"] in args.seeds:
                rows.extend(compare_case(case, frozen, args.baseline / "data" / dataset / "dataset.npz", args.output))
                cases.append({"dataset": dataset, "seed": case["seed"], "split_sha256": case["prediction_sha256"]})
    if not cases:
        parser.error("no matching Pen Digits or Dry Bean cases")
    write_csv(args.output / "scores.csv", rows)
    manifest = {"cases": cases, "pool_size": 100, "depths": [4, 6], "threads": 1,
                "scikit_learn": sklearn.__version__, "numpy": np.__version__,
                "recipe": "Paired bootstrap samples and tree seeds. Replace odd CART slots with ExtraTree."}
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
