"""Compare direct selection, optimized NumPy and compiled kernels at matching budgets."""

import argparse
import json
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from experiments.prepare_pools import DATASETS, ROOT
from experiments.cases import BUDGETS, REPEATS, SEEDS, read_validation_case
from pool_ensemble.macro_comp import select_macro_comp
from pool_ensemble.selection import select


METHODS = ("mrmr", "drep", "forward", "comp", "macro")


def benchmark_variants(drep_path):
    variants = {
        "mrmr": {
            "python_direct": ("mrmr_direct", {}),
            "python_optimized": ("mrmr_numpy_lookup", {}),
            "cpp_optimized": ("mrmr_lookup", {}),
        },
        "drep": {
            "python_direct": ("drep", {}),
            "python_optimized": ("drep", {"drep_backend": "numpy_incremental"}),
            "cpp_prior": ("drep", {"drep_backend": "cpp"}),
            "cpp_optimized": ("drep", {"drep_backend": "cpp_incremental"}),
        },
        "forward": {
            "python_direct": ("forward", {}),
            "python_optimized": ("forward_lookup", {}),
            "cpp_optimized": ("forward_cpp", {}),
        },
    }
    for method in ("comp", "macro"):
        variants[method] = {
            name: (method, {"backend": backend, "balanced": method == "macro"})
            for name, backend in (
                ("python_direct", "numpy"),
                ("python_optimized", "numpy_bitset"),
                ("python_incremental", "numpy_incremental"),
                ("cpp_prior", "cpp"),
                ("cpp_optimized", "cpp_bitset"),
                ("cpp_incremental", "cpp_incremental"),
            )
        }
    if drep_path:
        drep = variants['drep']
        del drep['python_direct'], drep['cpp_prior']
        for threads in (1, 2, 4):
            drep[f'cpp_path_{threads}'] = (
                'drep',
                {'drep_backend': 'cpp_path', 'drep_threads': threads},
            )
    return variants


def verify_selection(result, reference, method, k, *, drep_path):
    np.testing.assert_array_equal(result.subsets[k], reference.subsets[k])
    if drep_path or method in {'comp', 'macro'}:
        if result.trace != reference.trace:
            raise AssertionError(f'Selection trace changed for {method} at K={k}')
        return 0.0
    fields = ["size", "model_id", "candidates_scored"]
    fields.extend(["candidate_ties"] if method == "mrmr" else ["validation_errors"])
    actual_path = [[row[key] for key in fields] for row in result.trace]
    reference_path = [[row[key] for key in fields] for row in reference.trace]
    if actual_path != reference_path:
        raise AssertionError(f"Selection trace changed for {method} at K={k}")
    if method == "mrmr":
        scores = [row["information_score_nats"] for row in result.trace]
        expected = [row["information_score_nats"] for row in reference.trace]
        np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-12)
        return float(np.max(np.abs(np.subtract(scores, expected))))
    return 0.0


def benchmark_case(dataset, seed, budgets, repeats, methods, *, drep_path=False):
    records, predictions, labels = read_validation_case(dataset, seed)
    archived = {
        (row["method"], row["k"]): row["members"] for row in records if row["method"] in methods
    }
    variants = benchmark_variants(drep_path)
    rng = np.random.default_rng(seed + 38021)
    timing_rows, checks = [], []
    for k in budgets:
        for method in methods:
            config = variants[method]

            def run(backend):
                selector, options = config[backend]
                if method in {"comp", "macro"}:
                    return select_macro_comp(predictions, labels, (k,), **options)
                return select(predictions, labels, (k,), selector, **options)

            reference = run("python_optimized" if drep_path else "python_direct")
            if reference.subsets[k].tolist() != archived[method, k]:
                raise AssertionError(f"Frozen baseline changed for {dataset}/{seed}/{method}/{k}")

            for backend in config:
                result = run(backend)
                score_error = verify_selection(result, reference, method, k, drep_path=drep_path)
                checks.append(
                    (
                        dataset,
                        seed,
                        k,
                        method,
                        backend,
                        score_error,
                        result.metadata.get('threads', 1),
                    )
                )
            for repeat in range(repeats):
                for backend in rng.permutation(list(config)):
                    start = perf_counter_ns()
                    result = run(backend)
                    elapsed = perf_counter_ns() - start
                    verify_selection(result, reference, method, k, drep_path=drep_path)
                    timing_rows.append((dataset, seed, k, method, str(backend), repeat, elapsed))
    return timing_rows, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--budgets", nargs="+", type=int, choices=BUDGETS, default=BUDGETS)
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument(
        "--drep-path",
        action="store_true",
        help="Compare the DREP NumPy and per-round C++ baselines with the full C++ path",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    methods = (
        tuple(args.methods)
        if args.methods is not None
        else (('drep',) if args.drep_path else METHODS[:3])
    )
    if args.drep_path and methods != ('drep',):
        parser.error('--drep-path requires DREP as the only method')
    if args.drep_path:
        study = 'drep_openmp'
    elif set(methods) == {'comp', 'macro'}:
        study = 'comp_macro'
    else:
        study = 'selectors'
    output = args.output or ROOT / 'build' / 'replay' / 'timing' / study
    output.mkdir(exist_ok=True, parents=True)

    times, checks = [], []
    with threadpool_limits(limits=1):
        for dataset in args.datasets:
            for seed in args.seeds:
                observations, verified = benchmark_case(
                    dataset,
                    seed,
                    args.budgets,
                    REPEATS,
                    methods,
                    drep_path=args.drep_path,
                )
                times.extend(observations)
                checks.extend(verified)
            print(f"Finished {dataset}: {len(args.seeds)} seeds", flush=True)
        threadpools = threadpool_info()

    keys = ["dataset", "seed", "k", "method", "backend"]
    timings = pd.DataFrame(times, columns=[*keys, "repeat", "nanoseconds"])
    verification = pd.DataFrame(checks, columns=[*keys, "max_score_error_nats", "threads"])
    timings.to_csv(output / "timings.csv", index=False)
    verification.to_csv(output / "verification.csv", index=False)

    medians = timings.groupby(keys).nanoseconds.median().unstack("backend") / 1e6
    dataset_summary = medians.groupby(["dataset", "k", "method"]).median()
    for numerator, denominator in (
        ("python_direct", "python_optimized"),
        ("python_optimized", "cpp_optimized"),
        ("python_direct", "cpp_optimized"),
        ("cpp_prior", "cpp_optimized"),
        ("python_optimized", "cpp_path_1"),
        ("cpp_optimized", "cpp_path_1"),
        ("cpp_path_1", "cpp_path_2"),
        ("cpp_path_1", "cpp_path_4"),
    ):
        if numerator not in medians or denominator not in medians:
            continue
        ratios = (medians[numerator] / medians[denominator]).dropna()
        dataset_summary[f"{numerator}_over_{denominator}"] = ratios.groupby(
            ["dataset", "k", "method"]
        ).median()
    dataset_summary.to_csv(output / "summary.csv")
    if {"comp", "macro"} <= set(methods):
        comp = medians.xs("comp", level="method")
        macro = medians.xs("macro", level="method")
        comparisons = pd.DataFrame(
            {
                "comp_numpy_over_macro_numpy_bitset": comp.python_direct / macro.python_optimized,
                "comp_numpy_over_macro_cpp_bitset": comp.python_direct / macro.cpp_optimized,
                "comp_cpp_over_macro_cpp_bitset": comp.cpp_prior / macro.cpp_optimized,
                "comp_cpp_bitset_over_macro_cpp_bitset": comp.cpp_optimized / macro.cpp_optimized,
                "comp_numpy_over_macro_numpy_incremental": comp.python_direct
                / macro.python_incremental,
                "comp_cpp_over_macro_cpp_incremental": comp.cpp_prior / macro.cpp_incremental,
            }
        )
        comparisons.groupby(["dataset", "k"]).median().to_csv(output / "comp_macro_ratios.csv")

    metadata = {
        "datasets": args.datasets,
        "seeds": args.seeds,
        "budgets": args.budgets,
        "methods": methods,
        "drep_path": args.drep_path,
        "candidates": 100,
        "repeats": REPEATS,
        "python": sys.version,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "threadpools": threadpools,
        "cpp": {
            name: json.loads((ROOT / "build" / name / "build.json").read_text(encoding="utf-8"))
            for name in ("comp_native", "selector_native")
        },
        "scope": "loaded validation predictions to selection result",
        "ratio": "median over seeds of the paired within-seed median timing ratios",
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(dataset_summary.xs(max(args.budgets), level="k").round(3).to_string())


if __name__ == "__main__":
    main()
