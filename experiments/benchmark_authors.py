"""Compare released DREP and mRMR implementations on frozen validation predictions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat
from threadpoolctl import threadpool_limits

from experiments.audit_rules import binary_data, drep_binary_order, load_case
from experiments.prepare_pools import DATASETS, ROOT
from experiments.cases import REPEATS, SEEDS
from pool_ensemble.selection import select


MRMR_BUILD = ROOT / "build" / "mrmr_author"
MRMR_ARCHIVE_HASH = "2baeda240dbfee8e9d723d21728856ce495159aee206fe2d25dd945c85339a39"


def build_author_mrmr(compiler):
    source = MRMR_BUILD / "mrmr_c_src"
    archive = MRMR_BUILD / "mrmr_c_src.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != MRMR_ARCHIVE_HASH:
        raise ValueError(
            "The downloaded archive does not match the audited Peng Lab release"
        )
    source.mkdir(exist_ok=True)
    with ZipFile(archive) as release:
        for member in release.namelist():
            path = Path(member)
            if path.parent.name == source.name and path.suffix in {".c", ".cpp", ".h"}:
                (source / path.name).write_bytes(release.read(member))
    code = (source / "mrmr.cpp").read_bytes().replace(b"\r\n", b"\n")
    selection = b"  long *feaInd =\n    mRMR_selection (myData, nfea, FeaSelectionMethod (select_method));"
    if code.count(selection) != 1:
        raise ValueError("Expected exactly one original CLI selection call")
    instrumented = b"#include <chrono>\n" + code.replace(
        selection,
        b"  const auto start = std::chrono::steady_clock::now();\n"
        + selection
        + b"\n  const auto end = std::chrono::steady_clock::now();\n"
        + b'  fprintf(stderr,"selection_ns=%lld\\n", static_cast<long long>(\n'
        + b"      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()));\n",
    )
    generated = MRMR_BUILD / "mrmr_timed.cpp"
    generated.write_bytes(instrumented)
    targets = []
    for input_file, stem in ((source / "mrmr.cpp", "mrmr"), (generated, "mrmr_timed")):
        target = MRMR_BUILD / (stem + (".exe" if os.name == "nt" else ""))
        subprocess.run(
            [
                compiler,
                "-O2",
                "-Wno-write-strings",
                "-Wno-register",
                "-I",
                str(source),
                str(input_file),
                str(source / "gnu_getline.c"),
                "-o",
                str(target),
            ],
            cwd=MRMR_BUILD,
            check=True,
        )
        targets.append(target)
    return targets, subprocess.check_output(
        [compiler, "--version"], text=True
    ).splitlines()[0]


def run_author_mrmr(program, csv_path, labels, k):
    result = subprocess.run(
        [
            str(program),
            "-i",
            str(csv_path),
            "-m",
            "MID",
            "-s",
            str(labels),
            "-n",
            str(k),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    section = result.stdout.split("*** mRMR features ***", 1)[1]
    records = re.findall(r"^\s*(\d+)[ \t]+(\d+)[ \t]+m(\d+)[ \t]+", section, re.M)
    if len(records) != k or any(
        int(r) != i or int(c) - 1 != int(m) for i, (r, c, m) in enumerate(records, 1)
    ):
        raise ValueError(f"Invalid author output for {csv_path.name}, K={k}")
    members = [int(m) for _, _, m in records]
    if len(set(members)) != k:
        raise ValueError("Author mRMR returned duplicate members")
    timing = re.search(r"^selection_ns=(\d+)$", result.stderr, re.M)
    return members, int(timing[1]) if timing else None


def measured(function):
    start = perf_counter_ns()
    result = function()
    return result, perf_counter_ns() - start


def compare_mrmr(programs, datasets, seeds, k):
    rows, paths = [], []
    csv_path = MRMR_BUILD / "case.csv"
    for dataset in datasets:
        for seed in seeds:
            p, y, _, _ = load_case(dataset, seed)
            np.savetxt(
                csv_path,
                np.column_stack((y, p.T)),
                fmt="%d",
                delimiter=",",
                comments="",
                header=",".join(["truth", *(f"m{i}" for i in range(len(p)))]),
            )
            reference, _ = run_author_mrmr(programs[0], csv_path, len(y), k)

            def author():
                return run_author_mrmr(programs[1], csv_path, len(y), k)

            def project(method):
                result, elapsed = measured(lambda: select(p, y, (k,), method))
                return [step["model_id"] for step in result.trace], elapsed

            runners = {
                "author_cpp": author,
                "project_numpy": lambda: project("mrmr_numpy_lookup"),
                "project_cpp": lambda: project("mrmr_lookup"),
            }
            expected = {name: run()[0] for name, run in runners.items()}
            if (
                expected["author_cpp"] != reference
                or expected["project_cpp"] != expected["project_numpy"]
            ):
                raise AssertionError(
                    "Author instrumentation or project backend changed its selection"
                )
            for repeat in range(REPEATS):
                for name in np.random.default_rng(seed + repeat).permutation(
                    list(runners)
                ):
                    order, elapsed = runners[name]()
                    if order != expected[name] or not elapsed or elapsed < 0:
                        raise AssertionError(
                            f"Inconsistent mRMR measurement for {name}/{dataset}/{seed}"
                        )
                    rows.append(("mrmr", dataset, seed, k, str(name), repeat, elapsed))
            project_order = expected["project_cpp"]
            paths.append(
                (
                    "mrmr",
                    dataset,
                    seed,
                    k,
                    reference == project_order,
                    len(set(reference) & set(project_order)),
                    k,
                    reference,
                    project_order,
                )
            )
        print(f"mRMR {dataset}: {len(seeds)} verified pools", flush=True)
    return rows, paths


def compare_drep(results_file):
    results = loadmat(results_file, squeeze_me=True)
    inputs = loadmat(results_file.with_name("inputs.mat"), squeeze_me=True)
    if not np.array_equal(results["seeds"], SEEDS):
        raise ValueError("MATLAB results do not cover the expected frozen pools")
    rows, paths = [], []
    for j, seed in enumerate(SEEDS):
        h, truth, _, _ = binary_data(seed)
        np.testing.assert_array_equal(inputs["H"][:, :, j], h)
        np.testing.assert_array_equal(inputs["y"][:, j], truth)
        p, y, _, _ = load_case("breast_cancer", seed)
        author = (results["orders"][:, j] - 1).tolist()
        k = len(author)

        def mirror():
            return drep_binary_order(h, truth, k, ties_free=True, package=True).tolist()

        def project(backend):
            result = select(p, y, (k,), "drep", drep_backend=backend)
            return [step["model_id"] for step in result.trace]

        runners = {
            "numpy_author_rule": mirror,
            "project_numpy": lambda: project("numpy_incremental"),
            "project_cpp": lambda: project("cpp_incremental"),
        }
        expected = {name: run() for name, run in runners.items()}
        if (
            expected["numpy_author_rule"] != author
            or expected["project_numpy"] != expected["project_cpp"]
        ):
            raise AssertionError(f"DREP verification failed for seed {seed}")
        for repeat, seconds in enumerate(results["seconds"][:, j]):
            rows.append(
                (
                    "drep",
                    "breast_cancer",
                    seed,
                    k,
                    "author_matlab",
                    repeat,
                    round(seconds * 1e9),
                )
            )
            for name in np.random.default_rng(seed + repeat).permutation(list(runners)):
                order, elapsed = measured(runners[name])
                if order != expected[name]:
                    raise AssertionError(
                        f"Inconsistent DREP measurement for {name}/{seed}"
                    )
                rows.append(
                    ("drep", "breast_cancer", seed, k, str(name), repeat, elapsed)
                )
        order = expected["project_cpp"]
        paths.append(
            (
                "drep",
                "breast_cancer",
                seed,
                k,
                author == order,
                len(set(author) & set(order)),
                len(set(author)),
                author,
                order,
            )
        )
    return rows, paths, str(results["matlab_version"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("mrmr", "drep"), required=True)
    parser.add_argument("--compiler", default=shutil.which("g++"))
    parser.add_argument("--k", type=int, default=40, choices=(10, 25, 40))
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument(
        "--matlab-results",
        type=Path,
        default=ROOT / "build" / "drep_author_timing" / "results.mat",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "build" / "replay" / "timing" / "author"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        if args.method == "mrmr":
            if not args.compiler:
                parser.error("Specify a GNU C++ compiler with --compiler")
            programs, compiler = build_author_mrmr(args.compiler)
            raw, routes = compare_mrmr(programs, args.datasets, args.seeds, args.k)
            metadata = {
                "compiler": compiler,
                "optimization": "-O2",
                "author_archive_sha256": MRMR_ARCHIVE_HASH,
                "author_scope": "original MID selection, after CSV input and before CLI cleanup",
            }
        else:
            raw, routes, version = compare_drep(args.matlab_results)
            metadata = {
                "matlab_version": version,
                "input_results": str(args.matlab_results),
                "author_scope": "original DREP function (binary and ceil(pool_size/2) rounds)",
            }
    keys = ["method", "dataset", "seed", "k"]
    timings = pd.DataFrame(raw, columns=[*keys, "backend", "repeat", "nanoseconds"])
    paths = pd.DataFrame(
        routes,
        columns=[
            *keys,
            "same_order",
            "shared_members",
            "author_unique",
            "author_order",
            "project_order",
        ],
    )
    per_seed = timings.groupby([*keys, "backend"]).nanoseconds.median().unstack() / 1e6
    summary = per_seed.groupby(["method", "dataset", "k"]).median()
    author = "author_cpp" if args.method == "mrmr" else "author_matlab"
    for backend in per_seed.columns.drop(author):
        ratios = per_seed[author] / per_seed[backend]
        summary[f"author_over_{backend}"] = ratios.groupby(
            ["method", "dataset", "k"]
        ).median()
    stem = args.method
    timings.to_csv(args.output / f"{stem}_timings.csv", index=False)
    paths.to_csv(args.output / f"{stem}_paths.csv", index=False)
    summary.to_csv(args.output / f"{stem}_summary.csv")
    (args.output / f"{stem}_run.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(summary.round(3).to_string())
    print(
        paths.groupby("dataset")[["same_order", "shared_members", "author_unique"]].agg(
            ["sum", "median"]
        )
    )


if __name__ == "__main__":
    main()
