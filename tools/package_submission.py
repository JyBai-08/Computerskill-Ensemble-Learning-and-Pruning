"""Build the GitHub source archive or the complete local course submission."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.prepare_pools import DATASETS, ROOT
from experiments.cases import (
    BUDGET_RESULTS,
    POOL,
    SEEDS,
    STOPPING_RESULTS,
    verified_prediction_path,
)


RESULT_FILES = {
    'budget': (
        'accuracy.csv',
        'timing.csv',
        'run.json',
        'audit.json',
        'baseline_rule_audit.json',
        'drep_binary_audit.csv',
        'budget_summary.csv',
        'validation_chosen_summary.csv',
        'paired_fixed_25.csv',
        'paired_validation_chosen.csv',
        'speed_summary.csv',
    ),
    'stopping': (
        'adaptive.csv',
        'timing_k.csv',
        'run.json',
        'audit.json',
        'ranking_protocol.csv',
        'stopping_summary.csv',
        'speed_by_k_summary.csv',
    ),
    'timing/selectors': ('run.json', 'timings.csv', 'verification.csv', 'summary.csv'),
    'timing/comp_macro': (
        'run.json',
        'timings.csv',
        'verification.csv',
        'summary.csv',
        'comp_macro_ratios.csv',
    ),
    'timing/drep_openmp': ('run.json', 'timings.csv', 'verification.csv', 'summary.csv'),
    'timing/python': ('all_methods.csv', 'drep_pair.csv'),
    'timing/author': tuple(
        f'{method}_{file}'
        for method in ('mrmr', 'drep')
        for file in ('run.json', 'paths.csv', 'timings.csv', 'summary.csv')
    ),
}
TEX_INPUT = re.compile(r'\\(?:input|includegraphics)(?:\[[^\]]*\])?\{([^}]+)\}')


def submission_files(kind):
    paths = {
        ROOT / name
        for name in (
            '.gitignore',
            'README.md',
            'requirements.txt',
            'pyproject.toml',
            'reproduce.py',
            'data/sources/breast_cancer.txt',
            'data/sources/scikit-learn-LICENSE.txt',
            'data/dry_bean/LICENSE_AND_SOURCE.md',
            'results/verification.json',
        )
    }
    for pattern in (
        'pool_ensemble/*.py',
        'experiments/*.py',
        'tools/*.py',
        'native/*.py',
        'native/*.cpp',
        'native/*.m',
        'tests/test_*.py',
    ):
        paths.update(ROOT.glob(pattern))
    paths.update(
        ROOT / 'data' / dataset / name
        for dataset in ('dry_bean', 'pen_digits')
        for name in ('dataset.npz', 'provenance.json')
    )
    for folder, names in RESULT_FILES.items():
        paths.update(ROOT / 'results' / folder / name for name in names)

    for dataset in DATASETS:
        for seed in SEEDS:
            case_file = f'{dataset}__{POOL}__{seed}.json'
            budget_case = BUDGET_RESULTS / 'cases' / case_file
            stopping_case = STOPPING_RESULTS / 'cases' / case_file
            budget = json.loads(budget_case.read_bytes())
            stopping = json.loads(stopping_case.read_bytes())
            if any(
                budget[key] != stopping[key] for key in ('prediction_file', 'prediction_sha256')
            ):
                raise ValueError(
                    f'Budget and stopping records reference different pools for {case_file}'
                )
            source = verified_prediction_path(budget)
            receipt = source.with_name('build.json')
            if json.loads(receipt.read_bytes())['prediction_sha256'] != budget['prediction_sha256']:
                raise ValueError(f'Training receipt does not match {source}')
            paths.update((budget_case, stopping_case, source, receipt))

    if kind == 'course':
        course = ROOT / 'course'
        paths.update(course / name for name in (
            'report.pdf', 'slides.pdf', 'slide_map.md', 'compile_pdfs.py',
            'mnist_demo.py', 'mnist/mnist_demo.json',
        ))
        pending = [course / name for name in ('report.tex', 'slides.tex')]
        allowed = (course, ROOT / 'results' / 'tables', ROOT / 'results' / 'figures')
        while pending:
            source = pending.pop().resolve()
            if not any(source.is_relative_to(directory) for directory in allowed):
                raise ValueError(f'Unexpected TeX dependency: {source}')
            if source in paths:
                continue
            paths.add(source)
            if source.suffix == '.tex':
                pending.extend(
                    course / name for name in TEX_INPUT.findall(source.read_text(encoding='utf-8'))
                )
    return sorted(path.resolve().relative_to(ROOT) for path in paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('github', 'course'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    name = 'github-source.zip' if args.kind == 'github' else 'final-学号待填.zip'
    target = (args.output or ROOT / 'release' / name).resolve()
    if target.suffix.lower() != '.zip':
        parser.error('--output must be a ZIP filename')
    files = submission_files(args.kind)
    checksums = {
        path.as_posix(): hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in files
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        pending = Path(directory) / target.name
        with ZipFile(pending, 'w', compression=ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(ROOT / path, f'{target.stem}/{path.as_posix()}')
            archive.writestr(
                f'{target.stem}/SHA256SUMS.json', json.dumps(checksums, indent=2) + '\n'
            )
        with ZipFile(pending) as archive:
            for name, expected in checksums.items():
                if hashlib.sha256(archive.read(f'{target.stem}/{name}')).hexdigest() != expected:
                    raise ValueError(f'Archived checksum mismatch: {name}')
        pending.replace(target)
    print(f'{target}: {len(files) + 1} files, {target.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
