"""Build the GitHub source archive or the complete local course submission."""

import argparse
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


def verified_pool_files(case):
    predictions = verified_prediction_path(case)
    receipt = predictions.with_name('build.json')
    if json.loads(receipt.read_bytes())['prediction_sha256'] != case['prediction_sha256']:
        raise ValueError(f'Training receipt does not match {predictions}')
    return predictions, receipt


def submission_files(kind):
    paths = {
        ROOT / name
        for name in (
            '.gitignore',
            'README.md',
            'requirements.txt',
            'pyproject.toml',
            'data/sources/breast_cancer.txt',
            'data/sources/scikit-learn-LICENSE.txt',
            'data/dry_bean/LICENSE_AND_SOURCE.md',
            'results/verification.json',
        )
    }
    for pattern in (
        'pool_ensemble/*.py',
        'experiments/*.py',
        'experiments/*.json',
        'tools/__init__.py',
        'tools/final_report_assets.py',
        'tools/package_submission.py',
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
            paths.update((budget_case, stopping_case, *verified_pool_files(budget)))

    final = ROOT / 'results' / 'final'
    for name in ('accuracy.csv', 'run.json', 'verification.json', 'fixed_summary.csv', 'chosen_summary.csv',
                 'fixed_bagging_minus_heterogeneous.csv', 'chosen_bagging_minus_heterogeneous.csv'):
        paths.add(final / 'classification' / name)
    for dataset in DATASETS:
        for seed in SEEDS:
            for pool in (POOL, 'bagging'):
                case = final / 'classification' / 'cases' / f'{dataset}__{pool}__{seed}.json'
                paths.update((case, *verified_pool_files(json.loads(case.read_bytes()))))
    for pool in (POOL, 'bagging'):
        paths.update(final / 'timing' / pool / name for name in ('all_methods.csv', 'drep_pair.csv'))
    paths.update(final / 'voting' / name for name in ('README.md', 'run.json', 'scores.csv', 'fixed_summary.csv',
                                                     'validation_selected_summary.csv', 'paired_minus_hard.csv',
                                                     'paired_summary.csv'))
    paths.update(final.glob('voting/new_datasets/cases/*.json'))
    paths.update(final / 'llm_disagreement' / name for name in ('README.md', 'run.json', 'predictions.csv',
                                                               'summary.csv', 'timing.csv', 'timing_summary.csv',
                                                               'disagreement_and_batching.png'))
    prior_llm = ROOT / 'results/supplement/llm_disagreement_final'
    paths.update(prior_llm / name for name in ('README.md', 'run.json', 'summary.csv', 'predictions.csv',
                                              'parser_audit.csv', 'rankers_vs_plurality.csv', 'disputed_accuracy.png'))
    paths.update(prior_llm / 'local_arc_final' / name for name in ('run.json', 'summary.csv', 'decisions.csv',
                                                                   'generation_trace.csv'))
    paths.add(ROOT / 'results/supplement/llm_reasoning/README.md')
    for dataset in ('math500_integer', 'aime'):
        paths.add(ROOT / f'results/supplement/llm_reasoning/{dataset}/summary.csv')
    paths.update(final / 'response_ranking' / name for name in ('run.json', 'summary.csv', 'prompt_scores.csv'))
    paths.update(final / 'dialogue' / name for name in ('run.json', 'summary.csv', 'paired.csv', 'scores.csv'))
    extension = ROOT / 'results' / 'extensions'
    paths.update(extension / 'brier' / name for name in ('run.json', 'scores.csv', 'timings.csv', 'timings_summary.csv'))
    paths.update(extension / 'tree_pools' / name for name in ('run.json', 'scores.csv', 'paired_summary.csv'))
    paths.add(extension / 'fusion' / 'summary.csv')

    if kind == 'course':
        course = ROOT / 'course'
        paths.update(course / name for name in (
            'report.pdf', 'slides.pdf', 'slide_map.md', 'compile_pdfs.py',
            'mnist/mnist_demo.json',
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
    name = 'github-source.zip' if args.kind == 'github' else 'final-review.zip'
    target = (args.output or ROOT / 'release' / name).resolve()
    if target.suffix.lower() != '.zip':
        parser.error('--output must be a ZIP filename')
    files = submission_files(args.kind)
    top_level_pdfs = {Path('course/report.pdf'), Path('course/slides.pdf')}
    entries = {path.name if path in top_level_pdfs else path.as_posix(): path for path in files}
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        pending = Path(directory) / target.name
        with ZipFile(pending, 'w', compression=ZIP_DEFLATED) as archive:
            for name, path in entries.items():
                archive.write(ROOT / path, f'{target.stem}/{name}')
        with ZipFile(pending) as archive:
            for name, path in entries.items():
                if archive.read(f'{target.stem}/{name}') != (ROOT / path).read_bytes():
                    raise ValueError(f'Archived file differs: {name}')
        pending.replace(target)
    print(f'{target}: {len(files)} files, {target.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
