import numpy as np
import pytest

from pool_ensemble.macro_comp import select_macro_comp
from pool_ensemble.native_comp import library as comp_library
from pool_ensemble.native_selectors import addition_errors, drep_path_function, library as selector_library
from pool_ensemble.selection import (
    candidate_errors,
    candidate_errors_exact,
    candidate_errors_lookup,
    select,
)


@pytest.fixture(params=("numpy", "cpp"))
def backend(request):
    if request.param == "cpp":
        try:
            selector_library()
        except RuntimeError:
            pytest.skip("Build optional selector kernels with --selectors")
    return request.param


@pytest.mark.parametrize("classes", [1, 2, 10])
def test_vote_lookup_matches_exact_numpy(classes, backend):
    rng = np.random.default_rng(100 + classes)
    predictions = rng.integers(classes, size=(12, 53), dtype=np.int32)
    predictions[1] = predictions[0]
    labels = rng.integers(classes, size=53, dtype=np.int32)
    ids = np.arange(len(predictions), dtype=np.int32)
    counts = rng.integers(8, size=(classes, 53), dtype=np.int32)
    expected = candidate_errors(counts, predictions, ids, 1, labels, 4)
    screened, _ = candidate_errors_exact(counts, predictions, ids, labels, 4)
    np.testing.assert_array_equal(screened, expected)
    lookup = (
        addition_errors(counts, predictions, labels, ids)
        if backend == "cpp"
        else candidate_errors_lookup(counts, predictions, ids, labels, 4)
    )
    np.testing.assert_array_equal(lookup, expected)

    budgets = (1, 4, 9, 12)
    forward = select(predictions, labels, budgets, "forward_exact")
    variant = "forward_cpp" if backend == "cpp" else "forward_lookup"
    actual = select(predictions, labels, budgets, variant)
    for k in budgets:
        np.testing.assert_array_equal(actual.subsets[k], forward.subsets[k])
    assert [row["validation_errors"] for row in actual.trace] == [
        row["validation_errors"] for row in forward.trace
    ]

    for rho in (0.25, 1.0):
        for natural_stop in (False, True):
            args = dict(rho=rho, natural_stop=natural_stop)
            baseline = select(predictions, labels, budgets, "drep", **args)
            accelerated = select(
                predictions,
                labels,
                budgets,
                "drep",
                drep_backend=f"{backend}_incremental",
                **args,
            )
            assert accelerated.trace == baseline.trace
            assert accelerated.metadata == baseline.metadata
            for k in baseline.subsets:
                np.testing.assert_array_equal(
                    accelerated.subsets[k], baseline.subsets[k]
                )


@pytest.mark.parametrize("classes", [1, 2, 10])
def test_mrmr_lookup_matches_scores_and_tie_breaks(classes, backend):
    rng = np.random.default_rng(classes + 11)
    labels = rng.integers(classes, size=71)
    predictions = rng.integers(classes, size=(12, 71))
    predictions[0] = labels
    predictions[1] = labels
    budgets = (1, 5, 12)
    expected = select(predictions, labels, budgets, "mrmr")
    optimized = "mrmr_lookup" if backend == "cpp" else "mrmr_numpy_lookup"
    for variant in ("mrmr_direct", optimized):
        actual = select(predictions, labels, budgets, variant)
        assert [r["model_id"] for r in actual.trace] == [
            r["model_id"] for r in expected.trace
        ]
        assert [r["candidate_ties"] for r in actual.trace] == [
            r["candidate_ties"] for r in expected.trace
        ]
        np.testing.assert_allclose(
            [r["information_score_nats"] for r in actual.trace],
            [r["information_score_nats"] for r in expected.trace],
            atol=1e-12,
            rtol=0,
        )


@pytest.mark.parametrize('classes', [1, 2, 7])
@pytest.mark.parametrize('threads', [1, 2, 4])
def test_drep_native_path_matches_reference(classes, threads):
    try:
        drep_path_function()
    except RuntimeError:
        pytest.skip('Build optional selector kernels with --selectors')
    rng = np.random.default_rng(3730 + classes)
    class_labels = np.arange(classes) * 4 - 9
    predictions = np.asfortranarray(rng.choice(class_labels, (11, 131)))
    labels = rng.choice(class_labels, 131)
    predictions[1] = predictions[0]
    budgets = (1, 4, 7, 11)
    for rho in (0.25, np.float32(0.1), 1.0):
        for natural_stop in (False, True):
            options = dict(rho=rho, natural_stop=natural_stop)
            reference = select(predictions, labels, budgets, 'drep', **options)
            native = select(predictions, labels, budgets, 'drep', drep_backend='cpp_path',
                            drep_threads=threads, **options)
            assert native.trace == reference.trace
            assert 1 <= native.metadata['threads'] <= threads
            assert {k: v for k, v in native.metadata.items() if k != 'threads'} == reference.metadata
            assert native.subsets.keys() == reference.subsets.keys() == native.reached_seconds.keys()
            for k in reference.subsets:
                np.testing.assert_array_equal(native.subsets[k], reference.subsets[k])
            times = list(native.reached_seconds.values())
            assert times == sorted(times) and times[0] > 0


@pytest.mark.parametrize("classes", [1, 2, 7])
@pytest.mark.parametrize("balanced", [False, True])
@pytest.mark.parametrize("algorithm", ["incremental", "bitset"])
def test_residual_coverage_matches_direct(classes, balanced, backend, algorithm):
    if backend == "cpp" and algorithm == "incremental":
        try:
            comp_library()
        except RuntimeError:
            pytest.skip("Build optional COMP kernels")
    rng = np.random.default_rng(250 + classes)
    predictions = rng.integers(classes, size=(15, 167))
    labels = rng.integers(6 if classes == 7 else classes, size=167)
    predictions[1] = predictions[0]
    for budgets, patience in [((1, 8, 15), None), (None, 3)]:
        expected = select_macro_comp(
            predictions, labels, budgets, balanced=balanced, patience=patience
        )
        candidate = select_macro_comp(
            predictions,
            labels,
            budgets,
            backend=f"{backend}_{algorithm}",
            balanced=balanced,
            patience=patience,
        )
        assert candidate.trace == expected.trace
        assert candidate.subsets.keys() == expected.subsets.keys()
        for k in expected.subsets:
            np.testing.assert_array_equal(candidate.subsets[k], expected.subsets[k])


