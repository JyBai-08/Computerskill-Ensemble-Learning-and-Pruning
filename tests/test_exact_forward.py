from itertools import product
import numpy as np
import pytest

from pool_ensemble.selection import candidate_errors_exact, select
from test_selection import brute_path


@pytest.mark.parametrize("classes", [2, 3, 4])
def test_all_small_vote_states_against_full_argmax(classes):
    # Independent oracle adds a vote to a complete class-count vector. It tests
    # tied winners, a tied challenger, large margins and all-zero initial votes.
    encoded = np.arange(classes, dtype=np.int32)[:, None]
    for state in product(range(3), repeat=classes):
        counts = np.array(state, dtype=np.int32)[:, None]
        for label in range(classes):
            expected = []
            for candidate in range(classes):
                after = counts.copy()
                after[candidate, 0] += 1
                expected.append(int(after[:, 0].argmax() != label))
            for screen in [True, False]:
                scores, _ = candidate_errors_exact(counts, encoded, np.arange(classes), np.array([label]), 2, screen=screen)
                np.testing.assert_array_equal(scores, expected)


@pytest.mark.parametrize("classes", [2, 3, 5, 10])
@pytest.mark.parametrize("seed", [2028, 2029])
def test_exact_paths_match_independent_reference(classes, seed):
    rng = np.random.default_rng(seed)
    p = rng.integers(classes, size=(11, 31), dtype=np.int32)
    y = rng.integers(classes, size=31, dtype=np.int32)
    expected = brute_path(p, y, False)
    for block in [1, 4, 16]:
        result = select(p, y, list(range(1, 12)), "forward_exact", block=block)
        for k, ids in expected.items():
            np.testing.assert_array_equal(result.subsets[k], ids)


def test_stable_samples_contribute_fixed_errors_and_empty_boundary():
    counts = np.array([[6, 0, 0], [0, 6, 0], [0, 0, 6]], dtype=np.int32)
    p = np.array([[0, 0, 0], [1, 2, 1]])
    scores, info = candidate_errors_exact(counts, p, np.arange(2), np.array([1, 1, 2]), 2)
    np.testing.assert_array_equal(scores, [1, 1])
    assert info["samples_scored"] == 0


def test_degenerate_one_class_and_binary_priority():
    p = np.ones((5, 7), dtype=int)
    a = select(p, np.ones(7, dtype=int), [1, 3, 5], "forward_exact")
    assert a.subsets[3].tolist() == [0, 1, 2]
    p = np.array([[-1, 1], [1, -1], [1, 1]])
    y = np.array([1, 1])
    for k, ids in select(p, y, [1, 2, 3], "forward").subsets.items():
        np.testing.assert_array_equal(ids, select(p, y, [1, 2, 3], "forward_exact").subsets[k])
