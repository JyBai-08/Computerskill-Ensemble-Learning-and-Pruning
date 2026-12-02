from collections import Counter
import numpy as np
import pytest

from pool_ensemble.selection import select, vote
from pool_ensemble.data import load_data, split_indices, train_pool, predictions
from test_selection import brute_path


@pytest.mark.parametrize("classes", [3, 5, 10])
@pytest.mark.parametrize("method", ["forward", "backward"])
def test_multiclass_greedy(classes, method):
    rng = np.random.default_rng(classes)
    p, y = rng.integers(classes, size=(7, 19)), rng.integers(classes, size=19)
    expected = brute_path(p, y, method == "backward")
    result = select(p, y, list(range(1, 8)), method, block=2)
    for k, ids in expected.items():
        np.testing.assert_array_equal(result.subsets[k], ids)


def brute_drep(p, y, rho, natural=False):
    members, path = [], {}
    current = len(y) + 1
    while len(members) < len(p):
        candidates = [j for j in range(len(p)) if j not in members]
        if members:
            def agreement(j):
                return sum(int(p[j, i] == p[l, i]) for l in members for i in range(len(y)))
            candidates = sorted(candidates, key=lambda j: (agreement(j), j))[:max(1, int(np.ceil(rho*len(candidates))))]
        scored = []
        for j in candidates:
            ids = members + [j]
            predicted = [max(Counter(int(p[l, i]) for l in ids).items(), key=lambda a: (a[1], a[0]))[0] for i in range(len(y))]
            scored.append((sum(a != b for a, b in zip(predicted, y)), j))
        error, j = min(scored)
        if natural and members and error >= current:
            break
        members.append(j)
        current = error
        path[len(members)] = np.sort(members)
    return path


@pytest.mark.parametrize("classes", [2, 3, 10])
@pytest.mark.parametrize("rho", [.1, .25, .5, 1.0])
def test_drep_reference_and_natural_stop(classes, rho):
    rng = np.random.default_rng(classes + 100)
    p, y = rng.integers(classes, size=(9, 21)), rng.integers(classes, size=21)
    result = select(p, y, list(range(1, 10)), "drep", rho=rho, block=3)
    for k, ids in brute_drep(p, y, rho).items():
        np.testing.assert_array_equal(result.subsets[k], ids)
    natural = select(p, y, [1, 3, 5], "drep", rho=rho, natural_stop=True)
    path = brute_drep(p, y, rho, natural=True)
    assert list(natural.subsets) == [max(path)]
    np.testing.assert_array_equal(natural.subsets[max(path)], path[max(path)])


def test_binary_agreement_matches_paper_signed_correlation():
    rng = np.random.default_rng(4)
    p = rng.choice([-1, 1], size=(10, 31))
    ids = [1, 4, 7]
    signed = (p * p[ids].mean(axis=0)).mean(axis=1)
    agreement = np.array([(p[j] == p[ids]).mean() for j in range(len(p))])
    np.testing.assert_allclose(signed, 2*agreement-1, atol=1e-15)


def test_rho_one_matches_forward_and_categorical_relabelling():
    rng = np.random.default_rng(11)
    p, y = rng.integers(4, size=(12, 29)), rng.integers(4, size=29)
    for k, ids in select(p, y, [1, 3, 7, 11], "forward").subsets.items():
        np.testing.assert_array_equal(ids, select(p, y, [1, 3, 7, 11], "drep", rho=1).subsets[k])
    # Order-preserving relabelling preserves even tie behaviour; labels need not
    # be contiguous and their numeric distances have no meaning.
    mapping = np.array([-9, 3, 20, 100])
    a = select(p, y, [1, 3, 7], "drep")
    b = select(mapping[p], mapping[y], [1, 3, 7], "drep")
    for k in a.subsets:
        np.testing.assert_array_equal(a.subsets[k], b.subsets[k])
    np.testing.assert_array_equal(vote(np.array([[0, 2], [2, 1]])), [2, 2])


def test_multiclass_pool_retains_training_classes():
    x, y = load_data("wine")
    train, val, _ = split_indices(y, 2026)
    models, metadata = train_pool(x, y, train, "heterogeneous", 4, 2026)
    for item in metadata:
        assert set(y[item["bootstrap_indices"]]) == set(np.unique(y))
    assert predictions(models, x[val]).shape == (4, len(val))


@pytest.mark.parametrize("rho", [0, -1, 1.1, float("nan")])
def test_invalid_rho(rho):
    with pytest.raises(ValueError):
        select(np.ones((3, 5), dtype=int), np.ones(5, dtype=int), [1], "drep", rho=rho)
