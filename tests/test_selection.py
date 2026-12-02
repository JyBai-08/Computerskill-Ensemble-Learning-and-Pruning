import numpy as np
import pytest

from pool_ensemble.data import load_data, split_indices, train_pool, predictions
from pool_ensemble.selection import select, vote


def brute_path(p, y, backward):
    # Independent scalar candidate loop; reconstruct votes from the subset.
    members = list(range(len(p))) if backward else []
    found = {len(members): np.array(members)} if backward else {}
    while len(members) > 1 if backward else len(members) < len(p):
        candidates = members if backward else [j for j in range(len(p)) if j not in members]
        scored = []
        for j in candidates:
            ids = [i for i in members if i != j] if backward else members + [j]
            from collections import Counter
            predicted = [max(Counter(int(p[i, a]) for i in ids).items(), key=lambda item: (item[1], item[0]))[0] for a in range(p.shape[1])]
            error = sum(value != int(label) for value, label in zip(predicted, y))
            scored.append((error, j))
        _, chosen = min(scored)
        members = [j for j in members if j != chosen] if backward else sorted(members + [chosen])
        found[len(members)] = np.array(members)
    return found


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("method", ["forward", "backward"])
def test_greedy_matches_independent_reference(seed, method):
    rng = np.random.default_rng(seed)
    p = rng.choice([-1, 1], size=(9, 17)).astype(np.int8)
    y = rng.choice([-1, 1], size=17)
    expected = brute_path(p, y, method == "backward")
    result = select(p, y, list(range(1, 10)), method, block=2)
    for k in expected:
        np.testing.assert_array_equal(result.subsets[k], expected[k])


def test_ties_odd_even_and_no_int8_overflow():
    p = np.ones((160, 3), dtype=np.int8)
    p[:80, 0] = -1
    np.testing.assert_array_equal(vote(p), [1, 1, 1])
    p = np.ones((5, 3), dtype=np.int8)
    y = np.ones(3, dtype=np.int8)
    assert select(p, y, [1, 3], "forward").subsets[3].tolist() == [0, 1, 2]
    assert select(p, y, [1, 3], "backward").subsets[1].tolist() == [4]


def test_baselines_and_random_reproducibility():
    p = np.array([[1, -1, 1], [-1, -1, 1], [1, 1, -1]])
    y = np.array([1, -1, 1])
    assert select(p, y, [1, 2], "best_single").subsets[1].tolist() == [0]
    assert select(p, y, [1, 2], "top_k").subsets[2].tolist() == [0, 1]
    assert select(p, y, [1], "full").subsets[3].tolist() == [0, 1, 2]
    a = select(p, y, [1, 2], "random", random_seed=8)
    b = select(p, y, [1, 2], "random", random_seed=8)
    np.testing.assert_array_equal(a.subsets[2], b.subsets[2])
    assert len(set(a.subsets[2])) == 2


@pytest.mark.parametrize("budgets", [[0], [4], [], [1.5]])
def test_invalid_budget(budgets):
    with pytest.raises(ValueError):
        select(np.ones((3, 4), dtype=int), np.ones(4, dtype=int), budgets, "forward")


def test_reject_noninteger_and_invalid_shape():
    with pytest.raises(ValueError):
        select(np.zeros((3, 4)), np.ones(4), [1], "forward")
    with pytest.raises(ValueError):
        select(np.ones((3, 4)), np.ones(3), [1], "forward")


def test_disjoint_splits_and_pool_reproducibility():
    x, y = load_data("breast_cancer")
    tr, va, te = split_indices(y, 2026)
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
    assert set(np.concatenate([tr, va, te])) == set(range(len(y)))
    models, metadata = train_pool(x, y, tr, "heterogeneous", 4, 2026)
    models2, metadata2 = train_pool(x, y, tr, "heterogeneous", 4, 2026)
    assert metadata == metadata2
    for item in metadata:
        assert set(item["bootstrap_indices"]) <= set(tr)
    scaler = models[2].named_steps["standardscaler"]
    np.testing.assert_allclose(scaler.mean_, x[metadata[2]["bootstrap_indices"]].mean(axis=0))
    np.testing.assert_array_equal(predictions(models, x[va]), predictions(models2, x[va]))


def test_digits_is_parity_task():
    x, y = load_data("digits_parity")
    from sklearn.datasets import load_digits
    np.testing.assert_array_equal(y, np.where(load_digits().target % 2 == 1, 1, -1))
    assert x.shape == (1797, 64)
