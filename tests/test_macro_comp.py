from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

from pool_ensemble.macro_comp import residual_counts, select_macro_comp
from pool_ensemble.native_comp import library, residual_counts_cpp
from pool_ensemble.selection import select, vote


@pytest.mark.parametrize('budgets', [(True,), (1, True), (1, 1.0)])
def test_budgets_validate_types_before_removing_duplicates(budgets):
    predictions = np.ones((2, 3), dtype=int)
    labels = predictions[0]
    with pytest.raises(ValueError, match='Budgets'):
        select_macro_comp(predictions, labels, budgets)
    with pytest.raises(ValueError, match='Budgets'):
        select(predictions, labels, budgets, 'forward')


def reference(p, y, size):
    remaining = set(range(len(p)))
    chosen = []
    groups = Counter(y)
    errors = range(len(y))
    for _ in range(size):
        scores = {model: sum(Fraction(1, groups[y[i]]) for i in errors if p[model, i] == y[i])
                  for model in remaining}
        member = min(remaining, key=lambda j: (-scores[j], j))
        chosen.append(member)
        remaining.remove(member)
        votes = [Counter(column) for column in p[chosen].T]
        errors = [i for i, counts in enumerate(votes) if max(counts, key=lambda c:(counts[c],c)) != y[i]]
    return chosen


@pytest.mark.parametrize('classes', [2,3,10])
@pytest.mark.parametrize('seed', [11,71,726])
def test_macro_comp_matches_direct_vote(classes, seed):
    rng = np.random.default_rng(seed)
    labels = np.arange(classes)*3-5
    p = rng.choice(np.append(labels,99), (9,23))
    y = rng.choice(labels, 23)
    assert select_macro_comp(p,y,[8]).subsets[8].tolist() == reference(p,y,8)


def test_small_class_can_change_the_pick():
    y = np.array([0,0,0,0,1])
    p = np.array([[0,0,0,0,0],[0,0,1,1,1]])
    assert select_macro_comp(p,y,[1],balanced=False).subsets[1].tolist() == [0]
    assert select_macro_comp(p,y,[1]).subsets[1].tolist() == [1]


def test_native_trace_equal():
    try:
        library()
    except RuntimeError:
        pytest.skip('Build optional native backend to test it')
    rng = np.random.default_rng(2026)
    p = rng.integers(0,7,(24,163))
    y = rng.integers(0,7,163,dtype=np.int32)
    ids = np.arange(0,24,2,dtype=np.int32)
    errors = np.flatnonzero(p[0] != y).astype(np.int32)
    assert np.array_equal(residual_counts_cpp(p==y,y,ids,errors,7), residual_counts(p==y,y,ids,errors,7))
    actual = select_macro_comp(p,y,[1,7,20],backend='cpp')
    expected = select_macro_comp(p,y,[1,7,20])
    assert actual.trace == expected.trace
    assert all(np.array_equal(actual.subsets[k], expected.subsets[k]) for k in expected.subsets)


@pytest.mark.parametrize('classes', [1, 2, 3, 10])
@pytest.mark.parametrize('natural', [False, True])
def test_drep_native_matches_original(classes, natural):
    try:
        library()
    except RuntimeError:
        pytest.skip('Build native backend to test it')
    rng = np.random.default_rng(100+classes)
    labels = np.arange(classes)*3-5
    p = rng.choice(labels, (14, 63))
    y = rng.choice(labels, 63)
    expected = select(p, y, [1, 5, 12], 'drep', natural_stop=natural)
    actual = select(p, y, [1, 5, 12], 'drep', natural_stop=natural, drep_backend='cpp')
    assert actual.trace == expected.trace
    assert actual.subsets.keys() == expected.subsets.keys()
    assert all(np.array_equal(actual.subsets[k], expected.subsets[k]) for k in expected.subsets)


def test_uniform_class_counts_make_comp_scores_equivalent():
    rng = np.random.default_rng(42)
    y = np.repeat(np.arange(4), 11)
    p = rng.integers(0, 4, (13, len(y)))
    macro = select_macro_comp(p, y, [9])
    comp = select_macro_comp(p, y, [9], balanced=False)
    assert macro.trace == comp.trace


def test_adaptive_patience_returns_the_best_prefix_and_stops_early():
    y = np.array([0,1,1,1])
    p = np.tile(y,(12,1))
    actual = select_macro_comp(p,y,patience=5)
    assert actual.metadata['evaluated_prefixes'] == 6
    assert list(actual.subsets) == [1]
    assert actual.subsets[1].tolist() == [0]


@pytest.mark.parametrize('balanced', [True, False])
def test_adaptive_matches_validation_accuracy_from_independent_votes(balanced):
    rng = np.random.default_rng(1001)
    y = np.repeat([-3,1,7],[5,9,13])
    p = rng.choice(np.unique(y),(13,len(y)))
    fixed = select_macro_comp(p,y,range(1,len(p)+1),balanced=balanced)
    actual = select_macro_comp(p,y,balanced=balanced)
    groups = [y==label for label in np.unique(y)]
    scores = {k: np.mean([(vote(p[ids])[g] == y[g]).mean() for g in groups])
              for k,ids in fixed.subsets.items()}
    expected = min(k for k,score in scores.items() if np.isclose(score,max(scores.values()),rtol=0,atol=1e-12))
    assert list(actual.subsets) == [expected]
    assert np.array_equal(actual.subsets[expected],fixed.subsets[expected])


def test_coverage_upper_bounds_one_addition_gain():
    rng = np.random.default_rng(960)
    p = rng.integers(0, 3, (8, 23))
    y = np.repeat(np.arange(3), [4, 7, 12])
    weight = 1/(3*np.bincount(y)[y])
    for k in range(1, len(p)):
        before = vote(p[:k]) == y
        for j in range(k, len(p)):
            after = vote(p[[*range(k), j]]) == y
            covered = ~before & (p[j] == y)
            assert np.all(covered[~before & after])
            assert (weight[after].sum() - weight[before].sum()) <= weight[covered].sum() + 1e-12
