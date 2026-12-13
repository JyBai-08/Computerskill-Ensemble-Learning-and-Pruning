import numpy as np

from experiments.run_disagreement_compute import encode, fit_coerrors, vote_batch, vote_reference


def test_coerrors_use_only_jointly_valid_answers():
    rows = [['A', 'A', None], ['A', 'B', 'A'], ['B', 'B', 'B'], ['A', None, 'A']]
    coerrors = fit_coerrors(rows, ['B', 'B', 'B', 'B'])
    np.testing.assert_allclose(coerrors, [[0, 1 / 4, 2 / 4], [1 / 4, 0, 0], [2 / 4, 0, 0]])


def test_vote_preserves_ties_abstentions_and_can_discount_redundant_votes():
    encoded, _ = encode([['B', 'B', 'A'], ['B', None, 'A'], [None, None, None], [None, 'A', None]])
    reliability = np.array([.6, .6, .9])
    coerrors = np.array([[0, .5, 0], [.5, 0, 0], [0, 0, 0]])
    expected = [[0, 0, -1, 0], [0, 1, -1, 0], [1, 1, -1, 0]]
    np.testing.assert_array_equal(vote_reference(encoded, reliability, coerrors), expected)
    np.testing.assert_array_equal(vote_batch(encoded, reliability, coerrors), expected)
