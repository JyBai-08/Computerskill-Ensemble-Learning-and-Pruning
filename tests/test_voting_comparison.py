from types import SimpleNamespace

import numpy as np

from experiments.run_voting_comparison import aggregate_scores, aligned_probabilities


def test_soft_and_hard_vote_share_members_but_can_choose_different_labels():
    values = np.array([[[.51, .49]], [[.51, .49]], [[.0, 1.]]])
    classes = np.array([2, 1])
    predictions = classes[values.argmax(axis=2)]
    hard = predictions[:, :, None] == classes
    scores = dict(aggregate_scores(hard, values, classes, np.array([1]), np.arange(3)))
    assert scores['hard']['accuracy'] == 0
    assert scores['soft']['accuracy'] == 1


def test_align_probabilities_fills_missing_class_with_zero():
    model = SimpleNamespace(classes_=np.array([1, 3]), predict_proba=lambda x: np.array([[.1, .9]]))
    values = aligned_probabilities([model], [None], np.array([3, 2, 1]))
    np.testing.assert_array_equal(values, [[[.9, .0, .1]]])
