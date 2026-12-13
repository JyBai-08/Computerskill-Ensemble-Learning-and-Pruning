import numpy as np

from experiments.dialogue_fusion import exact_cover, fusion_problem, greedy_cover, render, words
from experiments.run_brier import direct_selection
from pool_ensemble.selection import select


def test_brier_uses_the_public_budget_path_and_stable_ties():
    predictions = np.array([[-6, 7, 4], [-6, 7, 4], [4, 4, 7], [-6, 4, 7]])
    labels = np.array([-6, 7, 7])
    reference = direct_selection(predictions, labels, 4)
    result = select(predictions, labels, (4, 1, 2), 'brier')
    assert reference[0] == 0
    for k in (1, 2, 4):
        np.testing.assert_array_equal(result.subsets[k], reference[:k])


def test_exact_cover_can_beat_greedy_at_the_same_budget():
    candidates = [(0, 3, set('ab')), (1, 4, set('ac')), (2, 4, set('bd'))]
    weights = {'a': 3, 'b': 3, 'c': 4, 'd': 4}
    assert exact_cover(candidates, weights, 8) == ((1, 2), 14)
    assert greedy_cover(candidates, weights, 8) == ((0, 1), 10)


def test_fusion_only_outputs_source_turns_within_word_budget():
    source = 'Ada: I bought a train ticket.\nBob: Meet me at the station.\nAda: See you at noon.'
    lines, candidates, weights = fusion_problem(source, ['Ada bought a train ticket.'], 7)
    selected, _ = exact_cover(candidates, weights, 7)
    answer = render(lines, selected)
    assert answer == 'Ada: I bought a train ticket.'
    assert len(words(answer)) <= 7
