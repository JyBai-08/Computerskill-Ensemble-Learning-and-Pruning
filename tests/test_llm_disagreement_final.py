import numpy as np

from experiments.run_disagreement_final import answer_features, choose, question_folds
from experiments.run_disagreement_selection import choice_answer


class NoCandidates:
    def decision_function(self, _):
        raise AssertionError('A ranker should only run on competing candidate answers')


def test_duplicate_question_text_stays_in_one_fold():
    rows = {str(i): {'dataset': 'gpqa', 'prompt': f'Problem {i}'} for i in range(10)}
    rows['same'] = {'dataset': 'gpqa', 'prompt': ' PROBLEM   1 '}
    folds = question_folds(rows, 'gpqa')
    assert sorted(uid for fold in folds for uid in fold) == sorted(rows)
    assert any('1' in fold and 'same' in fold for fold in folds)


def test_ranker_keeps_single_valid_candidate_and_accepts_empty_case():
    weights = {'top': .9, 'backup': .7}
    row = {'answers': {'top': None, 'backup': 'J'}, 'tokens': {'top': 20, 'backup': 5}}
    fits = [((0,), NoCandidates())]
    outputs, available = choose(row, tuple(weights), weights, fits)
    assert available == ['J'] and outputs['full_ranker'] == 'J' and outputs['anchor_only'] is None
    row['answers']['backup'] = None
    outputs, available = choose(row, tuple(weights), weights, fits)
    assert not available and all(prediction is None for prediction in outputs.values())


def test_features_agree_on_answer_groups_without_a_gold_label():
    weights = {'a': .8, 'b': .6, 'c': .4}
    row = {'answers': {'a': 'A', 'b': 'J', 'c': 'J'}, 'tokens': {'a': 10, 'b': 20, 'c': 30}}
    labels, matrix = answer_features(row, tuple(weights), weights)
    assert labels == ['A', 'J']
    np.testing.assert_allclose(matrix[:, :2], [[1 / 3, -1 / 3], [2 / 3, 1 / 3]])
    assert choice_answer(r'\boxed{\text{J}}', 'ABCDEFGHIJ') == 'J'
