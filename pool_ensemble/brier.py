"""Greedy selection by the multiclass Brier loss of hard-vote shares."""

import numpy as np


def greedy_brier(predictions, labels, size):
    """Return the ordered subset, choosing the lowest model index on a tie."""
    return np.fromiter(brier_steps(predictions, labels, size), dtype=np.intp, count=size)


def brier_steps(predictions, labels, size):
    """Yield each addition using integer differences in Brier loss."""
    n_models, n_samples = predictions.shape
    classes = np.union1d(predictions, labels)
    codes = np.searchsorted(classes, predictions)
    rows = np.arange(n_samples)
    correct_counts = (predictions == labels).sum(axis=1)
    vote_counts = np.zeros((n_samples, len(classes)), dtype=np.int64)
    remaining = np.arange(n_models)

    for step in range(1, size + 1):
        # Terms independent of the new member cancel. The remaining integer
        # score is its overlap with the selected votes minus step * correct count.
        vote_overlap = vote_counts[rows, codes[remaining]].sum(axis=1)
        position = np.argmin(vote_overlap - step * correct_counts[remaining])
        member = remaining[position]
        vote_counts[rows, codes[member]] += 1
        remaining = np.delete(remaining, position)
        yield member


def brier_loss(predictions, labels):
    classes = np.union1d(predictions, labels)
    shares = np.stack([(predictions == label).mean(axis=0) for label in classes])
    return float(np.square(shares - (classes[:, None] == labels)).sum(axis=0).mean())
