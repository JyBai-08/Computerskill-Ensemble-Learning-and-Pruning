"""Class-balanced variation of COMP for fixed-pool hard voting."""

from time import perf_counter

import numpy as np

from .selection import Selection, validate_budgets, validate_votes


BYTE_POPCOUNTS = np.array([value.bit_count() for value in range(256)], dtype=np.uint8)


def residual_counts(correct, truth, candidates, residual, classes):
    result = np.empty((len(candidates), classes), dtype=np.int32)
    residual_truth = truth[residual]
    for label in range(classes):
        columns = residual[residual_truth == label]
        result[:, label] = np.count_nonzero(correct[np.ix_(candidates, columns)], axis=1)
    return result


def residual_totals(correct, candidates, residual):
    return np.count_nonzero(correct[np.ix_(candidates, residual)], axis=1)


def update_coverage_numpy(correct, truth, candidates, changed, delta, coverage):
    changed_labels = truth[changed]
    for label in np.unique(changed_labels):
        in_class = changed_labels == label
        adjustments = correct[np.ix_(candidates, changed[in_class])] * delta[in_class]
        coverage[candidates, label] += adjustments.sum(axis=1, dtype=np.int32)


def class_mask_layout(truth, totals):
    # Give every class its own whole words so intersections can be counted separately.
    blocks = (totals + 63) // 64
    offsets = np.r_[0, np.cumsum(blocks)].astype(np.int32)
    order = np.argsort(truth, kind='stable')
    unused = blocks * 64 - totals
    padding = unused.cumsum() - unused
    slots = np.arange(len(truth)) + np.repeat(padding, totals)
    layout = np.full(offsets[-1] * 64, len(truth), dtype=np.intp)
    layout[slots] = order
    return layout, offsets


def residual_bit_counts(masks, residual, candidates, offsets):
    result = np.zeros((len(candidates), len(offsets) - 1), dtype=np.int32)
    intersection_words = masks[candidates] & residual
    if hasattr(np, 'bitwise_count'):
        intersections = np.bitwise_count(intersection_words)
    else:
        # NumPy 1.26 supports the same packed masks but has no bitwise_count ufunc.
        bytes_in_words = intersection_words.view(np.uint8).reshape(*intersection_words.shape, 8)
        intersections = BYTE_POPCOUNTS[bytes_in_words].sum(axis=2, dtype=np.uint8)
    for label, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        result[:, label] = intersections[:, start:end].sum(axis=1, dtype=np.int32)
    return result


def select_macro_comp(
    predictions, labels, budgets=None, *, backend='numpy', balanced=True, patience=None
):
    """Select fixed prefixes or return the best validation-BA prefix when budgets is None."""
    p, y = validate_votes(predictions, labels)
    adaptive = budgets is None
    ks = () if adaptive else validate_budgets(budgets, len(p))
    if patience is not None and (not adaptive or type(patience) is not int or patience < 1):
        raise ValueError('Patience must be a positive integer and requires adaptive budgets')
    incremental = backend in {'numpy_incremental', 'cpp_incremental'}
    bitset = backend in {'numpy_bitset', 'cpp_bitset'}
    if backend == 'cpp_bitset':
        from .native_selectors import count_bitset_coverage as bit_count
    elif backend == 'numpy_bitset':
        bit_count = residual_bit_counts
    elif backend in {'numpy', 'numpy_incremental'}:
        count = residual_counts
        total = residual_totals
        if incremental:
            update = update_coverage_numpy
    elif backend in {'cpp', 'cpp_incremental'}:
        from .native_comp import residual_counts_cpp as count
        from .native_comp import residual_totals_cpp as total

        if incremental:
            from .native_selectors import update_coverage as update
    else:
        raise ValueError(f'Unknown COMP backend: {backend}')

    start = perf_counter()
    all_labels = np.unique(np.concatenate((p.ravel(), y)))
    truth = (len(all_labels) - 1 - np.searchsorted(all_labels, y)).astype(np.int32)
    counts = np.zeros((len(all_labels), len(y)), dtype=np.int32)
    totals = np.bincount(truth, minlength=len(all_labels))
    weights = np.divide(1.0, totals, out=np.zeros(len(totals)), where=totals > 0)
    if bitset:
        # Coverage uses only equality. Encode class IDs when a member is actually selected.
        correct = p.astype(all_labels.dtype, copy=False) == y.astype(all_labels.dtype, copy=False)
    else:
        encoded = (len(all_labels) - 1 - np.searchsorted(all_labels, p)).astype(np.int32)
        correct = np.ascontiguousarray(encoded == truth)
    samples = np.arange(len(y))
    remaining = np.arange(len(p), dtype=np.int32)
    wrong = np.ones(len(y) + int(bitset), dtype=bool)
    if bitset:
        layout, offsets = class_mask_layout(truth, totals)
        padded_correct = np.pad(correct, ((0, 0), (0, 1)))
        ordered_correct = np.take(padded_correct, layout, axis=1)
        masks = np.packbits(ordered_correct, axis=1).view(np.uint64)
        wrong[-1] = False
    order, subsets, reached, trace = [], {}, {}, []
    if adaptive:
        validation_mass = weights[truth] / np.count_nonzero(totals)
        best_balanced_accuracy, best_k = -1.0, 0
    limit = len(p) if adaptive else ks[-1]
    if incremental:
        residual = np.arange(len(y), dtype=np.int32)
        coverage = count(correct, truth, remaining, residual, len(totals))
    for size in range(1, limit + 1):
        if bitset:
            residual = np.packbits(wrong[layout]).view(np.uint64)
            candidate_coverage = bit_count(masks, residual, remaining, offsets)
            wrong_before = int(np.count_nonzero(wrong))
        elif incremental:
            candidate_coverage = coverage[remaining]
            wrong_before = len(residual)
        else:
            residual = np.flatnonzero(wrong).astype(np.int32)
            wrong_before = len(residual)
            if balanced:
                candidate_coverage = count(correct, truth, remaining, residual, len(totals))
        if balanced:
            scores = (candidate_coverage * weights).sum(axis=1)
        elif incremental or bitset:
            scores = candidate_coverage.sum(axis=1)
        else:
            scores = total(correct, remaining, residual)
        index = int(np.flatnonzero(scores >= scores.max() - 1e-12)[0])
        member = int(remaining[index])
        order.append(member)
        remaining = np.delete(remaining, index)
        covered = (
            candidate_coverage[index]
            if balanced or incremental or bitset
            else np.bincount(truth[residual[correct[member, residual]]], minlength=len(totals))
        )
        trace.append(
            {'member': member, 'wrong_before': wrong_before, 'covered_by_class': covered.tolist()}
        )
        if bitset:
            votes = len(all_labels) - 1 - np.searchsorted(all_labels, p[member])
        else:
            votes = encoded[member]
        counts[votes, samples] += 1
        if bitset:
            wrong[:-1] = counts.argmax(axis=0) != truth
        else:
            if incremental:
                previous_wrong = wrong
            wrong = counts.argmax(axis=0) != truth
        if adaptive:
            accuracy = 1.0 - float(validation_mass[wrong[: len(y)]].sum())
            trace[-1]['validation_balanced_accuracy'] = accuracy
            if accuracy > best_balanced_accuracy + 1e-12:
                best_balanced_accuracy, best_k = accuracy, size
                best_elapsed = perf_counter() - start
            if patience is not None and size - best_k >= patience:
                break
        if size in ks:
            subsets[size] = np.array(order, dtype=np.int32)
            reached[size] = perf_counter() - start
        if incremental and size < limit:
            # Only changes to the error mask can affect a candidate's cached coverage.
            changed = np.flatnonzero(wrong != previous_wrong).astype(np.int32)
            if len(changed):
                residual = np.flatnonzero(wrong).astype(np.int32)
                if len(changed) >= len(residual):
                    coverage[remaining] = count(correct, truth, remaining, residual, len(totals))
                else:
                    delta = np.where(wrong[changed], 1, -1).astype(np.int8)
                    update(correct, truth, remaining, changed, delta, coverage)
    metadata = {'backend': backend, 'balanced': balanced}
    if adaptive:
        subsets[best_k] = np.asarray(order[:best_k], dtype=np.int32)
        reached[best_k] = best_elapsed
        metadata.update(evaluated_prefixes=len(order), patience=patience)
    return Selection(subsets, trace, reached, metadata)
