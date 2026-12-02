"""Discrete MI selection in nats; plugin counts, no continuous estimator.

JMI uses sum_l I((Z_j,Z_l);Y), mRMR uses relevance minus average redundancy.
All ties within 1e-10 nats select the smallest original member ID. Native and
Python implementations share this rule. Complete joint MI uses occupied-state
compression, never a dense C**K tensor; statistical sparsity remains visible.
"""

from functools import partial
from time import perf_counter

import numpy as np


MRMR_METHODS = {'mrmr', 'mrmr_direct', 'mrmr_numpy_lookup', 'mrmr_lookup'}
NATIVE_JMI_THREADS = {'jmi_cpp': 1, 'jmi_omp2': 2, 'jmi_omp4': 4}
METHODS = MRMR_METHODS | {'jmi_naive', 'jmi', 'joint_mi'} | NATIVE_JMI_THREADS.keys()
TIE_TOL = 1e-10


def entropy(x):
    counts = np.unique(x, return_counts=True)[1].astype(float)
    n = counts.sum()
    return float(np.log(n) - np.dot(counts, np.log(counts)) / n)


def mi_codes(x, y, nx=None, ny=None):
    x = np.asarray(x, dtype=np.int64)
    y = np.asarray(y, dtype=np.int64)
    nx = int(x.max()) + 1 if nx is None else nx
    ny = int(y.max()) + 1 if ny is None else ny
    joint = np.bincount(x * ny + y, minlength=nx * ny).reshape(nx, ny)
    rows, columns = joint.sum(axis=1), joint.sum(axis=0)
    a, b = np.nonzero(joint)
    counts = joint[a, b].astype(float)
    return max(
        0.0, float(np.sum(counts * np.log(counts * len(x) / (rows[a] * columns[b]))) / len(x))
    )


def mutual_information(x, y):
    _, x_codes = np.unique(x, return_inverse=True)
    _, y_codes = np.unique(y, return_inverse=True)
    return mi_codes(x_codes, y_codes)


def encode_inputs(p, y):
    _, encoded = np.unique(p, return_inverse=True)
    encoded = np.ascontiguousarray(encoded.reshape(p.shape), dtype=np.int32)
    _, target = np.unique(y, return_inverse=True)
    target = np.ascontiguousarray(target, dtype=np.int32)
    return encoded, target, int(encoded.max()) + 1, int(target.max()) + 1


def python_scores(p, y, ids, selected, metric, c, cy):
    if metric == 'relevance':
        return np.array([mi_codes(p[j], y, c, cy) for j in ids])
    if metric == 'redundancy':
        return np.array([mi_codes(p[j], p[selected], c, c) for j in ids])
    if metric == 'joint_pair':
        return np.array(
            [mi_codes(p[j].astype(np.int64) * c + p[selected], y, c * c, cy) for j in ids]
        )
    raise ValueError(f'Unknown mutual information score: {metric}')


def select_information(p, y, budgets, method):
    from .selection import Selection

    if method not in METHODS:
        raise ValueError(f'Unknown information criterion: {method}')
    start = perf_counter()
    encoded, target, c, cy = encode_inputs(p, y)
    m, n = p.shape
    limit = max(budgets)
    threads = NATIVE_JMI_THREADS.get(method, 1)
    backend = 'numpy'
    if method in {'mrmr_lookup', 'mrmr_numpy_lookup'}:
        # I(X;Y) = log(n) + (sum f(n_xy) - sum f(n_x) - sum f(n_y)) / n,
        # where f(t) = t log(t). Only the joint counts vary between candidate pairs.
        count_log = np.zeros(n + 1)
        positive = np.arange(1, n + 1)
        count_log[1:] = positive * np.log(positive)
        log_n = float(np.log(n))
        marginals = np.array([count_log[np.bincount(row)].sum() for row in encoded])
        target_marginal = count_log[np.bincount(target)].sum()
        if method == 'mrmr_lookup':
            from .native_selectors import lookup_scores

            backend = 'cpp_lookup'
        else:
            scaled = encoded.astype(np.int64) * c
            scaled_for_target = scaled if c == cy else encoded.astype(np.int64) * cy

        def score(ids, selected, metric):
            if metric == 'relevance':
                ref, ref_classes, marginal = target, cy, target_marginal
            else:
                ref, ref_classes, marginal = encoded[selected], c, marginals[selected]
            if method == 'mrmr_lookup':
                return lookup_scores(
                    encoded, ref, ids, marginals, count_log, c, ref_classes, marginal, log_n
                )
            rows = scaled_for_target if metric == 'relevance' else scaled
            joint_sums = np.array(
                [
                    count_log[np.bincount(rows[j] + ref, minlength=c * ref_classes)].sum()
                    for j in ids
                ]
            )
            return np.maximum(0.0, log_n + (joint_sums - marginals[ids] - marginal) / n)
    elif method in NATIVE_JMI_THREADS:
        from .native_mi import native_scores

        backend = 'cpp_openmp'
        score = partial(native_scores, encoded, target, c=c, cy=cy, threads=threads)
    else:
        score = partial(python_scores, encoded, target, c=c, cy=cy)

    ids = np.arange(m, dtype=np.int32)
    relevance = score(ids, 0, 'relevance')
    if method == 'mrmr_direct' and limit > 1:
        redundancy = np.zeros((m, m))
        for j in range(m - 1):
            pair_scores = score(ids[j + 1 :], j, 'redundancy')
            redundancy[j + 1 :, j] = pair_scores
            redundancy[j, j + 1 :] = pair_scores
    incremental = method not in {'joint_mi', 'jmi_naive', 'mrmr_direct'}
    if incremental:
        cumulative = np.zeros(m)
    if method == 'joint_mi':
        state = np.zeros(n, dtype=np.int32)
        label_entropy = entropy(target)

    active = np.zeros(m, dtype=bool)
    order, trace = [], []
    subsets, reached = {}, {}
    for size in range(1, limit + 1):
        ids = np.flatnonzero(~active).astype(np.int32)
        if not order:
            scores = relevance[ids]
        elif method == 'joint_mi':
            scores = []
            for j in ids:
                _, code = np.unique(
                    np.column_stack((state, encoded[j])), axis=0, return_inverse=True
                )
                scores.append(mi_codes(code, target, ny=cy))
            scores = np.asarray(scores)
        elif method == 'jmi_naive':
            scores = np.zeros(len(ids))
            for previous in order:
                scores += score(ids, previous, 'joint_pair')
            scores /= len(order)
        elif method == 'mrmr_direct':
            scores = relevance[ids] - redundancy[np.ix_(ids, order)].mean(axis=1)
        elif method in MRMR_METHODS:
            scores = relevance[ids] - cumulative[ids] / len(order)
        else:
            scores = cumulative[ids] / len(order)

        tied = np.flatnonzero(scores >= float(scores.max()) - TIE_TOL)
        index = int(tied[0])
        chosen = int(ids[index])
        active[chosen] = True
        order.append(chosen)
        row = {
            'size': size,
            'model_id': chosen,
            'information_score_nats': float(scores[index]),
            'candidate_ties': len(tied),
            'candidates_scored': len(ids),
        }
        if method == 'joint_mi':
            _, state, counts = np.unique(
                np.column_stack((state, encoded[chosen])),
                axis=0,
                return_inverse=True,
                return_counts=True,
            )
            state = state.astype(np.int32)
            information = mi_codes(state, target, ny=cy)
            row.update(
                joint_states=len(counts),
                distinct_fraction=len(counts) / n,
                singleton_sample_fraction=float(np.count_nonzero(counts == 1) / n),
                joint_mi_nats=information,
                label_entropy_nats=label_entropy,
                entropy_fraction=information / label_entropy if label_entropy else 0.0,
            )
        trace.append(row)
        if size in budgets:
            subsets[size] = np.flatnonzero(active)
            reached[size] = perf_counter() - start
        if incremental and size < limit:
            remaining = np.flatnonzero(~active).astype(np.int32)
            metric = 'redundancy' if method in MRMR_METHODS else 'joint_pair'
            cumulative[remaining] += score(remaining, chosen, metric)

    return Selection(
        subsets,
        trace,
        reached,
        {
            'criterion': method,
            'units': 'nats',
            'tie_tolerance': TIE_TOL,
            'backend': backend,
            'threads': threads,
            'estimator': 'empirical_frequency',
            'prediction_classes': c,
            'label_classes': cy,
        },
    )
