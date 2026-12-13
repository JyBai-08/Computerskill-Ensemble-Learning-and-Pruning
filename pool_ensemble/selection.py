"""Hard-vote selection, arbitrary integer labels; ties choose largest label.

DREP ranks by mean pairwise agreement, equivalent to Eq.(9) in the binary
case. The categorical extension never multiplies numeric class IDs.
"""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from .information import METHODS as INFORMATION_METHODS, select_information


@dataclass
class Selection:
    subsets: dict[int, np.ndarray]
    trace: list[dict]
    reached_seconds: dict[int, float]
    metadata: dict = field(default_factory=dict)


def validate_votes(predictions, labels):
    p, y = np.asarray(predictions), np.asarray(labels)
    if p.ndim != 2 or y.ndim != 1 or p.shape[1] != len(y) or min(p.shape) < 1:
        raise ValueError("Expected nonempty predictions (models, samples) and labels (samples,)")
    if p.dtype.kind not in "iu" or y.dtype.kind not in "iu":
        raise ValueError("Class labels must be integers")
    return p, y


def validate_budgets(budgets, pool_size):
    values = tuple(budgets)
    if not values or any(
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, (int, np.integer))
        or not 1 <= k <= pool_size
        for k in values
    ):
        raise ValueError('Budgets must be integers between 1 and pool size')
    return sorted(set(values))


def vote(predictions):
    p = np.asarray(predictions)
    if p.ndim != 2 or min(p.shape) < 1 or p.dtype.kind not in "iu":
        raise ValueError("An ensemble needs a nonempty integer prediction matrix")
    classes = np.unique(p)[::-1]
    counts = np.stack([np.count_nonzero(p == c, axis=0) for c in classes])
    return classes[counts.argmax(axis=0)]


def candidate_errors(counts, encoded, ids, direction, y_encoded, block):
    """Avoid allocating (candidates, samples, classes)."""
    n = encoded.shape[1]
    errors = np.empty(len(ids), dtype=np.int64)
    for a in range(0, len(ids), block):
        candidate = encoded[ids[a : a + block]]
        best_count = counts[0][None, :] + direction * (candidate == 0)
        winners = np.zeros((len(candidate), n), dtype=np.int32)
        for c in range(1, len(counts)):
            score = counts[c][None, :] + direction * (candidate == c)
            update = score > best_count
            winners[update] = c
            np.maximum(best_count, score, out=best_count)
        errors[a : a + len(candidate)] = np.count_nonzero(winners != y_encoded, axis=1)
    return errors


def candidate_errors_exact(counts, encoded, ids, y_encoded, block, *, screen=True):
    """Exact addition scores from the old winner and the candidate class only.

    Class indices are in descending-label priority. Only a candidate's own
    class gains a vote. A winner with a gap >1 cannot be displaced. The sparse
    path excludes only such stable samples and keeps their common error count.
    """
    n = encoded.shape[1]
    samples = np.arange(n)
    winner = counts.argmax(axis=0)
    maximum = counts[winner, samples]
    base_wrong = winner != y_encoded
    if screen and len(counts) > 1:
        runner_up = np.partition(counts, -2, axis=0)[-2]
        boundary = np.flatnonzero(maximum - runner_up <= 1)
    else:
        boundary = samples
    boundary_fraction = len(boundary) / n
    # A fixed traversal threshold avoids paying for sparse gathering when its
    # benefit is negligible; it never changes any candidate's score.
    if len(boundary) >= 0.8 * n:
        boundary = samples
    information = {"boundary_fraction": boundary_fraction, "samples_scored": len(boundary)}
    if not len(boundary):
        return np.full(len(ids), np.count_nonzero(base_wrong), dtype=np.int64), information
    outside_error = int(np.count_nonzero(base_wrong) - np.count_nonzero(base_wrong[boundary]))
    current = winner[boundary]
    maximum = maximum[boundary]
    target = y_encoded[boundary]
    errors = np.empty(len(ids), dtype=np.int64)
    for a in range(0, len(ids), block):
        candidate = encoded[np.ix_(ids[a : a + block], boundary)]
        after = counts[candidate, boundary] + 1
        wins = (after > maximum) | ((after == maximum) & (candidate < current))
        wrong = np.where(wins, candidate != target, current != target)
        errors[a : a + len(candidate)] = outside_error + np.count_nonzero(wrong, axis=1)
    return errors, information


def candidate_errors_lookup(counts, encoded, ids, target, block):
    """Precompute each possible vote's loss once, then sum the selected entries."""
    samples = np.arange(encoded.shape[1])
    winner = counts.argmax(axis=0)
    if len(counts) == 1:
        return np.full(len(ids), np.count_nonzero(winner != target), dtype=np.int64)
    best = counts[winner, samples]
    second = np.partition(counts, -2, axis=0)[-2]
    boundary = np.flatnonzero(best - second <= 1)
    before = winner != target
    fixed_errors = np.count_nonzero(before) - np.count_nonzero(before[boundary])

    classes = np.arange(len(counts))[:, None]
    after = counts[:, boundary] + 1
    current = winner[boundary]
    maximum = best[boundary]
    wins = (after > maximum) | ((after == maximum) & (classes < current))
    loss = np.where(wins, classes, current) != target[boundary]
    errors = np.empty(len(ids), dtype=np.int64)
    columns = np.arange(len(boundary))
    for offset in range(0, len(ids), block):
        candidates = encoded[np.ix_(ids[offset : offset + block], boundary)]
        errors[offset : offset + len(candidates)] = fixed_errors + np.count_nonzero(
            loss[candidates, columns], axis=1
        )
    return errors


def _select_drep_cpp(encoded, y_encoded, n_classes, ks, rho, natural_stop, drep_threads, start):
    from .native_selectors import drep_path

    m = len(encoded)
    limit = m if natural_stop else max(ks)
    shortlist_sizes = np.empty(limit, dtype=np.int32)
    shortlist_sizes[0] = m
    for step in range(1, limit):
        shortlist_sizes[step] = max(1, int(np.ceil(rho * (m - step))))
    native_start = perf_counter() - start
    path, seconds, threads = drep_path(
        np.ascontiguousarray(encoded),
        y_encoded,
        n_classes,
        shortlist_sizes,
        bool(natural_stop),
        drep_threads,
    )
    fields = ('model_id', 'validation_errors', 'candidates_scored', 'candidates_available')
    trace = [{'size': size, **dict(zip(fields, row))} for size, row in enumerate(path.tolist(), 1)]
    order = path[:, 0].astype(np.intp, copy=False)
    if natural_stop:
        ks = [len(path)]
        stop_reason = 'pool_exhausted' if len(path) == m else 'no_strict_validation_improvement'
        reached = {len(path): perf_counter() - start}
    else:
        stop_reason = 'budget_reached'
        reached = {k: native_start + float(seconds[k - 1]) for k in ks}
    subsets = {k: np.sort(order[:k]) for k in ks}
    return Selection(
        subsets,
        trace,
        reached,
        {
            'rho': float(rho),
            'natural_stop': natural_stop,
            'stop_reason': stop_reason,
            'n_classes': n_classes,
            'threads': threads,
        },
    )


def select(
    predictions,
    labels,
    budgets,
    method,
    *,
    random_seed=0,
    block=64,
    rho=0.25,
    natural_stop=False,
    drep_backend='numpy',
    drep_threads=1,
):
    p, y = validate_votes(predictions, labels)
    m, n = p.shape
    ks = validate_budgets(budgets, m)
    if type(block) is not int or block < 1:
        raise ValueError("block must be a positive integer")
    voting_methods = {
        "best_single",
        "full",
        "random",
        "top_k",
        "forward",
        "forward_exact",
        "forward_lookup",
        "forward_cpp",
        "backward",
        "drep",
        "brier",
    }
    if method not in voting_methods | INFORMATION_METHODS:
        raise ValueError(f"Unknown selection method: {method}")
    if method == "drep" and (not np.isfinite(rho) or not 0 < rho <= 1):
        raise ValueError("DREP rho must be in (0, 1]")
    if natural_stop and method != "drep":
        raise ValueError("natural_stop is only defined for DREP")
    if drep_backend not in {
        'numpy',
        'numpy_exact',
        'numpy_incremental',
        'cpp',
        'cpp_incremental',
        'cpp_path',
    } or (drep_backend != 'numpy' and method != 'drep'):
        raise ValueError('Alternative DREP backends are only available for DREP')
    if (
        type(drep_threads) is not int
        or drep_threads < 1
        or (drep_threads != 1 and drep_backend != 'cpp_path')
    ):
        raise ValueError(
            'DREP thread count must be positive and requires cpp_path for more than one thread'
        )
    if drep_backend == 'cpp':
        from .native_comp import addition_errors_cpp, agreement_cpp
    incremental_drep = drep_backend in {'numpy_incremental', 'cpp_incremental'}
    compiled_vote = drep_backend == 'cpp_incremental' or method == 'forward_cpp'
    lookup_vote = drep_backend == 'numpy_incremental' or method == 'forward_lookup'
    if compiled_vote:
        from .native_selectors import addition_errors, update_agreement
    if incremental_drep:
        agreement_totals = np.zeros(m, dtype=np.int64)
    if method in INFORMATION_METHODS:
        return select_information(p, y, ks, method)
    start = perf_counter()
    subsets, reached, trace = {}, {}, []
    if method == "brier":
        from .brier import brier_steps

        members = []
        for k, member in enumerate(brier_steps(p, y, max(ks)), 1):
            members.append(member)
            trace.append({'k': k, 'model_id': int(member)})
            if k in ks:
                subsets[k] = np.asarray(members, dtype=np.intp)
                reached[k] = perf_counter() - start
        return Selection(subsets, trace, reached)
    if method == "full":
        subsets[m] = np.arange(m)
        reached[m] = perf_counter() - start
        return Selection(subsets, trace, reached)
    if method in {"top_k", "best_single", "random"}:
        if method == "random":
            order = np.random.default_rng(random_seed).permutation(m)
        else:
            order = np.argsort(np.count_nonzero(p != y, axis=1), kind="stable")
        for k in [1] if method == "best_single" else ks:
            subsets[k] = order[:k].copy()
            reached[k] = perf_counter() - start
        return Selection(subsets, trace, reached)

    classes = np.unique(np.concatenate([p.ravel(), y]))
    # Smaller encoded indices have priority when vote counts tie.
    encoded = (len(classes) - 1 - np.searchsorted(classes, p)).astype(np.int32)
    y_encoded = (len(classes) - 1 - np.searchsorted(classes, y)).astype(np.int32)
    if drep_backend == 'cpp_path':
        return _select_drep_cpp(
            encoded, y_encoded, len(classes), ks, rho, natural_stop, drep_threads, start
        )
    samples = np.arange(n)
    active = np.full(m, method == "backward", dtype=bool)
    if method == "backward":
        counts = np.stack(
            [np.count_nonzero(encoded == c, axis=0) for c in range(len(classes))]
        ).astype(np.int32)
        size, stop, direction = m, min(ks), -1
    else:
        counts = np.zeros((len(classes), n), dtype=np.int32)
        size, stop, direction = 0, m if natural_stop else max(ks), 1
    current_error = n + 1
    chosen = None
    stop_reason = "pool_exhausted" if natural_stop else "budget_reached"
    if size in ks and not natural_stop:
        subsets[size] = np.flatnonzero(active)
        reached[size] = perf_counter() - start
    while size != stop:
        candidates = np.flatnonzero(active if method == "backward" else ~active)
        considered = candidates
        if method == "drep" and chosen is not None:
            # Binary diff = 2*mean_pairwise_agreement - 1; rank using exact
            # integer counts, equivalent to a regular-simplex embedding.
            if incremental_drep:
                # Each remaining score gains only the agreement with the previous selection.
                if compiled_vote:
                    update_agreement(encoded, candidates, chosen, agreement_totals)
                else:
                    previous = encoded[chosen]
                    for offset in range(0, len(candidates), block):
                        ids = candidates[offset : offset + block]
                        agreement_totals[ids] += np.count_nonzero(encoded[ids] == previous, axis=1)
                agreement = agreement_totals[candidates]
            elif drep_backend == 'cpp':
                agreement = agreement_cpp(counts, encoded, candidates)
            else:
                agreement = np.empty(len(candidates), dtype=np.int64)
                for a in range(0, len(candidates), block):
                    ids = candidates[a : a + block]
                    agreement[a : a + len(ids)] = counts[encoded[ids], samples].sum(
                        axis=1, dtype=np.int64
                    )
            order = np.lexsort((candidates, agreement))
            shortlist = max(1, int(np.ceil(rho * len(candidates))))
            considered = np.sort(candidates[order[:shortlist]])
        score_information = {}
        if compiled_vote:
            scores = addition_errors(counts, encoded, y_encoded, considered)
        elif lookup_vote:
            scores = candidate_errors_lookup(counts, encoded, considered, y_encoded, block)
        elif method == "forward_exact":
            scores, score_information = candidate_errors_exact(
                counts, encoded, considered, y_encoded, block
            )
        elif drep_backend == 'numpy_exact':
            scores, _ = candidate_errors_exact(counts, encoded, considered, y_encoded, block)
        elif drep_backend == 'cpp':
            scores = addition_errors_cpp(counts, encoded, y_encoded, considered)
        else:
            scores = candidate_errors(counts, encoded, considered, direction, y_encoded, block)
        index = int(np.argmin(scores))
        chosen, error = int(considered[index]), int(scores[index])
        if natural_stop and size and error >= current_error:
            stop_reason = "no_strict_validation_improvement"
            break
        active[chosen] = method != "backward"
        counts[encoded[chosen], samples] += direction
        size += direction
        current_error = error
        trace.append(
            {
                "size": size,
                "model_id": chosen,
                "validation_errors": error,
                "candidates_scored": len(considered),
                "candidates_available": len(candidates),
                **score_information,
            }
        )
        if size in ks and not natural_stop:
            subsets[size] = np.flatnonzero(active)
            reached[size] = perf_counter() - start
    if natural_stop:
        subsets[size] = np.flatnonzero(active)
        reached[size] = perf_counter() - start
    metadata = {
        "rho": float(rho) if method == "drep" else None,
        "natural_stop": natural_stop,
        "stop_reason": stop_reason,
        "n_classes": len(classes),
    }
    return Selection(subsets, trace, reached, metadata)
