"""Bindings for the exact C++ selector kernels."""

import ctypes
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np


@lru_cache(maxsize=1)
def library():
    root = Path(__file__).resolve().parents[1]
    name = (
        "selector_backend.dll" if sys.platform == "win32" else "libselector_backend.so"
    )
    path = root / "build" / "selector_native" / name
    if not path.is_file():
        raise RuntimeError(
            "Compile the selector kernels with python native/build.py selectors"
        )
    native = ctypes.CDLL(str(path))
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    i8 = np.ctypeslib.ndpointer(dtype=np.int8, flags="C_CONTIGUOUS")
    u64 = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
    boolean = np.ctypeslib.ndpointer(dtype=np.bool_, flags="C_CONTIGUOUS")
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    integer, real = ctypes.c_int, ctypes.c_double
    native.accumulate_agreement.argtypes = [i32, i32, integer, integer, integer, i64]
    native.accumulate_agreement.restype = None
    native.vote_addition_errors.argtypes = [
        i32,
        i32,
        i32,
        i32,
        integer,
        integer,
        integer,
        i32,
    ]
    native.vote_addition_errors.restype = None
    native.mutual_information_lookup.argtypes = [
        i32,
        i32,
        i32,
        f64,
        f64,
        integer,
        integer,
        integer,
        integer,
        real,
        real,
        f64,
    ]
    native.mutual_information_lookup.restype = None
    native.update_residual_coverage.argtypes = [
        boolean,
        i32,
        i32,
        i32,
        i8,
        integer,
        integer,
        integer,
        integer,
        i32,
    ]
    native.update_residual_coverage.restype = None
    native.bitset_residual_coverage.argtypes = [
        u64,
        u64,
        i32,
        i32,
        integer,
        integer,
        i32,
    ]
    native.bitset_residual_coverage.restype = None
    return native


def update_agreement(encoded, candidates, selected, agreement):
    ids = np.asarray(candidates, dtype=np.int32)
    library().accumulate_agreement(
        encoded, ids, encoded.shape[1], len(ids), selected, agreement
    )


def update_coverage(correct, truth, candidates, changed, delta, coverage):
    library().update_residual_coverage(
        correct,
        truth,
        candidates,
        changed,
        delta,
        correct.shape[1],
        coverage.shape[1],
        len(candidates),
        len(changed),
        coverage,
    )


def count_bitset_coverage(masks, residual, candidates, offsets):
    classes = len(offsets) - 1
    coverage = np.empty((len(candidates), classes), dtype=np.int32)
    library().bitset_residual_coverage(
        masks, residual, candidates, offsets, classes, len(candidates), coverage
    )
    return coverage


def addition_errors(counts, encoded, truth, candidates):
    ids = np.asarray(candidates, dtype=np.int32)
    errors = np.empty(len(ids), dtype=np.int32)
    library().vote_addition_errors(
        counts, encoded, truth, ids, encoded.shape[1], len(counts), len(ids), errors
    )
    return errors


@lru_cache(maxsize=1)
def drep_path_function():
    native = library()
    try:
        function = native.drep_selection_path
    except AttributeError as exc:
        raise RuntimeError('Rebuild the selector kernels with python native/build.py selectors') from exc
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    function.argtypes = [i32, i32, i32, *([ctypes.c_int] * 6), i32, f64, i32]
    function.restype = ctypes.c_int
    return function


def drep_path(encoded, truth, classes, shortlist_sizes, natural_stop, threads):
    limit = len(shortlist_sizes)
    trace = np.empty((limit, 4), dtype=np.int32)
    reached = np.empty(limit)
    actual_threads = np.empty(1, dtype=np.int32)
    length = drep_path_function()(
        encoded, truth, shortlist_sizes, *encoded.shape, classes, limit,
        natural_stop, threads, trace, reached, actual_threads,
    )
    return trace[:length], reached[:length], int(actual_threads[0])


def lookup_scores(
    encoded,
    reference,
    ids,
    marginals,
    count_log,
    classes,
    reference_classes,
    reference_marginal,
    log_samples,
):
    scores = np.empty(len(ids), dtype=np.float64)
    library().mutual_information_lookup(
        encoded,
        reference,
        ids,
        marginals,
        count_log,
        encoded.shape[1],
        classes,
        reference_classes,
        len(ids),
        reference_marginal,
        log_samples,
        scores,
    )
    return scores
