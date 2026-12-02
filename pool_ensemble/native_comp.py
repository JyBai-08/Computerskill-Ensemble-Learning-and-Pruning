"""ctypes interface to the serial, integer C++ COMP counting kernel."""

import ctypes
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np


@lru_cache(maxsize=1)
def library():
    root = Path(__file__).resolve().parents[1]
    name = 'comp_backend.dll' if sys.platform == 'win32' else 'libcomp_backend.so'
    path = root/'build'/'comp_native'/name
    if not path.exists():
        raise RuntimeError('Compile the C++ backend with python native/build.py comp')
    native = ctypes.CDLL(str(path))
    boolean = np.ctypeslib.ndpointer(dtype=np.bool_, flags='C_CONTIGUOUS')
    integer = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    long_integer = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
    native.residual_counts.argtypes = [boolean, integer, integer, integer, *([ctypes.c_int]*4), integer]
    native.residual_counts.restype = None
    native.residual_totals.argtypes = [boolean, integer, integer, *([ctypes.c_int]*3), integer]
    native.residual_totals.restype = None
    native.drep_agreement.argtypes = [integer, integer, integer, ctypes.c_int, ctypes.c_int, long_integer]
    native.drep_agreement.restype = None
    native.addition_errors.argtypes = [integer, integer, integer, integer, *([ctypes.c_int]*3), integer]
    native.addition_errors.restype = None
    return native


def residual_counts_cpp(correct, truth, candidates, residual, classes):
    out = np.zeros((len(candidates), classes), dtype=np.int32)
    library().residual_counts(correct, truth, candidates, residual, len(truth), classes,
                              len(candidates), len(residual), out)
    return out


def residual_totals_cpp(correct, candidates, residual):
    out = np.empty(len(candidates), dtype=np.int32)
    library().residual_totals(correct, candidates, residual, correct.shape[1], len(candidates), len(residual), out)
    return out


def agreement_cpp(counts, encoded, candidates):
    ids = np.asarray(candidates, dtype=np.int32)
    result = np.empty(len(ids), dtype=np.int64)
    library().drep_agreement(counts, encoded, ids, encoded.shape[1], len(ids), result)
    return result


def addition_errors_cpp(counts, encoded, target, candidates):
    ids = np.asarray(candidates, dtype=np.int32)
    result = np.empty(len(ids), dtype=np.int32)
    library().addition_errors(counts, encoded, target, ids, encoded.shape[1], len(counts), len(ids), result)
    return result
