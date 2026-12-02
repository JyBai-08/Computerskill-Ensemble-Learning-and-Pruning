"""ctypes wrapper around plain integer/double buffers, with explicit OpenMP count."""
import ctypes
import os
from pathlib import Path
import shutil
import sys
import numpy as np

_library=None
_directories=[]

def library():
    global _library
    if _library is None:
        root=Path(__file__).resolve().parents[1]
        path=root/'build/mi_native'/('mi_backend.dll' if sys.platform=='win32' else 'libmi_backend.so')
        if not path.exists():raise RuntimeError('Native MI backend missing: run python native/build.py mi')
        if sys.platform=='win32' and shutil.which('g++'):
            _directories.append(os.add_dll_directory(str(Path(shutil.which('g++')).parent)))
        _library=ctypes.CDLL(str(path))
        pointer=ctypes.POINTER(ctypes.c_int32)
        _library.mi_scores.argtypes=[pointer,pointer,pointer]+[ctypes.c_int]*8+[ctypes.POINTER(ctypes.c_double)]
        _library.mi_scores.restype=ctypes.c_int
        _library.mi_threads_used.argtypes=[ctypes.c_int]
        _library.mi_threads_used.restype=ctypes.c_int
    return _library

def actual_threads(requested):return library().mi_threads_used(requested)

def native_scores(p,y,ids,selected,metric,c,cy,threads):
    p=np.ascontiguousarray(p,dtype=np.int32);y=np.ascontiguousarray(y,dtype=np.int32)
    ids=np.ascontiguousarray(ids,dtype=np.int32)
    out=np.empty(len(ids),dtype=np.float64)
    pointer=ctypes.POINTER(ctypes.c_int32)
    status=library().mi_scores(p.ctypes.data_as(pointer),y.ctypes.data_as(pointer),ids.ctypes.data_as(pointer),
        p.shape[0],p.shape[1],len(ids),c,cy,int(selected),{'relevance':0,'redundancy':1,'joint_pair':2}[metric],
        threads,out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    if status:raise RuntimeError(f'Native MI returned status {status}')
    return out
