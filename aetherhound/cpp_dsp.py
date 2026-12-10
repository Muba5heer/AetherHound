#!/usr/bin/env python3
"""
cpp_dsp.py - C++ DSP Shared-Library Bridge with Automatic NumPy Fallback.

Loads the compiled `dsp_fast.cpp` shared library (`aether_dsp.dll` /
`libaether_dsp.so` / `libaether_dsp.dylib`) via `ctypes` when available, and
falls back transparently to identical vectorized NumPy kernels otherwise.
"""

from __future__ import annotations

import ctypes
import platform
from pathlib import Path
from typing import Optional

import numpy as np

_CPP_DIR = Path(__file__).resolve().parent.parent / "cpp"


def _candidate_lib_names() -> tuple[str, ...]:
    sys_name = platform.system()
    if sys_name == "Windows":
        return ("aether_dsp.dll", "libaether_dsp.dll")
    if sys_name == "Darwin":
        return ("libaether_dsp.dylib",)
    return ("libaether_dsp.so",)


def _load_library() -> Optional[ctypes.CDLL]:
    for name in _candidate_lib_names():
        lib_path = _CPP_DIR / name
        if lib_path.exists():
            try:
                lib = ctypes.CDLL(str(lib_path))
                c_f32_p = ctypes.POINTER(ctypes.c_float)

                lib.aether_log_db_normalize.argtypes = [
                    c_f32_p,
                    c_f32_p,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_float,
                    ctypes.c_float,
                ]
                lib.aether_log_db_normalize.restype = None

                lib.aether_downsample_max_2d.argtypes = [
                    c_f32_p,
                    c_f32_p,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                ]
                lib.aether_downsample_max_2d.restype = None

                lib.aether_subtract_noise_floor.argtypes = [
                    c_f32_p,
                    c_f32_p,
                    c_f32_p,
                    ctypes.c_int32,
                    ctypes.c_float,
                ]
                lib.aether_subtract_noise_floor.restype = None
                return lib
            except OSError:
                continue
    return None


_LIB = _load_library()


def dsp_backend_name() -> str:
    """Return the active DSP math backend identifier."""
    return "C++17 (ctypes)" if _LIB is not None else "NumPy (fallback)"


def log_db_normalize(
    mag_sq: np.ndarray, db_min: float, db_inv_span: float
) -> np.ndarray:
    """Convert linear Mag^2 FFT batch (N, N_FFT) to [0, 1] normalized log-dB."""
    arr = np.ascontiguousarray(mag_sq, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    n_vecs, n_fft = arr.shape
    if _LIB is not None:
        out = np.empty_like(arr)
        _LIB.aether_log_db_normalize(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int32(n_vecs),
            ctypes.c_int32(n_fft),
            ctypes.c_float(db_min),
            ctypes.c_float(db_inv_span),
        )
        return out

    db = 10.0 * np.log10(np.maximum(arr, 1e-12))
    return np.clip((db - db_min) * db_inv_span, 0.0, 1.0).astype(np.float32)


def downsample_max_2d(matrix_2d: np.ndarray, target_cols: int) -> np.ndarray:
    """Bin-wise max-pool a 2D spectrogram (rows, n_bins) down to target_cols."""
    arr = np.ascontiguousarray(matrix_2d, dtype=np.float32)
    rows, n_bins = arr.shape
    if target_cols >= n_bins:
        return arr

    if _LIB is not None:
        out = np.empty((rows, target_cols), dtype=np.float32)
        _LIB.aether_downsample_max_2d(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int32(rows),
            ctypes.c_int32(n_bins),
            ctypes.c_int32(target_cols),
        )
        return out

    edges = np.linspace(0, n_bins, target_cols + 1, dtype=np.int32)
    out = np.empty((rows, target_cols), dtype=np.float32)
    for c in range(target_cols):
        lo, hi = int(edges[c]), int(edges[c + 1])
        if hi <= lo:
            hi = min(n_bins, lo + 1)
        out[:, c] = arr[:, lo:hi].max(axis=1)
    return out


def subtract_noise_floor(
    frame: np.ndarray, floor_ema: np.ndarray, floor_weight: float = 0.0
) -> np.ndarray:
    """Optional spectral noise-floor suppression for stationary room hum."""
    f_arr = np.ascontiguousarray(frame, dtype=np.float32)
    e_arr = np.ascontiguousarray(floor_ema, dtype=np.float32)
    if _LIB is not None:
        out = np.empty_like(f_arr)
        _LIB.aether_subtract_noise_floor(
            f_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            e_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int32(f_arr.size),
            ctypes.c_float(floor_weight),
        )
        return out
    return np.maximum(0.0, f_arr - floor_weight * e_arr).astype(np.float32)
