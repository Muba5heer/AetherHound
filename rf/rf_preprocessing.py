"""Shared RF IQ / envelope loading and preprocessing utilities."""

from pathlib import Path
import numpy as np
import pandas as pd

RF_SAMPLE_RATE = 250_000


def load_rf_capture(rf_path: str | Path) -> np.ndarray:
    """Load an RF capture from .npy (complex IQ or real envelope) or .csv."""
    path = Path(rf_path)
    if not path.exists():
        raise FileNotFoundError(f"RF capture file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".npy":
        data = np.load(str(path))
        return np.asarray(data).reshape(-1)

    if suffix == ".csv":
        df = pd.read_csv(path)
        lower_cols = {c.strip().lower(): c for c in df.columns}
        if "i" in lower_cols and "q" in lower_cols:
            i_vals = df[lower_cols["i"]].to_numpy(dtype=np.float32)
            q_vals = df[lower_cols["q"]].to_numpy(dtype=np.float32)
            return i_vals + 1j * q_vals
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            raise ValueError(f"No numeric RF samples found in {path}")
        return df[numeric_cols[0]].to_numpy(dtype=np.float32)

    raise ValueError(f"Unsupported RF capture format '{suffix}'. Use .npy or .csv.")


def preprocess_rf_signal(signal: np.ndarray) -> np.ndarray:
    """Remove DC offset from complex IQ or real RF samples and handle NaNs."""
    arr = np.asarray(signal).reshape(-1)
    if arr.size == 0:
        raise ValueError("RF signal is empty.")

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if np.iscomplexobj(arr):
        centered = arr.astype(np.complex64) - np.mean(arr)
    else:
        centered = arr.astype(np.float32) - float(np.mean(arr))
    return centered
