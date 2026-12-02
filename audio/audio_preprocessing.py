"""Shared audio loading, normalization, and bandpass filtering utilities."""

from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

DEFAULT_SAMPLE_RATE = 44100
BANDPASS_LOW_HZ = 100.0
BANDPASS_HIGH_HZ = 21000.0
FILTER_ORDER = 4


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Convert integer or float PCM audio into mono float32 in [-1.0, 1.0]."""
    arr = np.asarray(audio)
    if np.issubdtype(arr.dtype, np.integer):
        max_value = float(np.iinfo(arr.dtype).max)
        arr = arr.astype(np.float32) / max_value
    else:
        arr = arr.astype(np.float32)

    if arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)

    return arr


def filter_noise(
    audio: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    low_hz: float = BANDPASS_LOW_HZ,
    high_hz: float = BANDPASS_HIGH_HZ,
    order: int = FILTER_ORDER,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter to mono audio."""
    nyquist = sample_rate / 2.0
    if nyquist <= high_hz:
        raise ValueError(
            f"Sample rate {sample_rate} Hz is too low for {high_hz} Hz cutoff."
        )

    sos = butter(
        order,
        [low_hz, high_hz],
        btype="bandpass",
        fs=sample_rate,
        output="sos",
    )
    return sosfiltfilt(sos, audio, axis=0).astype(np.float32)


def load_wav_audio(audio_path: str | Path) -> tuple[int, np.ndarray]:
    """Load a WAV file and return (sample_rate, normalized_mono_float32)."""
    sample_rate, audio = wavfile.read(str(audio_path))
    return int(sample_rate), normalize_audio(audio)


def preprocess_audio(
    audio: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    apply_bandpass: bool = True,
) -> np.ndarray:
    """Normalize audio and optionally apply the standard AetherHound bandpass filter."""
    normalized = normalize_audio(audio)
    if not apply_bandpass:
        return normalized
    return filter_noise(normalized, sample_rate=sample_rate)
