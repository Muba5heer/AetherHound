"""Shared acoustic feature extraction for training, testing, and inference."""

from pathlib import Path
import librosa
import numpy as np

from audio.audio_preprocessing import (
    DEFAULT_SAMPLE_RATE,
    load_wav_audio,
    preprocess_audio,
)

FEATURE_COLUMNS = [
    "RMS",
    "ZCR",
    "Centroid",
    "Bandwidth",
    "Rolloff",
    "Spectral_Flatness",
    "Ultrasonic_Ratio",
    *[f"MFCC_{i}" for i in range(1, 14)],
]


def _ultrasonic_energy_ratio(
    audio: np.ndarray,
    sample_rate: int,
    low_hz: float = 17000.0,
    high_hz: float = 21000.0,
) -> float:
    """Compute the fraction of signal energy inside the near-ultrasonic band."""
    if len(audio) == 0:
        return 0.0
    spectrum = np.abs(np.fft.rfft(audio)) ** 2
    freqs = np.fft.rfftfreq(len(audio), d=1.0 / sample_rate)
    total_energy = float(np.sum(spectrum))
    if total_energy <= 1e-18:
        return 0.0
    band_mask = (freqs >= low_hz) & (freqs <= high_hz)
    return float(np.sum(spectrum[band_mask]) / total_energy)


def _load_audio(
    audio_path: str | Path, target_sr: int = DEFAULT_SAMPLE_RATE
) -> tuple[int, np.ndarray]:
    """Load WAV or generic audio as normalized mono float32 at target_sr."""
    path = Path(audio_path)
    if path.suffix.lower() == ".wav":
        sr, audio = load_wav_audio(path)
        if sr != target_sr:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
            sr = target_sr
    else:
        audio, sr = librosa.load(str(path), sr=target_sr, mono=True)
    return sr, audio


def extract_audio_features(
    audio: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> dict[str, float]:
    """Extract time-, spectral-, ultrasonic-, and MFCC-domain features from mono audio."""
    y = np.asarray(audio, dtype=np.float32).flatten()

    rms = float(np.mean(librosa.feature.rms(y=y)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sample_rate)))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sample_rate)))
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sample_rate)))
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
    ultrasonic_ratio = _ultrasonic_energy_ratio(y, sample_rate=sample_rate)
    mfcc = librosa.feature.mfcc(y=y, sr=sample_rate, n_mfcc=13)

    features = {
        "RMS": rms,
        "ZCR": zcr,
        "Centroid": centroid,
        "Bandwidth": bandwidth,
        "Rolloff": rolloff,
        "Spectral_Flatness": flatness,
        "Ultrasonic_Ratio": ultrasonic_ratio,
    }
    for i in range(13):
        features[f"MFCC_{i + 1}"] = float(np.mean(mfcc[i]))

    return features


def extract_windowed_features(
    audio: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    window_sec: float = 2.0,
    hop_sec: float = 1.0,
) -> list[dict[str, float]]:
    """Extract features over sliding time windows so short covert bursts are preserved."""
    y = np.asarray(audio, dtype=np.float32).flatten()
    win_samples = max(1, int(round(window_sec * sample_rate)))
    hop_samples = max(1, int(round(hop_sec * sample_rate)))

    if len(y) <= win_samples:
        feats = extract_audio_features(y, sample_rate=sample_rate)
        feats["Window_Index"] = 1
        feats["Window_Start_Sec"] = 0.0
        feats["Window_End_Sec"] = round(len(y) / sample_rate, 3)
        return [feats]

    rows = []
    starts = list(range(0, len(y) - win_samples + 1, hop_samples))
    if starts[-1] + win_samples < len(y):
        starts.append(len(y) - win_samples)

    for idx, start in enumerate(starts, start=1):
        end = start + win_samples
        feats = extract_audio_features(y[start:end], sample_rate=sample_rate)
        feats["Window_Index"] = idx
        feats["Window_Start_Sec"] = round(start / sample_rate, 3)
        feats["Window_End_Sec"] = round(end / sample_rate, 3)
        rows.append(feats)

    return rows


def extract_features_from_file(
    audio_path: str | Path,
    apply_bandpass: bool = True,
    target_sr: int = DEFAULT_SAMPLE_RATE,
) -> dict[str, float]:
    """Load an audio file, apply standard preprocessing, and extract clip-level features."""
    sr, audio = _load_audio(audio_path, target_sr=target_sr)
    processed = preprocess_audio(audio, sample_rate=sr, apply_bandpass=apply_bandpass)
    return extract_audio_features(processed, sample_rate=sr)


def extract_windowed_features_from_file(
    audio_path: str | Path,
    apply_bandpass: bool = True,
    target_sr: int = DEFAULT_SAMPLE_RATE,
    window_sec: float = 2.0,
    hop_sec: float = 1.0,
) -> list[dict[str, float]]:
    """Load an audio file, preprocess it, and extract sliding-window features."""
    sr, audio = _load_audio(audio_path, target_sr=target_sr)
    processed = preprocess_audio(audio, sample_rate=sr, apply_bandpass=apply_bandpass)
    return extract_windowed_features(
        processed, sample_rate=sr, window_sec=window_sec, hop_sec=hop_sec
    )
