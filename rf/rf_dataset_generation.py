"""Generate synthetic RF benign noise and covert-channel IQ captures."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf.rf_features import extract_rf_features
from rf.rf_preprocessing import RF_SAMPLE_RATE

NORMAL_DIR = ROOT / "data" / "raw" / "rf" / "simulated" / "normal"
ANOMALY_DIR = ROOT / "data" / "raw" / "rf" / "simulated" / "anomalous"
SAMPLE_RF_PATH = ROOT / "data" / "raw" / "rf" / "sample_rf.npy"
OUTPUT_CSV = ROOT / "data" / "processed" / "rf_training_dataset.csv"

DURATION_SEC = 1.0
SAMPLES = int(RF_SAMPLE_RATE * DURATION_SEC)
PAIRS_TO_GENERATE = 60


def _complex_noise(n: int, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Generate complex circular white Gaussian thermal noise."""
    return (
        sigma / np.sqrt(2.0) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    ).astype(np.complex64)


def generate_normal_rf(rng: np.random.Generator, n: int = SAMPLES) -> np.ndarray:
    """Synthesize benign thermal noise + low-level wideband ambient RF activity."""
    sigma = float(rng.uniform(0.01, 0.04))
    noise = _complex_noise(n, sigma, rng)
    # Mild wideband OFDM-like ambient ripple across many subcarriers
    t = np.arange(n) / RF_SAMPLE_RATE
    ambient = np.zeros(n, dtype=np.complex64)
    for freq in rng.uniform(-80_000, 80_000, size=6):
        ambient += (0.004 * np.exp(1j * 2 * np.pi * freq * t)).astype(np.complex64)
    return noise + ambient


def generate_anomaly_rf(
    mode: int, rng: np.random.Generator, n: int = SAMPLES
) -> np.ndarray:
    """Synthesize OOK beacon, FSK subcarrier, or bursty BPSK covert RF signals."""
    t = np.arange(n) / RF_SAMPLE_RATE
    noise = _complex_noise(n, float(rng.uniform(0.01, 0.03)), rng)

    if mode == 0:
        # Mode 0: OOK / ASK covert beacon
        carrier = float(rng.uniform(15_000, 90_000)) * rng.choice([-1.0, 1.0])
        pulse_hz = float(rng.uniform(6.0, 20.0))
        duty = (np.sin(2 * np.pi * pulse_hz * t) > 0.3).astype(np.float32)
        sig = 0.06 * duty * np.exp(1j * 2 * np.pi * carrier * t)
        return (sig + noise).astype(np.complex64)

    if mode == 1:
        # Mode 1: FSK covert subcarrier hopping between two offsets
        f0 = float(rng.uniform(20_000, 50_000))
        f1 = f0 + float(rng.uniform(15_000, 35_000))
        baud = float(rng.uniform(10.0, 30.0))
        bits = (np.sin(2 * np.pi * baud * t) > 0).astype(float)
        freqs = np.where(bits > 0.5, f0, f1)
        phase = 2 * np.pi * np.cumsum(freqs) / RF_SAMPLE_RATE
        sig = 0.05 * np.exp(1j * phase)
        return (sig + noise).astype(np.complex64)

    # Mode 2: Intermittent BPSK covert burst
    carrier = float(rng.uniform(25_000, 85_000))
    burst_mask = np.zeros(n, dtype=np.float32)
    start = int(rng.integers(int(0.1 * n), int(0.5 * n)))
    length = int(rng.integers(int(0.15 * n), int(0.35 * n)))
    burst_mask[start : start + length] = 1.0
    bpsk_symbols = np.where(np.sin(2 * np.pi * 40.0 * t) >= 0, 1.0, -1.0)
    sig = 0.08 * burst_mask * bpsk_symbols * np.exp(1j * 2 * np.pi * carrier * t)
    return (sig + noise).astype(np.complex64)


def main():
    NORMAL_DIR.mkdir(parents=True, exist_ok=True)
    ANOMALY_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(77)
    rows = []

    for i in range(PAIRS_TO_GENERATE):
        normal_sig = generate_normal_rf(rng)
        anom_sig = generate_anomaly_rf(mode=i % 3, rng=rng)

        for sig, folder, label in [
            (normal_sig, NORMAL_DIR, 0),
            (anom_sig, ANOMALY_DIR, 1),
        ]:
            out_path = folder / f"rf_sample_{i}.npy"
            np.save(str(out_path), sig)
            feats = extract_rf_features(sig, sample_rate=RF_SAMPLE_RATE)
            feats["label"] = label
            rows.append(feats)

    # Save a baseline sample_rf.npy if one doesn't exist yet
    if not SAMPLE_RF_PATH.exists():
        SAMPLE_RF_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(SAMPLE_RF_PATH), generate_normal_rf(rng))

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)

    print("RF dataset generated successfully!")
    print("Total samples:", len(df))
    print(df["label"].value_counts().sort_index())
    print("Saved:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
