import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io.wavfile import write

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audio.audio_features import extract_audio_features
from audio.audio_preprocessing import DEFAULT_SAMPLE_RATE, preprocess_audio

NORMAL_FOLDER = ROOT / "data" / "raw" / "simulated" / "normal"
ANOMALY_FOLDER = ROOT / "data" / "raw" / "simulated" / "anomalous"
OUTPUT_CSV = ROOT / "data" / "processed" / "training_dataset.csv"

SAMPLE_RATE = DEFAULT_SAMPLE_RATE
DURATION = 5
SAMPLES = SAMPLE_RATE * DURATION
PAIRS_TO_GENERATE = 60


def _generate_normal_sample(t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Synthesize varied benign room hum and broadband ambient noise."""
    noise_amp = float(rng.uniform(0.001, 0.01))
    noise = noise_amp * rng.standard_normal(len(t))
    if rng.random() < 0.35:
        # Pure broadband ambient hiss without strong tonal hum
        return noise
    hum_freq = float(rng.choice([60.0, 120.0, 180.0]))
    hum_amp = float(rng.uniform(0.002, 0.025))
    return hum_amp * np.sin(2 * np.pi * hum_freq * t) + noise


def _generate_anomaly_sample(
    t: np.ndarray, mode: int, rng: np.random.Generator
) -> np.ndarray:
    """Synthesize pulsed audible, FSK, or near-ultrasonic covert-channel signals."""
    noise = float(rng.uniform(0.003, 0.01)) * rng.standard_normal(len(t))
    if mode == 0:
        carrier = float(rng.uniform(1800.0, 4500.0))
        pulse_hz = float(rng.uniform(5.0, 15.0))
        pulse = (np.sin(2 * np.pi * pulse_hz * t) > 0).astype(float)
        return 0.03 * np.sin(2 * np.pi * carrier * t) * pulse + noise
    if mode == 1:
        f_low = float(rng.uniform(2000.0, 2600.0))
        f_high = f_low + float(rng.uniform(800.0, 1400.0))
        baud = float(rng.uniform(6.0, 14.0))
        bits = (np.sin(2 * np.pi * baud * t) > 0).astype(float)
        freq = np.where(bits > 0.5, f_low, f_high)
        phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
        return 0.025 * np.sin(phase) + noise
    # Mode 2: near-ultrasonic covert beacon (18-20 kHz)
    carrier = float(rng.uniform(18000.0, 20000.0))
    pulse_hz = float(rng.uniform(4.0, 10.0))
    pulse = (np.sin(2 * np.pi * pulse_hz * t) > 0).astype(float)
    return 0.025 * np.sin(2 * np.pi * carrier * t) * pulse + noise


def main():
    NORMAL_FOLDER.mkdir(parents=True, exist_ok=True)
    ANOMALY_FOLDER.mkdir(parents=True, exist_ok=True)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    t = np.arange(SAMPLES) / SAMPLE_RATE
    dataset = []

    # Generate 60 normal and 60 simulated anomaly samples (20 per anomaly mode)
    for i in range(PAIRS_TO_GENERATE):
        normal = _generate_normal_sample(t, rng)
        anomaly = _generate_anomaly_sample(t, mode=i % 3, rng=rng)

        for audio, folder, label in [
            (normal, NORMAL_FOLDER, 0),
            (anomaly, ANOMALY_FOLDER, 1),
        ]:
            clipped = np.clip(audio, -1, 1)
            filename = folder / f"sample_{i}.wav"
            write(
                str(filename),
                SAMPLE_RATE,
                (clipped * 32767).astype(np.int16),
            )

            processed = preprocess_audio(
                clipped, sample_rate=SAMPLE_RATE, apply_bandpass=True
            )
            features = extract_audio_features(processed, sample_rate=SAMPLE_RATE)
            features["label"] = label
            dataset.append(features)

    df = pd.DataFrame(dataset)
    df.to_csv(OUTPUT_CSV, index=False)

    print("Dataset generated successfully!")
    print("Total samples:", len(df))
    print(df["label"].value_counts().sort_index())
    print("Saved:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
