import argparse
import sys
from pathlib import Path
import matplotlib
import numpy as np
from scipy.signal import spectrogram

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audio.audio_preprocessing import load_wav_audio

AUDIO_PATH = ROOT / "data" / "processed" / "filtered_audio.wav"
OUTPUT_PATH = ROOT / "data" / "processed" / "spectrogram.png"


def main():
    parser = argparse.ArgumentParser(description="Generate AetherHound audio spectrogram.")
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save spectrogram.png without opening an interactive plot window.",
    )
    args = parser.parse_args()

    if args.no_show:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    if not AUDIO_PATH.exists():
        print("Audio file not found. Run signal_processing.py first.")
        raise SystemExit(1)

    sample_rate, audio = load_wav_audio(AUDIO_PATH)
    frequencies, times, power = spectrogram(
        audio,
        fs=sample_rate,
        nperseg=1024,
        noverlap=512,
    )
    power_db = 10 * np.log10(power + 1e-10)

    plt.figure(figsize=(12, 6))
    plt.pcolormesh(times, frequencies, power_db, shading="auto")
    plt.title("AetherHound Audio Spectrogram")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Frequency (Hz)")
    plt.colorbar(label="Power (dB)")
    plt.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH)
    print("Spectrogram saved successfully:", OUTPUT_PATH)

    if args.no_show:
        plt.close()
    else:
        plt.show()


if __name__ == "__main__":
    main()
