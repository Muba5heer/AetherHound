import argparse
import sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audio.audio_preprocessing import (
    filter_noise,
    load_wav_audio,
    normalize_audio,
)

DEFAULT_INPUT_FILE = ROOT / "data" / "raw" / "sample_audio.wav"
OUTPUT_FOLDER = ROOT / "data" / "processed"


def load_audio(input_file: Path):
    try:
        sample_rate, audio = load_wav_audio(input_file)
        print("Audio loaded successfully!")
        print("Input file:", input_file)
        print("Sample rate:", sample_rate)
        print("Audio shape:", audio.shape)
        return sample_rate, audio
    except Exception as e:
        print("Error loading audio:", e)
        return None, None


def analyze_signal(audio, sample_rate):
    rms = np.sqrt(np.mean(audio ** 2))
    peak = np.max(np.abs(audio))

    frequencies = np.fft.rfftfreq(len(audio), d=1 / sample_rate)
    fft_values = np.abs(np.fft.rfft(audio))

    # Ignore zero frequency
    dominant_index = np.argmax(fft_values[1:]) + 1
    dominant_frequency = frequencies[dominant_index]

    print("\n--- SIGNAL ANALYSIS ---")
    print("RMS Energy:", round(float(rms), 5))
    print("Peak Amplitude:", round(float(peak), 5))
    print("Dominant Frequency:", round(float(dominant_frequency), 2), "Hz")


def save_processed_audio(audio, sample_rate):
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_FOLDER / "filtered_audio.wav"

    audio_int16 = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    wavfile.write(str(output_file), sample_rate, audio_int16)
    print("\nProcessed audio saved:", output_file)


def main():
    parser = argparse.ArgumentParser(description="Filter and analyze an audio WAV file.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_FILE,
        help="Path to input WAV file (default: data/raw/sample_audio.wav).",
    )
    args = parser.parse_args()

    sample_rate, audio = load_audio(args.input)
    if audio is None:
        raise SystemExit(1)

    audio = normalize_audio(audio)
    filtered_audio = filter_noise(audio, sample_rate)
    analyze_signal(filtered_audio, sample_rate)
    save_processed_audio(filtered_audio, sample_rate)
    print("\nSignal processing completed!")


if __name__ == "__main__":
    main()
