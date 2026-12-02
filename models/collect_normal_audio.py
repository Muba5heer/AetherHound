import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import sounddevice as sd
from scipy.io.wavfile import write

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audio.audio_features import extract_audio_features
from audio.audio_preprocessing import DEFAULT_SAMPLE_RATE, preprocess_audio

SAMPLE_RATE = DEFAULT_SAMPLE_RATE
DURATION = 5
DEFAULT_SAMPLES = 10

OUTPUT_FOLDER = ROOT / "data" / "raw" / "real_normal"


def _next_sample_index(folder: Path) -> int:
    """Return the next integer index after existing normal_<N>.wav files."""
    indices = []
    for wav_path in folder.glob("normal_*.wav"):
        suffix = wav_path.stem.split("_")[-1]
        if suffix.isdigit():
            indices.append(int(suffix))
    return max(indices, default=0) + 1


def main():
    parser = argparse.ArgumentParser(
        description="Collect real normal room audio samples and extract features."
    )
    parser.add_argument(
        "--count",
        type=int,
        default=DEFAULT_SAMPLES,
        help=f"Number of recordings to capture (default: {DEFAULT_SAMPLES}).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Start from normal_1.wav and overwrite real_normal_features.csv.",
    )
    args = parser.parse_args()

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_FOLDER / "real_normal_features.csv"

    start_idx = 1 if args.overwrite else _next_sample_index(OUTPUT_FOLDER)
    dataset = []

    print("\nAETHERHOUND NORMAL AUDIO COLLECTION")
    print("=" * 45)
    print(f"Collecting {args.count} normal audio recordings (starting at normal_{start_idx}.wav).")
    print("Record ordinary room sounds.")
    print("Avoid intentionally playing unusual test signals.")

    for offset in range(args.count):
        sample_idx = start_idx + offset
        input(
            f"\nPress ENTER to record sample {offset + 1}/{args.count} (normal_{sample_idx}.wav)..."
        )
        print(f"Recording for {DURATION} seconds...")

        audio = sd.rec(
            int(DURATION * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
        )
        sd.wait()
        audio = audio.flatten()

        filename = OUTPUT_FOLDER / f"normal_{sample_idx}.wav"
        write(
            str(filename),
            SAMPLE_RATE,
            (np.clip(audio, -1, 1) * 32767).astype(np.int16),
        )

        processed = preprocess_audio(
            audio, sample_rate=SAMPLE_RATE, apply_bandpass=True
        )
        features = extract_audio_features(processed, sample_rate=SAMPLE_RATE)
        features["label"] = 0
        dataset.append(features)

        print("Saved:", filename)

    new_df = pd.DataFrame(dataset)
    if not args.overwrite and output_file.exists():
        existing_df = pd.read_csv(output_file)
        df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        df = new_df

    df.to_csv(output_file, index=False)

    print("\nCOLLECTION COMPLETED!")
    print("New recordings added:", len(new_df))
    print("Total feature rows:", len(df))
    print("Feature dataset saved:", output_file)


if __name__ == "__main__":
    main()
