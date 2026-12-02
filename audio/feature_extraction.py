import argparse
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audio.audio_features import (
    extract_features_from_file,
    extract_windowed_features_from_file,
)

AUDIO_PATH = ROOT / "data" / "processed" / "filtered_audio.wav"
OUTPUT_PATH = ROOT / "data" / "processed" / "audio_features.csv"


def main():
    parser = argparse.ArgumentParser(
        description="Extract acoustic features from filtered_audio.wav."
    )
    parser.add_argument(
        "--single-window",
        action="store_true",
        help="Extract a single whole-clip feature row instead of sliding windows.",
    )
    parser.add_argument(
        "--window-sec",
        type=float,
        default=2.0,
        help="Sliding window duration in seconds (default: 2.0).",
    )
    parser.add_argument(
        "--hop-sec",
        type=float,
        default=1.0,
        help="Sliding window step size in seconds (default: 1.0).",
    )
    args = parser.parse_args()

    if not AUDIO_PATH.exists():
        raise FileNotFoundError(
            f"Filtered audio not found: {AUDIO_PATH}. Run signal_processing.py first."
        )

    # filtered_audio.wav has already passed through signal_processing.py's bandpass filter.
    if args.single_window:
        rows = [extract_features_from_file(AUDIO_PATH, apply_bandpass=False)]
    else:
        rows = extract_windowed_features_from_file(
            AUDIO_PATH,
            apply_bandpass=False,
            window_sec=args.window_sec,
            hop_sec=args.hop_sec,
        )

    df = pd.DataFrame(rows)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("Audio loaded and features extracted successfully!")
    print(f"Extracted {len(df)} window(s).")
    print("\n--- EXTRACTED AUDIO FEATURES ---")
    print(df.to_string(index=False))
    print("\nFeatures saved successfully:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
