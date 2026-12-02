import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audio.audio_features import extract_features_from_file

FILES = {
    "Normal Room": ROOT / "data" / "raw" / "test_recordings" / "normal_room.wav",
    "Quiet Room": ROOT / "data" / "raw" / "test_recordings" / "quiet_room.wav",
    "Simulated Anomaly": ROOT / "data" / "raw" / "simulated" / "anomalous" / "sample_0.wav",
}
OUTPUT_CSV = ROOT / "reports" / "feature_comparison.csv"


def main():
    results = []
    for name, path in FILES.items():
        if path.exists():
            row = extract_features_from_file(path, apply_bandpass=True)
            row["Audio Type"] = name
            results.append(row)
        else:
            print("File missing:", path)

    df = pd.DataFrame(results)
    if not df.empty:
        df = df.set_index("Audio Type")
        print("\nAETHERHOUND TEST FEATURE COMPARISON (Bandpass Filtered)")
        print("=" * 60)
        print(df.round(5).to_string())

        OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUTPUT_CSV)
        print("\nSaved:", OUTPUT_CSV)
    else:
        print("No audio files found.")


if __name__ == "__main__":
    main()
