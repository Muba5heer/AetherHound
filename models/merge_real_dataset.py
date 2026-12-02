import argparse
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audio.audio_features import extract_features_from_file

SIMULATED_FILE = ROOT / "data" / "processed" / "training_dataset.csv"
REAL_FILE = ROOT / "data" / "raw" / "real_normal" / "real_normal_features.csv"

SIM_NORMAL_DIR = ROOT / "data" / "raw" / "simulated" / "normal"
SIM_ANOMALY_DIR = ROOT / "data" / "raw" / "simulated" / "anomalous"
REAL_NORMAL_DIR = ROOT / "data" / "raw" / "real_normal"

TRAIN_OUTPUT = ROOT / "data" / "processed" / "training_dataset_mixed.csv"
HOLDOUT_OUTPUT = ROOT / "data" / "processed" / "real_normal_holdout.csv"


def _sorted_numbered_wavs(folder: Path, prefix: str) -> list[Path]:
    """Return WAV files matching <prefix>_<N>.wav sorted numerically by N."""
    matched = []
    for wav_path in folder.glob(f"{prefix}_*.wav"):
        suffix = wav_path.stem.split("_")[-1]
        if suffix.isdigit():
            matched.append((int(suffix), wav_path))
    return [p for _, p in sorted(matched, key=lambda item: item[0])]


def reextract_existing_audio() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-extract bandpass-aligned features from all existing raw WAV files."""
    sim_rows = []
    for folder, label in [(SIM_NORMAL_DIR, 0), (SIM_ANOMALY_DIR, 1)]:
        wavs = _sorted_numbered_wavs(folder, "sample")
        if not wavs:
            raise FileNotFoundError(f"No sample_*.wav files found in {folder}")
        for wav_path in wavs:
            row = extract_features_from_file(wav_path, apply_bandpass=True)
            row["label"] = label
            sim_rows.append(row)

    sim_df = pd.DataFrame(sim_rows)
    SIMULATED_FILE.parent.mkdir(parents=True, exist_ok=True)
    sim_df.to_csv(SIMULATED_FILE, index=False)

    real_wavs = _sorted_numbered_wavs(REAL_NORMAL_DIR, "normal")
    if not real_wavs:
        raise FileNotFoundError(f"No real normal WAVs found in {REAL_NORMAL_DIR}")

    real_rows = []
    for wav_path in real_wavs:
        row = extract_features_from_file(wav_path, apply_bandpass=True)
        row["label"] = 0
        real_rows.append(row)

    real_df = pd.DataFrame(real_rows)
    real_df.to_csv(REAL_FILE, index=False)
    print("Re-extracted bandpass-aligned features from existing raw WAV files.")
    return sim_df, real_df


def main():
    parser = argparse.ArgumentParser(
        description="Merge simulated and real normal audio datasets."
    )
    parser.add_argument(
        "--reextract",
        action="store_true",
        help="Re-extract bandpass-aligned features from existing WAV files first.",
    )
    args = parser.parse_args()

    print("\nAETHERHOUND DATASET MERGING")
    print("=" * 40)

    if args.reextract:
        simulated_df, real_df = reextract_existing_audio()
    else:
        if not SIMULATED_FILE.exists():
            raise FileNotFoundError(f"Missing file: {SIMULATED_FILE}")
        if not REAL_FILE.exists():
            raise FileNotFoundError(f"Missing file: {REAL_FILE}")
        simulated_df = pd.read_csv(SIMULATED_FILE)
        real_df = pd.read_csv(REAL_FILE)

    if len(real_df) < 2:
        raise ValueError("Need at least 2 real normal samples to form a holdout split.")

    # Reserve the last 2 real recordings as an independent holdout set
    split_idx = max(1, len(real_df) - 2)
    real_train = real_df.iloc[:split_idx].copy()
    real_holdout = real_df.iloc[split_idx:].copy()

    feature_columns = [col for col in simulated_df.columns if col != "label"]
    missing = set(feature_columns) - set(real_train.columns)
    if missing:
        raise ValueError(f"Missing real audio features: {missing}")

    real_train = real_train[feature_columns + ["label"]]
    real_holdout = real_holdout[feature_columns + ["label"]]

    merged_df = pd.concat([simulated_df, real_train], ignore_index=True)
    merged_df = merged_df.dropna().drop_duplicates()

    TRAIN_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_csv(TRAIN_OUTPUT, index=False)
    real_holdout.to_csv(HOLDOUT_OUTPUT, index=False)

    print("\nDataset merging completed!")
    print("Simulated dataset:", len(simulated_df))
    print("Real normal training samples:", len(real_train))
    print("Independent real normal test samples:", len(real_holdout))
    print("Combined dataset shape:", merged_df.shape)
    print("Saved training dataset:", TRAIN_OUTPUT)
    print("Saved holdout dataset:", HOLDOUT_OUTPUT)
    print("\nLabel distribution:")
    print(merged_df["label"].value_counts().sort_index())


if __name__ == "__main__":
    main()
