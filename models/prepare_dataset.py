from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MIXED_INPUT = ROOT / "data" / "processed" / "training_dataset_mixed.csv"
SIMULATED_INPUT = ROOT / "data" / "processed" / "training_dataset.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "cleaned_dataset.csv"


def main():
    print("AETHERHOUND DATASET PREPARATION")
    print("=" * 45)

    input_path = MIXED_INPUT if MIXED_INPUT.exists() else SIMULATED_INPUT
    if not input_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    df = pd.read_csv(input_path)
    print("Source dataset:", input_path)
    print("Original dataset shape:", df.shape)

    df = df.drop_duplicates().dropna()
    if "label" not in df.columns:
        raise ValueError("The dataset does not contain a 'label' column.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("\nDataset cleaned successfully!")
    print("Cleaned dataset shape:", df.shape)
    print("\nClass distribution:")
    print(df["label"].value_counts().sort_index())
    print("\nSaved at:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
