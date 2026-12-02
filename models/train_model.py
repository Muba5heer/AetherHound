import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
MIXED_DATASET = ROOT / "data" / "processed" / "training_dataset_mixed.csv"
SIMULATED_DATASET = ROOT / "data" / "processed" / "training_dataset.csv"
TEST_FILE = ROOT / "data" / "processed" / "test_dataset.csv"
MODEL_PATH = ROOT / "models" / "anomaly_model.pkl"


def main():
    parser = argparse.ArgumentParser(description="Train AetherHound anomaly detector.")
    parser.add_argument(
        "--simulated-only",
        action="store_true",
        help="Train only on simulated training_dataset.csv instead of mixed data.",
    )
    args = parser.parse_args()

    if args.simulated_only:
        dataset_path = SIMULATED_DATASET
    elif MIXED_DATASET.exists():
        dataset_path = MIXED_DATASET
    else:
        print(
            f"Warning: {MIXED_DATASET} not found; falling back to {SIMULATED_DATASET}."
        )
        dataset_path = SIMULATED_DATASET

    if not dataset_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {dataset_path}")

    df = pd.read_csv(dataset_path).dropna().drop_duplicates()

    print("Dataset loaded successfully:", dataset_path)
    print("Dataset shape:", df.shape)
    print("Label distribution:\n", df["label"].value_counts().sort_index())

    X = df.drop(columns=["label"])
    y = df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    )

    print("\nTraining model...")
    model.fit(X_train, y_train)

    TEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    test_output = X_test.copy()
    test_output["label"] = y_test
    test_output.to_csv(TEST_FILE, index=False)
    print("Test dataset saved:", TEST_FILE)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("\nMODEL EVALUATION")
    print("-" * 25)
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Anomalous"],
            zero_division=0,
        )
    )
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_columns": list(X.columns),
            "training_dataset": str(dataset_path.relative_to(ROOT)),
        },
        MODEL_PATH,
    )

    print("\nModel saved successfully!")
    print("Location:", MODEL_PATH)


if __name__ == "__main__":
    main()
