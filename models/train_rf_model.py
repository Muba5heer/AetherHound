from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "processed" / "rf_training_dataset.csv"
TEST_FILE = ROOT / "data" / "processed" / "rf_test_dataset.csv"
MODEL_PATH = ROOT / "models" / "rf_anomaly_model.pkl"


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"RF training dataset not found: {DATASET_PATH}. Run rf/rf_dataset_generation.py first."
        )

    df = pd.read_csv(DATASET_PATH).dropna().drop_duplicates()

    print("RF dataset loaded successfully:", DATASET_PATH)
    print("Dataset shape:", df.shape)

    X = df.drop(columns=["label"])
    y = df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    TEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    test_output = X_test.copy()
    test_output["label"] = y_test
    test_output.to_csv(TEST_FILE, index=False)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("\nRF MODEL EVALUATION")
    print("-" * 25)
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Normal RF", "Anomalous RF"],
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
            "training_dataset": str(DATASET_PATH.relative_to(ROOT)),
        },
        MODEL_PATH,
    )
    print("\nRF model saved successfully:", MODEL_PATH)


if __name__ == "__main__":
    main()
