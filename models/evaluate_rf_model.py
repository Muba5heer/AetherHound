import json
import sys
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.ml_utils import align_features_to_model

MODEL_FILE = ROOT / "models" / "rf_anomaly_model.pkl"
TEST_FILE = ROOT / "data" / "processed" / "rf_test_dataset.csv"
OUTPUT_FILE = ROOT / "reports" / "rf_evaluation_metrics.json"


def main():
    print("\nAETHERHOUND RF MODEL EVALUATION")
    print("-" * 40)

    if not MODEL_FILE.exists():
        raise FileNotFoundError("RF model not found. Run train_rf_model.py first.")
    if not TEST_FILE.exists():
        raise FileNotFoundError("RF test dataset not found. Run train_rf_model.py first.")

    bundle = joblib.load(MODEL_FILE)
    model = bundle["model"]
    columns = bundle["feature_columns"]

    df = pd.read_csv(TEST_FILE)
    X_test = align_features_to_model(df, columns)
    y_test = df["label"].astype(int)

    predictions = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
    }

    print(f"Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall: {metrics['recall']:.3f}")
    print(f"F1 Score: {metrics['f1_score']:.3f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, predictions, labels=[0, 1]))
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Normal RF", "Anomalous RF"],
            zero_division=0,
        )
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print("RF evaluation report saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
