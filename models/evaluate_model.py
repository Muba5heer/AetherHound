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

MODEL_FILE = ROOT / "models" / "anomaly_model.pkl"
TEST_FILE = ROOT / "data" / "processed" / "test_dataset.csv"
HOLDOUT_FILE = ROOT / "data" / "processed" / "real_normal_holdout.csv"
OUTPUT_FILE = ROOT / "reports" / "evaluation_metrics.json"


def evaluate_real_holdout(model, columns: list[str]) -> dict | None:
    """Evaluate the trained model against independent real normal recordings."""
    if not HOLDOUT_FILE.exists():
        print("\nReal normal holdout file not found; skipping holdout evaluation.")
        return None

    holdout_df = pd.read_csv(HOLDOUT_FILE)
    if "label" not in holdout_df.columns:
        raise ValueError("Label column is missing from real_normal_holdout.csv.")

    X_hold = align_features_to_model(holdout_df, columns)
    y_hold = holdout_df["label"].astype(int)

    preds = model.predict(X_hold)
    probs = model.predict_proba(X_hold)
    anomaly_idx = list(model.classes_).index(1)

    holdout_acc = float(accuracy_score(y_hold, preds))
    false_positives = int(((preds == 1) & (y_hold == 0)).sum())
    scores = [round(float(p[anomaly_idx] * 100), 2) for p in probs]

    print("\nREAL NORMAL HOLDOUT EVALUATION")
    print("-" * 40)
    print(f"Samples: {len(holdout_df)}")
    print(f"Holdout Accuracy: {holdout_acc * 100:.2f}%")
    print(f"False Positives: {false_positives}/{len(holdout_df)}")
    for idx, (pred, score) in enumerate(zip(preds, scores), start=1):
        label_str = "NORMAL AUDIO" if pred == 0 else "POTENTIAL ANOMALY DETECTED"
        print(f"  Holdout sample {idx}: {label_str} (anomaly score: {score:.2f}%)")

    return {
        "samples": int(len(holdout_df)),
        "accuracy": holdout_acc,
        "false_positives": false_positives,
        "anomaly_scores": scores,
    }


def main():
    print("\nAETHERHOUND MODEL EVALUATION")
    print("-" * 40)

    if not MODEL_FILE.exists():
        raise FileNotFoundError("Model not found. Train the model first.")
    if not TEST_FILE.exists():
        raise FileNotFoundError("Test dataset not found. Run train_model.py first.")

    bundle = joblib.load(MODEL_FILE)
    model = bundle["model"]
    columns = bundle["feature_columns"]

    df = pd.read_csv(TEST_FILE)
    print("\nTest dataset shape:", df.shape)

    if "label" not in df.columns:
        raise ValueError("Label column is missing from test dataset.")

    X_test = align_features_to_model(df, columns)
    y_test = df["label"].astype(int)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    print("\nMODEL EVALUATION RESULTS")
    print("-" * 40)
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1 Score:", round(f1, 3))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))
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

    holdout_summary = evaluate_real_holdout(model, columns)

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
    }
    if holdout_summary is not None:
        metrics["real_normal_holdout"] = holdout_summary

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nEvaluation completed successfully!")
    print("Report saved at:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
