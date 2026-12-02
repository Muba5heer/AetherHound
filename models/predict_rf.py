import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.ml_utils import align_features_to_model
from rf.rf_features import extract_rf_windowed_features
from rf.rf_preprocessing import RF_SAMPLE_RATE, load_rf_capture

MODEL_PATH = ROOT / "models" / "rf_anomaly_model.pkl"
DEFAULT_RF_PATH = ROOT / "data" / "raw" / "rf" / "sample_rf.npy"
FEATURES_CSV = ROOT / "data" / "processed" / "rf_features.csv"
OUTPUT_FILE = ROOT / "reports" / "latest_rf_prediction.json"


def main():
    parser = argparse.ArgumentParser(description="Run RF covert-channel anomaly prediction.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_RF_PATH,
        help="Path to RF capture (.npy or .csv).",
    )
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError("RF model not found. Run models/train_rf_model.py first.")

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    expected_columns = bundle["feature_columns"]

    signal = load_rf_capture(args.input)
    rows = extract_rf_windowed_features(signal, sample_rate=RF_SAMPLE_RATE)
    df = pd.DataFrame(rows)

    FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURES_CSV, index=False)

    X = align_features_to_model(df, expected_columns)
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    anomaly_idx = list(model.classes_).index(1)

    print("\nAETHERHOUND RF ANALYSIS")
    print("--------------------------")

    results = []
    for i, pred in enumerate(predictions):
        label = "NORMAL RF" if pred == 0 else "POTENTIAL RF ANOMALY DETECTED"
        score = float(probabilities[i][anomaly_idx] * 100)
        start_s = float(df.iloc[i]["Window_Start_Sec"])
        end_s = float(df.iloc[i]["Window_End_Sec"])
        print(f"Window {i + 1} ({start_s:.2f}s - {end_s:.2f}s): {label} ({score:.2f}%)")
        results.append(
            {
                "window_number": i + 1,
                "window_start_sec": start_s,
                "window_end_sec": end_s,
                "prediction": label,
                "anomaly_score": round(score, 2),
            }
        )

    anomalous_count = sum(1 for r in results if r["prediction"] != "NORMAL RF")
    max_score = max((r["anomaly_score"] for r in results), default=0.0)
    overall = "POTENTIAL RF ANOMALY DETECTED" if anomalous_count > 0 else "NORMAL RF"

    print("--------------------------")
    print(
        f"Overall RF Verdict: {overall} "
        f"(max window score: {max_score:.2f}%, anomalous windows: {anomalous_count}/{len(results)})"
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "input_file": str(args.input),
        "overall": {
            "prediction": overall,
            "max_anomaly_score": max_score,
            "anomalous_windows": anomalous_count,
            "total_windows": len(results),
        },
        "results": results,
    }
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)

    print("RF prediction results saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
