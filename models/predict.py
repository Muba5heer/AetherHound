import json
import sys
from datetime import datetime
from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from models.ml_utils import align_features_to_model

MODEL_PATH = BASE_DIR / "models" / "anomaly_model.pkl"
FEATURE_PATH = BASE_DIR / "data" / "processed" / "audio_features.csv"
REPORT_DIR = BASE_DIR / "reports"
OUTPUT_FILE = REPORT_DIR / "latest_prediction.json"


def main():
    saved_data = joblib.load(MODEL_PATH)
    model = saved_data["model"]
    expected_columns = saved_data["feature_columns"]

    df = pd.read_csv(FEATURE_PATH)
    X = align_features_to_model(df, expected_columns)

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    print("\nAETHERHOUND AUDIO ANALYSIS")
    print("--------------------------")

    anomaly_index = list(model.classes_).index(1)
    results = []

    for i, prediction in enumerate(predictions):
        result = "NORMAL AUDIO" if prediction == 0 else "POTENTIAL ANOMALY DETECTED"
        score = float(probabilities[i][anomaly_index] * 100)

        entry = {
            "recording_number": i + 1,
            "prediction": result,
            "anomaly_score": round(score, 2),
        }

        if "Window_Start_Sec" in df.columns and "Window_End_Sec" in df.columns:
            start_s = float(df.iloc[i]["Window_Start_Sec"])
            end_s = float(df.iloc[i]["Window_End_Sec"])
            entry["window_start_sec"] = start_s
            entry["window_end_sec"] = end_s
            print(f"Window {i + 1} ({start_s:.1f}s - {end_s:.1f}s): {result} ({score:.2f}%)")
        else:
            print(f"Result: {result}")
            print(f"Anomaly model score: {score:.2f}%")
            print("--------------------------")

        results.append(entry)

    anomalous_count = sum(1 for r in results if r["prediction"] != "NORMAL AUDIO")
    max_score = max((r["anomaly_score"] for r in results), default=0.0)
    overall_prediction = (
        "POTENTIAL ANOMALY DETECTED" if anomalous_count > 0 else "NORMAL AUDIO"
    )

    print("--------------------------")
    print(
        f"Overall Verdict: {overall_prediction} "
        f"(max window score: {max_score:.2f}%, anomalous windows: {anomalous_count}/{len(results)})"
    )
    print("Audio analysis completed!")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    prediction_data = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "overall": {
            "prediction": overall_prediction,
            "max_anomaly_score": max_score,
            "anomalous_windows": anomalous_count,
            "total_windows": len(results),
        },
        "results": results,
    }
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(prediction_data, file, indent=4)

    print("\nPrediction results saved successfully!")
    print("Saved at:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
