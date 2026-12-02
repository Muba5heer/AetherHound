import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sounddevice as sd
from scipy.io.wavfile import write

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audio.audio_features import extract_features_from_file
from audio.audio_preprocessing import DEFAULT_SAMPLE_RATE
from models.ml_utils import align_features_to_model

MODEL_FILE = ROOT / "models" / "anomaly_model.pkl"
TEST_FOLDER = ROOT / "data" / "raw" / "test_recordings"
ANOMALY_FILE = ROOT / "data" / "raw" / "simulated" / "anomalous" / "sample_0.wav"
CSV_REPORT = ROOT / "reports" / "test_results.csv"
JSON_REPORT = ROOT / "reports" / "test_results.json"

SAMPLE_RATE = DEFAULT_SAMPLE_RATE
DURATION = 5

TEST_FOLDER.mkdir(parents=True, exist_ok=True)
(ROOT / "reports").mkdir(parents=True, exist_ok=True)


def record_audio(filename: str, test_name: str) -> Path:
    input(f"\nPrepare for {test_name}. Press Enter to start recording...")
    print(f"Recording {test_name} for {DURATION} seconds...")

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
    )
    sd.wait()

    audio = audio.flatten()
    audio_int16 = (np.clip(audio, -1, 1) * 32767).astype(np.int16)

    file_path = TEST_FOLDER / filename
    write(str(file_path), SAMPLE_RATE, audio_int16)
    print("Recording saved:", file_path)
    return file_path


def main():
    parser = argparse.ArgumentParser(
        description="Test trained AetherHound model on room and simulated recordings."
    )
    parser.add_argument(
        "--no-record",
        action="store_true",
        help="Use existing normal_room.wav and quiet_room.wav without mic recording.",
    )
    args = parser.parse_args()

    print("\nAETHERHOUND MODEL TESTING")
    print("=" * 50)

    if not MODEL_FILE.exists():
        raise FileNotFoundError("Trained model not found! Train the model first.")

    bundle = joblib.load(MODEL_FILE)
    model = bundle["model"]
    expected_columns = bundle["feature_columns"]

    if args.no_record:
        normal_file = TEST_FOLDER / "normal_room.wav"
        quiet_file = TEST_FOLDER / "quiet_room.wav"
        for f in (normal_file, quiet_file):
            if not f.exists():
                raise FileNotFoundError(
                    f"Existing test recording not found: {f}. Run without --no-record first."
                )
    else:
        normal_file = record_audio("normal_room.wav", "Normal room audio")
        quiet_file = record_audio("quiet_room.wav", "Quiet room audio")

    if not ANOMALY_FILE.exists():
        raise FileNotFoundError(
            "Simulated anomaly sample not found. Run python audio/dataset_generation.py first."
        )

    print("\nUsing simulated anomaly sample:", ANOMALY_FILE)

    test_cases = [
        ("Normal Room", normal_file),
        ("Quiet Room", quiet_file),
        ("Simulated Anomaly", ANOMALY_FILE),
    ]

    results = []
    anomaly_index = list(model.classes_).index(1)

    for test_name, audio_file in test_cases:
        print(f"\nTesting: {test_name}")
        features = extract_features_from_file(audio_file, apply_bandpass=True)
        X = align_features_to_model(pd.DataFrame([features]), expected_columns)

        prediction = model.predict(X)[0]
        probabilities = model.predict_proba(X)
        score = float(probabilities[0][anomaly_index] * 100)
        result = "NORMAL AUDIO" if prediction == 0 else "POTENTIAL ANOMALY DETECTED"

        print("Result:", result)
        print(f"Anomaly model score: {score:.2f}%")
        print("-" * 40)

        results.append(
            {
                "test_name": test_name,
                "audio_file": str(audio_file.relative_to(ROOT)),
                "prediction": result,
                "anomaly_score": round(score, 2),
            }
        )

    results_df = pd.DataFrame(results)
    results_df.to_csv(CSV_REPORT, index=False)

    report = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "results": results,
    }
    with open(JSON_REPORT, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print("AETHERHOUND TEST RESULTS")
    print("=" * 65)
    print(results_df.to_string(index=False))
    print("\nTesting completed successfully!")
    print("\nCSV report saved at:", CSV_REPORT)
    print("JSON report saved at:", JSON_REPORT)


if __name__ == "__main__":
    main()
