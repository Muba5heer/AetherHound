from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]

PREDICTION_FILE = ROOT / "reports" / "latest_prediction.json"
METRICS_FILE = ROOT / "reports" / "evaluation_metrics.json"
RF_PREDICTION_FILE = ROOT / "reports" / "latest_rf_prediction.json"
RF_METRICS_FILE = ROOT / "reports" / "rf_evaluation_metrics.json"
REPORT_FILE = ROOT / "reports" / "aetherhound_report.txt"


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def main():
    print("\nAETHERHOUND REPORT GENERATOR")
    print("-" * 40)

    prediction_data = _load_json(PREDICTION_FILE)
    rf_prediction_data = _load_json(RF_PREDICTION_FILE)

    if prediction_data is None and rf_prediction_data is None:
        raise FileNotFoundError(
            "No acoustic or RF prediction files found. Run main.py first."
        )

    metrics = _load_json(METRICS_FILE) or {}
    rf_metrics = _load_json(RF_METRICS_FILE) or {}

    timestamp = (
        (prediction_data or {}).get("timestamp")
        or (rf_prediction_data or {}).get("timestamp")
    )

    lines = [
        "=" * 55,
        "          AETHERHOUND DETECTION REPORT",
        "=" * 55,
        f"\nAnalysis Date: {timestamp}",
    ]

    if prediction_data:
        lines.extend(["\nACOUSTIC DETECTION RESULTS", "-" * 55])
        overall = prediction_data.get("overall")
        if overall:
            lines.append(f"Overall Verdict: {overall['prediction']}")
            lines.append(
                f"Peak Anomaly Score: {overall['max_anomaly_score']}% "
                f"({overall['anomalous_windows']}/{overall['total_windows']} windows flagged)"
            )
        for result in prediction_data["results"]:
            if "window_start_sec" in result and "window_end_sec" in result:
                lines.append(
                    f"  Window {result['recording_number']} "
                    f"({result['window_start_sec']:.1f}s-{result['window_end_sec']:.1f}s): "
                    f"{result['prediction']} ({result['anomaly_score']}%)"
                )
            else:
                lines.append(f"\nRecording: {result['recording_number']}")
                lines.append(f"Result: {result['prediction']}")
                lines.append(f"Anomaly Score: {result['anomaly_score']}%")

    if metrics:
        lines.extend(["\nACOUSTIC MODEL EVALUATION", "-" * 55])
        lines.append(f"Accuracy: {metrics['accuracy'] * 100:.2f}%")
        lines.append(f"Precision: {metrics['precision']:.3f}")
        lines.append(f"Recall: {metrics['recall']:.3f}")
        lines.append(f"F1 Score: {metrics['f1_score']:.3f}")

        holdout = metrics.get("real_normal_holdout")
        if holdout:
            lines.extend(["\nREAL NORMAL HOLDOUT VALIDATION", "-" * 55])
            lines.append(f"Holdout Samples: {holdout['samples']}")
            lines.append(f"Holdout Accuracy: {holdout['accuracy'] * 100:.2f}%")
            lines.append(
                f"False Positives: {holdout['false_positives']}/{holdout['samples']}"
            )
            lines.append(f"Anomaly Scores (%): {holdout['anomaly_scores']}")

    if rf_prediction_data:
        lines.extend(["\nRF DETECTION RESULTS", "-" * 55])
        rf_overall = rf_prediction_data.get("overall")
        if rf_overall:
            lines.append(f"Overall RF Verdict: {rf_overall['prediction']}")
            lines.append(
                f"Peak RF Anomaly Score: {rf_overall['max_anomaly_score']}% "
                f"({rf_overall['anomalous_windows']}/{rf_overall['total_windows']} windows flagged)"
            )
        for result in rf_prediction_data["results"]:
            lines.append(
                f"  RF Window {result['window_number']} "
                f"({result['window_start_sec']:.2f}s-{result['window_end_sec']:.2f}s): "
                f"{result['prediction']} ({result['anomaly_score']}%)"
            )

    if rf_metrics:
        lines.extend(["\nRF MODEL EVALUATION", "-" * 55])
        lines.append(f"Accuracy: {rf_metrics['accuracy'] * 100:.2f}%")
        lines.append(f"Precision: {rf_metrics['precision']:.3f}")
        lines.append(f"Recall: {rf_metrics['recall']:.3f}")
        lines.append(f"F1 Score: {rf_metrics['f1_score']:.3f}")

    lines.extend(
        [
            "\nIMPORTANT LIMITATION",
            "-" * 55,
            "Model predictions do not confirm a real covert channel.",
            "Real-world validation using independent recordings and RF captures is required.",
            "\n" + "=" * 55,
            "             END OF REPORT",
            "=" * 55,
        ]
    )

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")

    print("\nReport generated successfully!")
    print("Saved at:", REPORT_FILE)


if __name__ == "__main__":
    main()
