import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audio.audio_features import (
    FEATURE_COLUMNS,
    extract_audio_features,
    extract_windowed_features,
)
from audio.audio_preprocessing import (
    DEFAULT_SAMPLE_RATE,
    filter_noise,
    normalize_audio,
    preprocess_audio,
)
from models.collect_normal_audio import _next_sample_index
from models.ml_utils import align_features_to_model
from rf.rf_dataset_generation import generate_anomaly_rf, generate_normal_rf
from rf.rf_features import (
    RF_FEATURE_COLUMNS,
    extract_rf_features,
    extract_rf_windowed_features,
)
from rf.rf_preprocessing import RF_SAMPLE_RATE, preprocess_rf_signal


class TestAetherHoundPipeline(unittest.TestCase):
    def test_normalize_int16_stereo_to_mono_float32(self):
        stereo = np.array([[16384, -16384], [32767, 32767]], dtype=np.int16)
        mono = normalize_audio(stereo)
        self.assertEqual(mono.ndim, 1)
        self.assertEqual(mono.dtype, np.float32)
        self.assertAlmostEqual(float(mono[0]), 0.0, places=4)
        self.assertAlmostEqual(float(mono[1]), 1.0, places=4)

    def test_filter_noise_rejects_low_sample_rate(self):
        audio = np.zeros(1024, dtype=np.float32)
        with self.assertRaises(ValueError):
            filter_noise(audio, sample_rate=16000)

    def test_extract_features_has_expected_columns_and_ultrasonic_response(self):
        sr = DEFAULT_SAMPLE_RATE
        t = np.arange(sr * 2) / sr
        low_tone = 0.02 * np.sin(2 * np.pi * 400.0 * t)
        us_tone = 0.02 * np.sin(2 * np.pi * 19000.0 * t)

        low_feats = extract_audio_features(
            preprocess_audio(low_tone, sr, apply_bandpass=True), sr
        )
        us_feats = extract_audio_features(
            preprocess_audio(us_tone, sr, apply_bandpass=True), sr
        )

        self.assertEqual(list(low_feats.keys()), FEATURE_COLUMNS)
        self.assertGreater(us_feats["Ultrasonic_Ratio"], 0.8)
        self.assertLess(low_feats["Ultrasonic_Ratio"], 0.05)

    def test_windowed_acoustic_extraction_catches_short_burst(self):
        sr = DEFAULT_SAMPLE_RATE
        rng = np.random.default_rng(11)
        t_total = np.arange(sr * 6) / sr
        clip = 0.002 * rng.standard_normal(len(t_total))
        # Inject a 1.5s covert ultrasonic burst in the middle (2.0s - 3.5s)
        s0, s1 = int(2.0 * sr), int(3.5 * sr)
        t_burst = np.arange(s1 - s0) / sr
        clip[s0:s1] += 0.04 * np.sin(2 * np.pi * 19000.0 * t_burst)

        processed = preprocess_audio(clip, sr, apply_bandpass=True)
        windows = extract_windowed_features(processed, sr, window_sec=2.0, hop_sec=1.0)
        self.assertEqual(len(windows), 5)

        bundle = joblib.load(ROOT / "models" / "anomaly_model.pkl")
        X = align_features_to_model(pd.DataFrame(windows), bundle["feature_columns"])
        preds = list(bundle["model"].predict(X))
        self.assertEqual(preds[0], 0)
        self.assertIn(1, preds)

    def test_align_features_maps_legacy_names_and_errors_on_missing(self):
        row = {col: 0.0 for col in FEATURE_COLUMNS}
        row["Zero_Crossing_Rate"] = row.pop("ZCR")
        row["Spectral_Centroid"] = row.pop("Centroid")
        row["Spectral_Bandwidth"] = row.pop("Bandwidth")
        row["Spectral_Rolloff"] = row.pop("Rolloff")

        aligned = align_features_to_model(pd.DataFrame([row]), FEATURE_COLUMNS)
        self.assertEqual(list(aligned.columns), FEATURE_COLUMNS)

        bad_df = aligned.drop(columns=["MFCC_13"])
        with self.assertRaises(ValueError):
            align_features_to_model(bad_df, FEATURE_COLUMNS)

    def test_next_sample_index_increments_safely(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir)
            self.assertEqual(_next_sample_index(folder), 1)
            (folder / "normal_1.wav").write_bytes(b"")
            (folder / "normal_10.wav").write_bytes(b"")
            (folder / "ignore_me.wav").write_bytes(b"")
            self.assertEqual(_next_sample_index(folder), 11)

    def test_trained_acoustic_model_detects_covert_modes_and_passes_benign_hum(self):
        model_path = ROOT / "models" / "anomaly_model.pkl"
        self.assertTrue(model_path.exists(), "models/anomaly_model.pkl is missing")

        bundle = joblib.load(model_path)
        model = bundle["model"]
        expected_cols = bundle["feature_columns"]

        sr = DEFAULT_SAMPLE_RATE
        t = np.arange(sr * 5) / sr
        rng = np.random.default_rng(123)

        benign = 0.01 * np.sin(2 * np.pi * 120.0 * t) + 0.003 * rng.standard_normal(
            len(t)
        )
        pulsed = (
            0.03 * np.sin(2 * np.pi * 2500.0 * t) * (np.sin(2 * np.pi * 10.0 * t) > 0)
            + 0.005 * rng.standard_normal(len(t))
        )
        ultrasonic = (
            0.025 * np.sin(2 * np.pi * 19000.0 * t) * (np.sin(2 * np.pi * 6.0 * t) > 0)
            + 0.005 * rng.standard_normal(len(t))
        )

        rows = [
            extract_audio_features(preprocess_audio(sig, sr, apply_bandpass=True), sr)
            for sig in (benign, pulsed, ultrasonic)
        ]
        X = align_features_to_model(pd.DataFrame(rows), expected_cols)
        preds = list(model.predict(X))
        self.assertEqual(preds, [0, 1, 1])

    def test_rf_preprocessing_features_and_trained_model(self):
        dc_shifted = np.ones(1024, dtype=np.complex64) * (2.0 + 3.0j)
        centered = preprocess_rf_signal(dc_shifted)
        self.assertAlmostEqual(float(np.abs(np.mean(centered))), 0.0, places=5)

        rng = np.random.default_rng(99)
        normal_sig = generate_normal_rf(rng)
        ook_sig = generate_anomaly_rf(0, rng)
        fsk_sig = generate_anomaly_rf(1, rng)
        bpsk_sig = generate_anomaly_rf(2, rng)

        feats = extract_rf_features(normal_sig, sample_rate=RF_SAMPLE_RATE)
        self.assertEqual(list(feats.keys()), RF_FEATURE_COLUMNS)

        win_rows = extract_rf_windowed_features(bpsk_sig, sample_rate=RF_SAMPLE_RATE)
        self.assertGreaterEqual(len(win_rows), 3)

        rf_model_path = ROOT / "models" / "rf_anomaly_model.pkl"
        self.assertTrue(rf_model_path.exists(), "models/rf_anomaly_model.pkl is missing")
        bundle = joblib.load(rf_model_path)

        rows = [
            extract_rf_features(sig, sample_rate=RF_SAMPLE_RATE)
            for sig in (normal_sig, ook_sig, fsk_sig, bpsk_sig)
        ]
        X = align_features_to_model(pd.DataFrame(rows), bundle["feature_columns"])
        preds = list(bundle["model"].predict(X))
        self.assertEqual(preds, [0, 1, 1, 1])

    def test_main_offline_end_to_end(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "main.py"), "--offline"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertTrue((ROOT / "reports" / "latest_prediction.json").exists())
        self.assertTrue((ROOT / "reports" / "latest_rf_prediction.json").exists())
        self.assertTrue((ROOT / "reports" / "aetherhound_report.txt").exists())
        self.assertTrue((ROOT / "data" / "processed" / "spectrogram.png").exists())


if __name__ == "__main__":
    unittest.main()
