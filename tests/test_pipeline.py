#!/usr/bin/env python3
"""
tests/test_pipeline.py - End-to-end verification tests for AetherHound.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

# Ensure repository root is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import main as aether_main
from aetherhound import mock_malware
from aetherhound.autoencoder import AnomalyDetector, DEFAULT_MODEL_PATH
from aetherhound.cli_dashboard import ForensicLogger, run_dashboard
from aetherhound.cpp_dsp import downsample_max_2d, log_db_normalize
from aetherhound.dsp_pipeline import DSPConfig, SignalPipeline


def test_morse_schedule() -> None:
    sched = mock_malware.encode_morse_schedule("ET")
    marks = [(on, dur) for on, dur, _ in sched if on]
    assert marks == [(True, 0.2), (True, 0.6)], f"Unexpected Morse marks: {marks}"
    print("[PASS] test_morse_schedule")


def test_cpp_dsp_math() -> None:
    rng = np.random.default_rng(7)
    mag_sq = rng.uniform(1e-6, 100.0, size=(8, 256)).astype(np.float32)
    norm = log_db_normalize(mag_sq, db_min=-45.0, db_inv_span=1.0 / 80.0)
    assert norm.shape == (8, 256) and norm.dtype == np.float32
    assert float(norm.min()) >= 0.0 and float(norm.max()) <= 1.0

    # Narrowband spike at bin 232 must survive bin-wise max pooling
    norm[0, :] = 0.1
    norm[0, 232] = 0.99
    pooled = downsample_max_2d(norm, target_cols=80)
    assert pooled.shape == (8, 80)
    assert np.isclose(pooled[0].max(), 0.99, atol=1e-5)
    print("[PASS] test_cpp_dsp_math")


def test_k_consecutive_threshold_logic() -> None:
    detector = AnomalyDetector(model_path=DEFAULT_MODEL_PATH, consecutive_k=5)
    # Normal baseline frame from data/baseline.npy should not trigger alert
    baseline = np.load(REPO_ROOT / "data" / "baseline.npy")
    false_alerts = 0
    for frame in baseline[:100]:
        res = detector.evaluate(frame)
        if res.alert_active:
            false_alerts += 1
    assert false_alerts == 0, f"Unexpected false alerts on baseline: {false_alerts}"

    # Synthetic transient spike for 4 frames (< K=5) must NOT trigger alert
    detector.reset()
    spike_frame = baseline[0].copy()
    spike_frame[232] = 0.99  # +19.5 kHz bin
    for i in range(4):
        res = detector.evaluate(spike_frame)
        assert res.is_frame_anomaly, f"Frame {i} should exceed threshold"
        assert not res.alert_active, f"Alert should not trigger at K={i+1} < 5"

    # 5th consecutive anomalous frame MUST trigger alert
    res5 = detector.evaluate(spike_frame)
    assert res5.alert_active and res5.consecutive_count == 5
    assert abs(res5.peak_freq_hz - 19500.0) < 1e-3, f"Peak freq={res5.peak_freq_hz}"
    print("[PASS] test_k_consecutive_threshold_logic")


def test_ipc_end_to_end_detection_and_logging() -> None:
    endpoint = "tcp://127.0.0.1:15555"
    detector = AnomalyDetector(model_path=DEFAULT_MODEL_PATH, consecutive_k=5)

    with tempfile.TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "detections.json"
        logger = ForensicLogger(log_path=log_path)
        cfg = DSPConfig(mode="auto", ipc_endpoint=endpoint)

        with SignalPipeline(cfg) as pipe:
            # 1. Verify ambient SIM-BASELINE works immediately before IPC malware starts
            sim_tags = []
            for _ in range(15):
                item = pipe.read_frame(timeout=0.1)
                if item is not None:
                    frame, tag = item
                    sim_tags.append(tag)
                    res = detector.evaluate(frame)
                    logger.update(res, tag, rack_id="RACK-TEST")
            assert any(t == "SIM-BASELINE" for t in sim_tags), f"Expected SIM-BASELINE, got {sim_tags}"

            # 2. Launch mock_malware in IPC noise-only mode -> should switch to ZMQ-IPC with 0 alerts
            stop_noise = threading.Event()
            noise_thread = threading.Thread(
                target=mock_malware.run_ipc_mode,
                kwargs={
                    "message": "E",
                    "stop_event": stop_noise,
                    "endpoint": endpoint,
                    "noise_only": True,
                },
                daemon=True,
            )
            noise_thread.start()
            ipc_tags = []
            noise_alerts = 0
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                item = pipe.read_frame(timeout=0.05)
                if item is not None:
                    frame, tag = item
                    if tag == "ZMQ-IPC":
                        ipc_tags.append(tag)
                        res = detector.evaluate(frame)
                        if res.alert_active:
                            noise_alerts += 1
            stop_noise.set()
            noise_thread.join(timeout=2.0)
            assert len(ipc_tags) >= 5, f"Expected ZMQ-IPC noise frames, got {len(ipc_tags)}"
            assert noise_alerts == 0, f"Unexpected alerts during noise-only IPC: {noise_alerts}"

            #Wait briefly for fallback holdoff
            time.sleep(0.25)

            # 3. Launch mock_malware in IPC Morse mode ("T" = single 0.6s dash at 19.5 kHz)
            stop_tx = threading.Event()
            tx_thread = threading.Thread(
                target=mock_malware.run_ipc_mode,
                kwargs={
                    "message": "T",
                    "stop_event": stop_tx,
                    "endpoint": endpoint,
                    "once": True,
                },
                daemon=True,
            )
            tx_thread.start()

            alert_seen = False
            peak_freqs = []
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                item = pipe.read_frame(timeout=0.05)
                if item is not None:
                    frame, tag = item
                    res = detector.evaluate(frame)
                    logger.update(res, tag, rack_id="RACK-TEST")
                    if res.alert_active:
                        alert_seen = True
                        peak_freqs.append(res.peak_freq_hz)
                if not tx_thread.is_alive() and len(logger.events) > 0:
                    break
            stop_tx.set()
            tx_thread.join(timeout=2.0)

        logger.close()
        assert alert_seen, "Covert 19.5 kHz Morse pulse was not detected!"
        assert any(abs(f - 19500.0) < 250.0 for f in peak_freqs), (
            f"Expected peak near 19500 Hz, got {peak_freqs[:5]}"
        )
        assert log_path.exists(), "Forensic log file was not created"
        events = json.loads(log_path.read_text(encoding="utf-8"))
        assert len(events) >= 1, f"Expected >= 1 logged event, got {events}"
        ev = events[0]
        for key in (
            "timestamp",
            "peak_bin",
            "peak_freq_hz",
            "reconstruction_error",
            "duration_sec",
            "rack_id",
        ):
            assert key in ev, f"Missing key {key} in {ev}"
        assert ev["rack_id"] == "RACK-TEST"
        print(
            f"[PASS] test_ipc_end_to_end_detection_and_logging "
            f"(events={len(events)}, peak={ev['peak_freq_hz']} Hz, err={ev['reconstruction_error']})"
        )


def test_dashboard_smoke() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        rc = run_dashboard(
            model_path=REPO_ROOT / "models" / "aetherhound_ae.pth",
            log_path=Path(tmpdir) / "detections.json",
            source_mode="sim",
            duration=2.0,
            target_fps=35.0,
            enable_bell=False,
        )
        assert rc == 0
    print("[PASS] test_dashboard_smoke")


def test_auto_demo_mode() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "demo_detections.json"
        rc = aether_main.main(
            [
                "demo",
                "--endpoint",
                "tcp://127.0.0.1:15556",
                "--log-path",
                str(log_path),
                "--delay",
                "0.8",
                "--duration",
                "3.5",
                "--message",
                "T",
                "--rack-id",
                "RACK-AUTO",
                "--no-bell",
            ]
        )
        assert rc == 0
        assert log_path.exists(), "Auto demo mode did not write detections log"
        events = json.loads(log_path.read_text(encoding="utf-8"))
        assert len(events) >= 1, f"Expected >= 1 auto-demo event, got {events}"
        assert events[0]["rack_id"] == "RACK-AUTO"
        assert abs(events[0]["peak_freq_hz"] - 19500.0) < 250.0
    print("[PASS] test_auto_demo_mode")


if __name__ == "__main__":
    test_morse_schedule()
    test_cpp_dsp_math()
    test_k_consecutive_threshold_logic()
    test_ipc_end_to_end_detection_and_logging()
    test_dashboard_smoke()
    test_auto_demo_mode()
    print("\nALL AETHERHOUND TESTS PASSED!")
