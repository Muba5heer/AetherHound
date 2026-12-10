#!/usr/bin/env python3
"""
main.py - Unified Entry Point & Orchestrator for AetherHound.

Commands:
  demo             (Default) Launch the live detector dashboard and automatically
                   trigger mock covert exfiltration in the background (1 terminal).
  detect           Launch the 30+ FPS AetherHound detector & dashboard
                   (auto-records baseline and trains model if not yet present).
  setup            Record baseline noise (data/baseline.npy) and train the
                   PyTorch autoencoder (models/aetherhound_ae.pth).
  record-baseline  Record baseline noise frames only.
  train            Train the autoencoder from data/baseline.npy only.
  capture          Capture raw SDR IQ or ultrasonic WAV samples.
  malware          Run the mock covert transmitter simulator (IPC or hardware mode).
"""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

from aetherhound import hardware_capture, mock_malware
from aetherhound.autoencoder import (
    DEFAULT_BASELINE_PATH,
    DEFAULT_CONSECUTIVE_K,
    DEFAULT_MODEL_PATH,
    record_baseline,
    train_autoencoder,
)
from aetherhound.cli_dashboard import DEFAULT_LOG_PATH, run_dashboard
from aetherhound.dsp_pipeline import DEFAULT_IPC_ENDPOINT


def _add_dashboard_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--endpoint", default=DEFAULT_IPC_ENDPOINT)
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--baseline-path", default=str(DEFAULT_BASELINE_PATH))
    parser.add_argument("--log-path", default=str(DEFAULT_LOG_PATH))
    parser.add_argument("--k", type=int, default=DEFAULT_CONSECUTIVE_K)
    parser.add_argument("--fps", type=float, default=34.0)
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--no-bell", action="store_true")
    parser.add_argument("--rack-id", default="RACK-01")
    parser.add_argument("--buzzer-pin", type=int, default=None)
    parser.add_argument(
        "--no-auto-setup",
        action="store_true",
        help="Fail instead of auto-recording/training when model checkpoint is missing.",
    )


def _ensure_model_ready(args: argparse.Namespace) -> bool:
    model_path = Path(args.model_path)
    baseline_path = Path(args.baseline_path)
    if model_path.exists():
        return True
    if args.no_auto_setup:
        print(
            f"[error] Model missing at {model_path}. Run 'python main.py setup' first.",
            file=sys.stderr,
        )
        return False
    print("[main] No trained model found. Running automatic baseline calibration & training...")
    if not baseline_path.exists():
        record_baseline(
            output_path=baseline_path,
            num_frames=1500,
            source_mode="sim",
            ipc_endpoint=args.endpoint,
        )
    train_autoencoder(
        baseline_path=baseline_path,
        model_path=model_path,
        epochs=35,
    )
    return True


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aetherhound",
        description="AetherHound - Air-Gapped RF & Acoustic Covert Channel Detector",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # demo (automatic 1-terminal end-to-end showcase)
    p_demo = sub.add_parser(
        "demo",
        help="Run detector dashboard + automatic background covert malware transmission.",
    )
    _add_dashboard_args(p_demo)
    p_demo.add_argument("--message", default="AETHER EXFIL")
    p_demo.add_argument(
        "--delay",
        type=float,
        default=2.5,
        help="Seconds of normal baseline before covert transmission starts (default: 2.5).",
    )
    p_demo.add_argument("--carrier-freq", type=float, default=19_500.0)
    p_demo.add_argument("--amplitude", type=float, default=0.35)
    p_demo.add_argument("--noise-std", type=float, default=0.05)

    # detect
    p_det = sub.add_parser(
        "detect",
        help="Start the live GNU Radio + PyTorch detector and Rich dashboard.",
    )
    p_det.add_argument(
        "--source",
        choices=("auto", "ipc", "sim", "rtlsdr", "hackrf", "pyaudio"),
        default="auto",
        help="Signal source mode (default: auto).",
    )
    _add_dashboard_args(p_det)

    # setup
    p_setup = sub.add_parser(
        "setup",
        help="Record baseline noise and train the PyTorch autoencoder.",
    )
    p_setup.add_argument("--frames", type=int, default=1500)
    p_setup.add_argument("--epochs", type=int, default=35)
    p_setup.add_argument(
        "--source",
        choices=("sim", "ipc", "auto", "rtlsdr", "hackrf", "pyaudio"),
        default="sim",
    )
    p_setup.add_argument("--endpoint", default=DEFAULT_IPC_ENDPOINT)
    p_setup.add_argument("--baseline-path", default=str(DEFAULT_BASELINE_PATH))
    p_setup.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    p_setup.add_argument("--sigma-mult", type=float, default=3.0)

    # record-baseline
    p_rec = sub.add_parser("record-baseline", help="Record baseline frames to data/baseline.npy.")
    p_rec.add_argument("--frames", type=int, default=1500)
    p_rec.add_argument(
        "--source",
        choices=("sim", "ipc", "auto", "rtlsdr", "hackrf", "pyaudio"),
        default="sim",
    )
    p_rec.add_argument("--endpoint", default=DEFAULT_IPC_ENDPOINT)
    p_rec.add_argument("--baseline-path", default=str(DEFAULT_BASELINE_PATH))

    # train
    p_trn = sub.add_parser("train", help="Train autoencoder on data/baseline.npy.")
    p_trn.add_argument("--epochs", type=int, default=35)
    p_trn.add_argument("--baseline-path", default=str(DEFAULT_BASELINE_PATH))
    p_trn.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    p_trn.add_argument("--sigma-mult", type=float, default=3.0)

    # capture
    p_cap = sub.add_parser(
        "capture",
        help="Capture raw SDR IQ or ultrasonic WAV samples via hardware_capture.py.",
    )
    p_cap.add_argument("--list-devices", action="store_true")
    p_cap.add_argument("--mode", choices=("audio", "rtlsdr", "hackrf"), default="audio")
    p_cap.add_argument("--duration", type=float, default=5.0)
    p_cap.add_argument("--sample-rate", type=float, default=48_000.0)
    p_cap.add_argument("--center-freq", type=float, default=100_000_000.0)
    p_cap.add_argument("--gain", type=float, default=30.0)
    p_cap.add_argument("--output", default=None)

    # malware
    p_mal = sub.add_parser(
        "malware",
        help="Run mock_malware.py covert transmitter simulator.",
    )
    p_mal.add_argument("--mode", choices=("hardware", "ipc"), default="ipc")
    p_mal.add_argument("--message", default="AETHER EXFIL")
    p_mal.add_argument("--endpoint", default=DEFAULT_IPC_ENDPOINT)
    p_mal.add_argument("--carrier-freq", type=float, default=19_500.0)
    p_mal.add_argument("--amplitude", type=float, default=0.35)
    p_mal.add_argument("--noise-std", type=float, default=0.05)
    p_mal.add_argument("--once", action="store_true")
    p_mal.add_argument("--noise-only", action="store_true")

    return parser


def _run_auto_demo(args: argparse.Namespace) -> int:
    if not _ensure_model_ready(args):
        return 1

    stop_demo = threading.Event()

    def _delayed_tx() -> None:
        if stop_demo.wait(timeout=max(0.0, float(args.delay))):
            return
        try:
            mock_malware.run_ipc_mode(
                message=args.message,
                stop_event=stop_demo,
                endpoint=args.endpoint,
                carrier_freq=args.carrier_freq,
                amplitude=args.amplitude,
                noise_std=args.noise_std,
                quiet=True,
            )
        except Exception:
            pass

    tx_thread = threading.Thread(target=_delayed_tx, daemon=True)
    tx_thread.start()
    try:
        return run_dashboard(
            model_path=args.model_path,
            log_path=args.log_path,
            source_mode="auto",
            ipc_endpoint=args.endpoint,
            consecutive_k=args.k,
            target_fps=args.fps,
            duration=args.duration,
            enable_bell=not args.no_bell,
            rack_id=args.rack_id,
            buzzer_pin=args.buzzer_pin,
        )
    finally:
        stop_demo.set()
        tx_thread.join(timeout=2.0)


def main(argv: list[str] | None = None) -> int:
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    if not effective_argv:
        effective_argv = ["demo"]

    parser = build_arg_parser()
    args = parser.parse_args(effective_argv)

    if args.command == "demo":
        return _run_auto_demo(args)

    if args.command == "setup":
        record_baseline(
            output_path=args.baseline_path,
            num_frames=args.frames,
            source_mode=args.source,
            ipc_endpoint=args.endpoint,
        )
        train_autoencoder(
            baseline_path=args.baseline_path,
            model_path=args.model_path,
            epochs=args.epochs,
            sigma_mult=args.sigma_mult,
        )
        return 0

    if args.command == "record-baseline":
        record_baseline(
            output_path=args.baseline_path,
            num_frames=args.frames,
            source_mode=args.source,
            ipc_endpoint=args.endpoint,
        )
        return 0

    if args.command == "train":
        train_autoencoder(
            baseline_path=args.baseline_path,
            model_path=args.model_path,
            epochs=args.epochs,
            sigma_mult=args.sigma_mult,
        )
        return 0

    if args.command == "capture":
        cap_argv = [
            "--mode",
            args.mode,
            "--duration",
            str(args.duration),
            "--sample-rate",
            str(args.sample_rate),
            "--center-freq",
            str(args.center_freq),
            "--gain",
            str(args.gain),
        ]
        if args.list_devices:
            cap_argv.append("--list-devices")
        if args.output:
            cap_argv.extend(["--output", args.output])
        return hardware_capture.main(cap_argv)

    if args.command == "detect":
        if not _ensure_model_ready(args):
            return 1
        return run_dashboard(
            model_path=args.model_path,
            log_path=args.log_path,
            source_mode=args.source,
            ipc_endpoint=args.endpoint,
            consecutive_k=args.k,
            target_fps=args.fps,
            duration=args.duration,
            enable_bell=not args.no_bell,
            rack_id=args.rack_id,
            buzzer_pin=args.buzzer_pin,
        )

    if args.command == "malware":
        fwd_argv = [
            "--mode",
            args.mode,
            "--message",
            args.message,
            "--endpoint",
            args.endpoint,
            "--carrier-freq",
            str(args.carrier_freq),
            "--amplitude",
            str(args.amplitude),
            "--noise-std",
            str(args.noise_std),
        ]
        if args.once:
            fwd_argv.append("--once")
        if args.noise_only:
            fwd_argv.append("--noise-only")
        return mock_malware.main(fwd_argv)

    return 1


if __name__ == "__main__":
    sys.exit(main())
