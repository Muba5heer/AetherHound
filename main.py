import argparse
import subprocess
import sys
from pathlib import Path

from audio.audio_sensor import check_microphone, save_audio, start_recording

ROOT = Path(__file__).resolve().parent
DEFAULT_AUDIO = ROOT / "data" / "raw" / "sample_audio.wav"
DEFAULT_RF = ROOT / "data" / "raw" / "rf" / "sample_rf.npy"


def _run_step(cmd: list[str], step_name: str) -> bool:
    result = subprocess.run(cmd, cwd=str(ROOT))
    if result.returncode != 0:
        print(f"{step_name} failed (exit code {result.returncode}).")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(
        description="AetherHound Acoustic & RF Covert Channel Detection"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Analyze existing sample_audio.wav and sample_rf.npy without mic input.",
    )
    parser.add_argument(
        "--audio-file",
        type=Path,
        default=None,
        help="Analyze a specific WAV file instead of recording from the microphone.",
    )
    parser.add_argument(
        "--rf-file",
        type=Path,
        default=None,
        help="Analyze a specific RF capture (.npy or .csv).",
    )
    parser.add_argument(
        "--skip-audio",
        action="store_true",
        help="Skip the acoustic detection pipeline.",
    )
    parser.add_argument(
        "--skip-rf",
        action="store_true",
        help="Skip the RF detection pipeline.",
    )
    args = parser.parse_args()

    print("=" * 55)
    print("             AETHERHOUND DETECTOR")
    print("      Acoustic & RF Covert Channel Detection")
    print("=" * 55)
    print("\nSystem initialized successfully!")

    if not args.skip_audio:
        audio_input = args.audio_file or (DEFAULT_AUDIO if args.offline else None)
        if audio_input is None:
            print("\n[1] Checking microphone...")
            if not check_microphone():
                print("Microphone not available. Exiting.")
                raise SystemExit(1)

            print("\n[2] Recording audio...")
            recording = start_recording()
            if recording is None:
                print("Recording failed. Exiting.")
                raise SystemExit(1)

            print("\n[3] Saving audio...")
            save_audio(recording)
            audio_input = DEFAULT_AUDIO
        else:
            print(f"\n[1-3] Using existing audio file: {audio_input}")

        print("\n[4] Processing audio...")
        if not _run_step(
            [sys.executable, "audio/signal_processing.py", "--input", str(audio_input)],
            "Signal processing",
        ):
            raise SystemExit(1)

        print("\n[5] Extracting windowed audio features...")
        if not _run_step(
            [sys.executable, "audio/feature_extraction.py"],
            "Feature extraction",
        ):
            raise SystemExit(1)

        print("\n[6] Detecting acoustic anomalies...")
        if not _run_step([sys.executable, "models/predict.py"], "Acoustic prediction"):
            raise SystemExit(1)

    if not args.skip_rf:
        print("\n[7] Acquiring RF capture & telemetry...")
        rf_cmd = [sys.executable, "rf/rf_sensor.py"]
        rf_input = args.rf_file or DEFAULT_RF
        if args.rf_file is not None:
            rf_cmd.extend(["--file", str(args.rf_file)])
        if not _run_step(rf_cmd, "RF acquisition"):
            raise SystemExit(1)

        print("\n[8] Detecting RF anomalies...")
        if not _run_step(
            [sys.executable, "models/predict_rf.py", "--input", str(rf_input)],
            "RF prediction",
        ):
            raise SystemExit(1)

    print("\n[9] Generating unified report...")
    if not _run_step([sys.executable, "models/generate_report.py"], "Report generation"):
        raise SystemExit(1)

    if not args.skip_audio:
        print("\n[10] Generating spectrogram...")
        if not _run_step(
            [sys.executable, "audio/spectrogram.py", "--no-show"],
            "Spectrogram generation",
        ):
            raise SystemExit(1)

    print("\nAETHERHOUND ANALYSIS COMPLETED!")


if __name__ == "__main__":
    main()
