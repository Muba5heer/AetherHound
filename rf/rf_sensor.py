"""RF capture loader, Windows Wi-Fi telemetry check, and fallback sample acquisition."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf.rf_dataset_generation import generate_normal_rf
from rf.rf_preprocessing import RF_SAMPLE_RATE, load_rf_capture

DEFAULT_RF_FILE = ROOT / "data" / "raw" / "rf" / "sample_rf.npy"
TELEMETRY_FILE = ROOT / "reports" / "rf_wifi_telemetry.json"


def probe_wifi_telemetry() -> dict | None:
    """Query active Windows Wi-Fi interface metadata via netsh if available."""
    try:
        proc = subprocess.run(
            ["netsh", "wlan", "show", "interfaces"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None

        info = {}
        for line in proc.stdout.splitlines():
            if ":" in line:
                key, val = line.split(":", 1)
                info[key.strip()] = val.strip()
        return info or None
    except Exception:
        return None


def acquire_rf_capture(rf_file: Path | None = None, simulate: bool = False) -> Path:
    """Resolve an RF capture file or synthesize a baseline sample when no SDR is attached."""
    target = rf_file or DEFAULT_RF_FILE

    if rf_file is not None:
        # Validate loadable capture
        _ = load_rf_capture(target)
        print("Loaded RF capture:", target)
        return target

    if target.exists() and not simulate:
        print("Using existing RF capture:", target)
        return target

    rng = np.random.default_rng()
    sig = generate_normal_rf(rng)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(target), sig)
    print(f"Generated baseline RF capture ({RF_SAMPLE_RATE} Hz): {target}")
    return target


def main():
    parser = argparse.ArgumentParser(description="Acquire RF capture and Wi-Fi telemetry.")
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Optional path to an existing .npy or .csv RF capture.",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Generate a fresh baseline RF sample into data/raw/rf/sample_rf.npy.",
    )
    args = parser.parse_args()

    print("\nAETHERHOUND RF SENSOR")
    print("-" * 35)

    telemetry = probe_wifi_telemetry()
    if telemetry:
        TELEMETRY_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(TELEMETRY_FILE, "w", encoding="utf-8") as f:
            json.dump(telemetry, f, indent=4)
        print("Wi-Fi telemetry captured ->", TELEMETRY_FILE)
    else:
        print("No active Wi-Fi interface telemetry detected; proceeding with IQ/envelope capture.")

    acquire_rf_capture(rf_file=args.file, simulate=args.simulate)


if __name__ == "__main__":
    main()
