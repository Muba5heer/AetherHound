# AetherHound

**Air-Gapped RF & Acoustic Covert Channel Detector** built on **GNU Radio**, **C++17**, **PyTorch**, **ZeroMQ**, and **Rich**.

AetherHound detects covert data exfiltration where malware modulates CPU fan speeds or RAM/bus clocks to transmit Morse-code acoustic or electromagnetic pulses. It works out-of-the-box in a single-command automatic demo on any laptop, and supports physical RTL-SDR, HackRF, and ultrasonic microphone streams on edge hardware such as a Raspberry Pi.

---

## Project Structure

```text
AetherHound/
├── main.py                    # Unified CLI entrypoint (defaults to automatic demo)
├── run_demo.bat               # One-click automatic launcher (Windows)
├── run_demo.sh                # One-click automatic launcher (Linux / Raspberry Pi)
├── requirements.txt           # Core Python dependencies
├── aetherhound/               # Core detection package
│   ├── dsp_pipeline.py        # GNU Radio flowgraph (Bandpass FIR, N_FFT=256 FFT, Mag^2)
│   ├── cpp_dsp.py             # C++17 ctypes bridge with automatic NumPy fallback
│   ├── autoencoder.py         # PyTorch 1D-Conv Autoencoder & K=5 AnomalyDetector
│   ├── cli_dashboard.py       # 30+ FPS Rich terminal UI, BuzzerController & ForensicLogger
│   ├── mock_malware.py        # Covert Morse transmitter simulator (ipc & hardware modes)
│   └── hardware_capture.py    # Raw SDR IQ (rtlsdr/osmosdr) & acoustic WAV (pyaudio/gnuradio) capture
├── cpp/                       # Optional C++17 DSP acceleration library
│   ├── dsp_fast.cpp
│   ├── CMakeLists.txt
│   ├── Makefile
│   └── build.py
├── tests/                     # End-to-end verification tests
│   └── test_pipeline.py
├── deploy/                    # Headless auto-start service configuration
│   └── aetherhound.service    # systemd unit for Raspberry Pi boot auto-start
├── data/
│   ├── baseline.npy           # Recorded baseline spectrogram frames
│   ├── processed/             # Offline dataset artifacts
│   └── raw/                   # Raw SDR/audio capture folder
├── models/
│   └── aetherhound_ae.pth     # Trained PyTorch autoencoder weights & mu+3*sigma threshold
├── logs/
│   └── detections.json        # Structured forensic JSON log of confirmed covert events
├── docs/                      # Project specification screenshots
└── legacy/                    # Earlier offline WAV/RandomForest prototype scripts
```

---

## Prerequisites (Radioconda / Python)

Install `torch` and `rich` inside your **Radioconda** environment (which provides `gnuradio`, `numpy`, and `pyzmq`):

```powershell
pip install -r requirements.txt
```

> **Note:** GNU Radio cannot be installed with `pip` alone on standard Python. Install [Radioconda](https://github.com/ryanvolz/radioconda) (or `conda install -c conda-forge gnuradio`) first, then run the commands below using your Radioconda Python (e.g. `%USERPROFILE%\radioconda\python.exe` on Windows, or `python` inside a Radioconda Prompt).

### Optional: Build the C++17 DSP Library

If `g++`, `clang++`, or MSVC `cl` is available on `PATH`, compile the shared library for native C++ matrix math (`cpp_dsp.py` automatically falls back to vectorized NumPy if uncompiled):

```powershell
python cpp/build.py
# or on Linux / Raspberry Pi:
make -C cpp
```

---

## Running AetherHound

### 1. Automatic One-Command / One-Click Demo (Recommended)

Runs baseline calibration/training automatically if the model is missing, starts the 30+ FPS dashboard, waits 2.5 seconds in `[SECURE - BASELINE NORMAL]`, and then automatically triggers the simulated 19.5 kHz covert Morse transmission in the background:

- **Windows (double-click or run):**
  ```powershell
  .\run_demo.bat
  ```
- **Linux / Raspberry Pi:**
  ```bash
  chmod +x run_demo.sh && ./run_demo.sh
  ```
- **Cross-platform CLI (running `python main.py` with no arguments also starts `demo`):**
  ```powershell
  python main.py
  # or with custom options:
  python main.py demo --message "SECRET" --delay 2.5 --rack-id RACK-01
  ```

### 2. Two-Terminal Manual Mode (Detector + Separate Attacker)

**Terminal 1 — Start Live Detector & Dashboard:**
```powershell
python main.py detect --rack-id RACK-01
```

**Terminal 2 — Launch Mock Covert Malware:**
```powershell
# 19.5 kHz ultrasonic/RF Morse carrier over ZeroMQ IPC
python main.py malware --mode ipc --message "AETHER EXFIL"

# Or physical CPU-load Morse modulation (fan/EMI)
python main.py malware --mode hardware --message "SOS"
```

### 3. Automatic Startup on Boot (Raspberry Pi / Linux `systemd`)

To run AetherHound automatically in the background on a headless edge sensor at boot:

```bash
sudo cp -r . /opt/AetherHound
sudo cp /opt/AetherHound/deploy/aetherhound.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now aetherhound.service
sudo journalctl -u aetherhound.service -f
```

Edit `/etc/systemd/system/aetherhound.service` to match your input source (`--source rtlsdr`, `hackrf`, or `pyaudio`), `--rack-id`, and GPIO `--buzzer-pin`.

---

## Baseline Calibration & Training

Pre-trained baseline data ([data/baseline.npy](data/baseline.npy)) and model weights ([models/aetherhound_ae.pth](models/aetherhound_ae.pth)) are already included. To recalibrate on a real server room or simulated baseline:

```powershell
# Record baseline + train autoencoder in one step
python main.py setup --source sim --frames 1500 --epochs 35

# Or step-by-step
python main.py record-baseline --source pyaudio --frames 1500
python main.py train --epochs 35 --sigma-mult 3.0
```

---

## Hardware SDR & Microphone Capture

Check available capture drivers (`rtlsdr`, `osmosdr`, `pyaudio`, `gnuradio.audio`):

```powershell
python main.py capture --list-devices
```

Record raw audio or SDR IQ samples:

```powershell
python main.py capture --mode audio --duration 5
python main.py capture --mode hackrf --duration 5 --center-freq 100000000
```

Run live detection on hardware:

```powershell
python main.py detect --source rtlsdr
python main.py detect --source hackrf
python main.py detect --source pyaudio
```

---

## Running Tests

```powershell
python tests\test_pipeline.py
```
