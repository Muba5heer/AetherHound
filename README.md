# AetherHound

Acoustic & RF covert-channel anomaly detection pipeline in Python using signal processing, sliding-window burst analysis, spectral/modulation feature extraction, and Random Forest classifiers.

## Project Structure

- `main.py` — Unified Acoustic + RF pipeline (`--offline`, `--audio-file`, `--rf-file`, `--skip-audio`, `--skip-rf`, or live mic mode by default).
- `audio/`
  - `audio_sensor.py` — Microphone discovery and audio recording (`44.1 kHz`, mono).
  - `audio_preprocessing.py` — Shared normalization and `100–21,000 Hz` 4th-order Butterworth bandpass filtering (preserves audible and near-ultrasonic bands).
  - `audio_features.py` — Shared 20-feature extractor (`RMS`, `ZCR`, `Centroid`, `Bandwidth`, `Rolloff`, `Spectral_Flatness`, `Ultrasonic_Ratio`, `MFCC_1`–`MFCC_13`) + sliding-window burst extraction (`2.0s` windows, `1.0s` hop).
  - `signal_processing.py` — Filters WAV input (`--input`, default `data/raw/sample_audio.wav`) into `data/processed/filtered_audio.wav`.
  - `feature_extraction.py` — Extracts windowed (or `--single-window`) features into `data/processed/audio_features.csv`.
  - `dataset_generation.py` — Generates synthetic normal audio and 3 covert-channel anomaly modes (pulsed audible tones, FSK, and `18–20 kHz` near-ultrasonic beacons).
  - `spectrogram.py` — Generates `data/processed/spectrogram.png` (supports `--no-show`).
- `rf/`
  - `rf_sensor.py` — Acquires RF IQ/envelope captures (`.npy`/`.csv`), probes Windows Wi-Fi telemetry (`netsh`), or generates a baseline trace when no SDR hardware is attached.
  - `rf_preprocessing.py` — RF `.npy`/`.csv` loader and DC-offset removal (`250 kHz` default baseband rate).
  - `rf_features.py` — 14 RF power, burst, spectral, and phase-modulation features + sliding-window extraction (`0.5s` windows, `0.25s` hop).
  - `rf_dataset_generation.py` — Generates synthetic benign RF noise and 3 RF covert-channel modes (OOK/ASK beacon, FSK subcarrier, intermittent BPSK burst).
- `models/`
  - `collect_normal_audio.py` — Appends real room audio recordings to `data/raw/real_normal/` without overwriting existing samples (`--count`, `--overwrite`).
  - `merge_real_dataset.py` — Merges simulated and real normal data into `training_dataset_mixed.csv` and reserves 2 real recordings in `real_normal_holdout.csv` (`--reextract` rebuilds features from raw WAVs).
  - `train_model.py` / `evaluate_model.py` / `predict.py` — Acoustic model training, test + real-holdout evaluation, and windowed prediction.
  - `train_rf_model.py` / `evaluate_rf_model.py` / `predict_rf.py` — RF model training, evaluation, and windowed prediction.
  - `test_predictions.py` — Tests the acoustic model against `normal_room.wav`, `quiet_room.wav`, and `sample_0.wav` (`--no-record` reuses existing WAVs).
  - `generate_report.py` — Generates unified Acoustic + RF report at `reports/aetherhound_report.txt`.
  - `ml_utils.py` — Shared feature-column normalization and schema alignment.
- `tests/test_pipeline.py` — Automated unit and end-to-end tests (`unittest`).

## Setup

```bash
pip install -r requirements.txt
```

## Workflow

1. **Acoustic training & evaluation:**
   ```bash
   python audio/dataset_generation.py
   python models/collect_normal_audio.py --count 10
   python models/merge_real_dataset.py --reextract
   python models/train_model.py
   python models/evaluate_model.py
   python models/test_predictions.py --no-record
   ```
2. **RF training & evaluation:**
   ```bash
   python rf/rf_dataset_generation.py
   python models/train_rf_model.py
   python models/evaluate_rf_model.py
   ```
3. **Run full Acoustic + RF detection:**
   ```bash
   # Live microphone + RF analysis
   python main.py

   # Offline / file-based end-to-end run (no microphone required)
   python main.py --offline
   ```
4. **Run automated tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```

## Limitations

- Synthetic covert-channel datasets are useful for development and regression testing, but real-world validation with independent acoustic transmissions and SDR/RF captures is required before operational deployment.
