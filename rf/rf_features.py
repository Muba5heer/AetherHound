"""RF spectral, power, and modulation feature extraction."""

from pathlib import Path
import numpy as np

from rf.rf_preprocessing import RF_SAMPLE_RATE, load_rf_capture, preprocess_rf_signal

RF_FEATURE_COLUMNS = [
    "Mean_Power",
    "Power_Std",
    "PAPR",
    "Duty_Cycle",
    "Spectral_Entropy",
    "Spectral_Flatness",
    "Peak_Frequency_Hz",
    "Occupied_Bandwidth_Hz",
    "Centroid_Hz",
    "Instantaneous_Freq_Std",
    "Band_Energy_Ratio_1",
    "Band_Energy_Ratio_2",
    "Band_Energy_Ratio_3",
    "Band_Energy_Ratio_4",
]


def extract_rf_features(
    signal: np.ndarray,
    sample_rate: int = RF_SAMPLE_RATE,
) -> dict[str, float]:
    """Extract 14 power, spectral, and modulation features from RF IQ/envelope samples."""
    x = preprocess_rf_signal(signal)
    power_inst = np.abs(x) ** 2

    mean_power = float(np.mean(power_inst))
    power_std = float(np.std(power_inst))
    peak_power = float(np.max(power_inst))
    papr = float(peak_power / (mean_power + 1e-12))

    # Robust burst detector threshold using median + 3 * MAD
    median_p = float(np.median(power_inst))
    mad_p = float(np.median(np.abs(power_inst - median_p)))
    burst_threshold = median_p + max(3.0 * 1.4826 * mad_p, 1e-9)
    duty_cycle = float(np.mean(power_inst > burst_threshold))

    if np.iscomplexobj(x):
        spectrum = np.abs(np.fft.fftshift(np.fft.fft(x))) ** 2
        freqs = np.fft.fftshift(np.fft.fftfreq(len(x), d=1.0 / sample_rate))
        phase = np.unwrap(np.angle(x))
        inst_freq_std = float(np.std(np.diff(phase))) if len(x) > 1 else 0.0
    else:
        spectrum = np.abs(np.fft.rfft(x)) ** 2
        freqs = np.fft.rfftfreq(len(x), d=1.0 / sample_rate)
        inst_freq_std = 0.0

    total_spec = float(np.sum(spectrum)) + 1e-18
    psd = spectrum / total_spec

    spectral_entropy = float(
        -np.sum(psd * np.log2(psd + 1e-18)) / max(np.log2(len(psd)), 1.0)
    )
    geom_mean = float(np.exp(np.mean(np.log(spectrum + 1e-18))))
    arith_mean = float(np.mean(spectrum) + 1e-18)
    spectral_flatness = float(geom_mean / arith_mean)

    peak_idx = int(np.argmax(spectrum))
    peak_freq_hz = float(abs(freqs[peak_idx]))
    centroid_hz = float(np.sum(np.abs(freqs) * psd))

    cum_psd = np.cumsum(psd)
    low_idx = int(np.searchsorted(cum_psd, 0.005))
    high_idx = int(np.searchsorted(cum_psd, 0.995))
    low_idx = min(low_idx, len(freqs) - 1)
    high_idx = min(high_idx, len(freqs) - 1)
    occupied_bw_hz = float(abs(freqs[high_idx] - freqs[low_idx]))

    bands = np.array_split(psd, 4)
    band_ratios = [float(np.sum(b)) for b in bands]

    return {
        "Mean_Power": mean_power,
        "Power_Std": power_std,
        "PAPR": papr,
        "Duty_Cycle": duty_cycle,
        "Spectral_Entropy": spectral_entropy,
        "Spectral_Flatness": spectral_flatness,
        "Peak_Frequency_Hz": peak_freq_hz,
        "Occupied_Bandwidth_Hz": occupied_bw_hz,
        "Centroid_Hz": centroid_hz,
        "Instantaneous_Freq_Std": inst_freq_std,
        "Band_Energy_Ratio_1": band_ratios[0],
        "Band_Energy_Ratio_2": band_ratios[1],
        "Band_Energy_Ratio_3": band_ratios[2],
        "Band_Energy_Ratio_4": band_ratios[3],
    }


def extract_rf_windowed_features(
    signal: np.ndarray,
    sample_rate: int = RF_SAMPLE_RATE,
    window_sec: float = 0.5,
    hop_sec: float = 0.25,
) -> list[dict[str, float]]:
    """Extract RF features over sliding windows to catch intermittent covert bursts."""
    x = preprocess_rf_signal(signal)
    win_samples = max(1, int(round(window_sec * sample_rate)))
    hop_samples = max(1, int(round(hop_sec * sample_rate)))

    if len(x) <= win_samples:
        feats = extract_rf_features(x, sample_rate=sample_rate)
        feats["Window_Index"] = 1
        feats["Window_Start_Sec"] = 0.0
        feats["Window_End_Sec"] = round(len(x) / sample_rate, 3)
        return [feats]

    rows = []
    starts = list(range(0, len(x) - win_samples + 1, hop_samples))
    if starts[-1] + win_samples < len(x):
        starts.append(len(x) - win_samples)

    for idx, start in enumerate(starts, start=1):
        end = start + win_samples
        feats = extract_rf_features(x[start:end], sample_rate=sample_rate)
        feats["Window_Index"] = idx
        feats["Window_Start_Sec"] = round(start / sample_rate, 3)
        feats["Window_End_Sec"] = round(end / sample_rate, 3)
        rows.append(feats)

    return rows


def extract_rf_features_from_file(
    rf_path: str | Path,
    sample_rate: int = RF_SAMPLE_RATE,
) -> dict[str, float]:
    """Load an RF capture file and extract clip-level RF features."""
    signal = load_rf_capture(rf_path)
    return extract_rf_features(signal, sample_rate=sample_rate)
