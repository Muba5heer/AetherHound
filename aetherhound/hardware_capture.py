#!/usr/bin/env python3
"""
hardware_capture.py - Raw SDR & Ultrasonic Acoustic Capture Utility for AetherHound.

Supports recording raw spectrum (IQ) and acoustic WAV data using:
  - SDR: `rtlsdr` (pyrtlsdr) or `osmosdr` (HackRF / RTL-SDR via GNU Radio)
  - Mic: `pyaudio` or `gnuradio.audio`
"""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path
from typing import Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"


def probe_hardware() -> dict[str, bool]:
    """Report availability of physical SDR and audio capture backends."""
    status: dict[str, bool] = {}
    for mod in ("rtlsdr", "osmosdr", "pyaudio", "gnuradio.audio"):
        try:
            __import__(mod)
            status[mod] = True
        except Exception:
            status[mod] = False
    return status


def capture_sdr_iq(
    output_path: Path,
    duration_sec: float = 5.0,
    sample_rate: float = 2_048_000.0,
    center_freq_hz: float = 100_000_000.0,
    gain_db: float = 30.0,
    device_args: str = "numchan=1",
) -> Path:
    """Record raw complex64 IQ samples from RTL-SDR or HackRF (via osmosdr)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    num_samples = max(1024, int(round(duration_sec * sample_rate)))

    # 1. Prefer pyrtlsdr when explicitly using RTL-SDR and library is installed
    if "hackrf" not in device_args.lower():
        try:
            from rtlsdr import RtlSdr  # type: ignore

            sdr = RtlSdr()
            try:
                sdr.sample_rate = sample_rate
                sdr.center_freq = center_freq_hz
                sdr.gain = gain_db
                samples = sdr.read_samples(num_samples).astype(np.complex64)
            finally:
                sdr.close()
            np.save(output_path, samples)
            print(f"[hardware] Captured {len(samples)} IQ samples via rtlsdr -> {output_path}")
            return output_path
        except ImportError:
            pass

    # 2. Fall back to GNU Radio gr-osmosdr (supports both HackRF and RTL-SDR)
    try:
        import osmosdr  # type: ignore
        from gnuradio import blocks, gr  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Neither 'rtlsdr' nor 'osmosdr' is available for SDR capture."
        ) from exc

    tb = gr.top_block("AetherHound_SDR_Capture")
    src = osmosdr.source(args=device_args)
    src.set_sample_rate(sample_rate)
    src.set_center_freq(center_freq_hz, 0)
    src.set_gain(gain_db, 0)
    head = blocks.head(gr.sizeof_gr_complex, num_samples)
    sink = blocks.vector_sink_c()
    tb.connect(src, head, sink)
    tb.run()

    samples = np.asarray(sink.data(), dtype=np.complex64)
    np.save(output_path, samples)
    print(f"[hardware] Captured {len(samples)} IQ samples via osmosdr -> {output_path}")
    return output_path


def capture_audio_wav(
    output_path: Path,
    duration_sec: float = 5.0,
    sample_rate: int = 48_000,
    channels: int = 1,
    device_name: Optional[str] = None,
) -> Path:
    """Record raw acoustic/ultrasonic audio to WAV using pyaudio or gnuradio.audio."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    num_frames = max(1024, int(round(duration_sec * sample_rate)))

    # 1. Try pyaudio if installed
    try:
        import pyaudio  # type: ignore

        pa = pyaudio.PyAudio()
        stream = pa.open(
            format=pyaudio.paInt16,
            channels=channels,
            rate=sample_rate,
            input=True,
            frames_per_buffer=1024,
        )
        chunks = []
        try:
            remaining = num_frames
            while remaining > 0:
                to_read = min(1024, remaining)
                chunks.append(stream.read(to_read, exception_on_overflow=False))
                remaining -= to_read
        finally:
            stream.stop_stream()
            stream.close()
            pa.terminate()

        raw_bytes = b"".join(chunks)
        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(raw_bytes)
        print(f"[hardware] Captured {duration_sec:.1f}s WAV via pyaudio -> {output_path}")
        return output_path
    except ImportError:
        pass

    # 2. Fall back to GNU Radio audio.source
    try:
        from gnuradio import audio, blocks, gr  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Neither 'pyaudio' nor 'gnuradio.audio' is available for acoustic capture."
        ) from exc

    tb = gr.top_block("AetherHound_Audio_Capture")
    src = audio.source(int(sample_rate), device_name or "", True)
    head = blocks.head(gr.sizeof_float, num_frames)
    sink = blocks.vector_sink_f()
    tb.connect(src, head, sink)
    tb.run()

    audio_f32 = np.clip(np.asarray(sink.data(), dtype=np.float32), -1.0, 1.0)
    pcm16 = (audio_f32 * 32767.0).astype(np.int16)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    print(f"[hardware] Captured {len(pcm16)} samples via gnuradio.audio -> {output_path}")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AetherHound Raw SDR & Ultrasonic Acoustic Capture Utility"
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="Check available SDR and audio capture libraries.",
    )
    parser.add_argument(
        "--mode",
        choices=("audio", "rtlsdr", "hackrf"),
        default="audio",
        help="Capture mode (default: audio).",
    )
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--sample-rate", type=float, default=48_000.0)
    parser.add_argument("--center-freq", type=float, default=100_000_000.0)
    parser.add_argument("--gain", type=float, default=30.0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    if args.list_devices:
        status = probe_hardware()
        for name, ok in status.items():
            print(f"  {name:<16s}: {'AVAILABLE' if ok else 'NOT INSTALLED'}")
        return 0

    if args.mode == "audio":
        out = Path(args.output) if args.output else DEFAULT_RAW_DIR / "acoustic_capture.wav"
        capture_audio_wav(out, duration_sec=args.duration, sample_rate=int(args.sample_rate))
    else:
        out = Path(args.output) if args.output else DEFAULT_RAW_DIR / f"{args.mode}_capture.npy"
        dev_args = "hackrf=0" if args.mode == "hackrf" else "numchan=1"
        capture_sdr_iq(
            out,
            duration_sec=args.duration,
            sample_rate=args.sample_rate,
            center_freq_hz=args.center_freq,
            gain_db=args.gain,
            device_args=dev_args,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
