from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter

from se_research.audio.io import write_wav
from se_research.audio.mixing import mix_at_snr, normalize_peak


def _speech_like_signal(rng: np.random.Generator, sample_rate: int, duration: float) -> np.ndarray:
    """Generate a tiny synthetic signal that roughly mimics voiced speech envelopes.

    This is not real speech. It is only used to smoke-test preprocessing, enhancement,
    metrics, and reporting without shipping a large dataset.
    """
    n = int(sample_rate * duration)
    t = np.arange(n, dtype=np.float32) / sample_rate
    f0 = rng.uniform(95, 190)
    harmonics = sum((1.0 / k) * np.sin(2 * np.pi * f0 * k * t) for k in range(1, 7))
    formant_1 = 0.35 * np.sin(2 * np.pi * rng.uniform(450, 750) * t)
    formant_2 = 0.20 * np.sin(2 * np.pi * rng.uniform(1100, 1900) * t)
    syllable_rate = rng.uniform(2.0, 4.5)
    envelope = 0.45 + 0.55 * np.maximum(0, np.sin(2 * np.pi * syllable_rate * t + rng.uniform(0, 2*np.pi)))
    slow_mod = 0.85 + 0.15 * np.sin(2 * np.pi * rng.uniform(0.3, 0.8) * t)
    signal = (harmonics + formant_1 + formant_2) * envelope * slow_mod
    # Add short pauses to resemble utterance rhythm.
    for _ in range(rng.integers(1, 4)):
        start = rng.integers(0, max(1, n - sample_rate // 5))
        length = rng.integers(sample_rate // 20, sample_rate // 5)
        signal[start : start + length] *= rng.uniform(0.05, 0.25)
    return normalize_peak(signal.astype(np.float32), peak=0.7)


def _noise(rng: np.random.Generator, sample_rate: int, duration: float, noise_type: str) -> np.ndarray:
    n = int(sample_rate * duration)
    white = rng.normal(0, 1, n).astype(np.float32)

    if noise_type == "white":
        return normalize_peak(white, 0.7)

    if noise_type == "fan":
        b, a = butter(3, 900 / (sample_rate / 2), btype="low")
        low = lfilter(b, a, white)
        hum = 0.5 * np.sin(2 * np.pi * 120 * np.arange(n) / sample_rate)
        return normalize_peak(low + hum, 0.7)

    if noise_type == "cafe":
        b, a = butter(2, [250 / (sample_rate / 2), 4000 / (sample_rate / 2)], btype="band")
        ambient = lfilter(b, a, white)
        clinks = np.zeros(n, dtype=np.float32)
        for _ in range(rng.integers(4, 10)):
            idx = rng.integers(0, n - 100)
            clinks[idx : idx + 80] += rng.uniform(0.3, 0.9) * np.hanning(80)
        return normalize_peak(ambient + clinks, 0.7)

    if noise_type == "babble":
        babble = np.zeros(n, dtype=np.float32)
        for _ in range(5):
            babble += _speech_like_signal(rng, sample_rate, duration) * rng.uniform(0.3, 0.8)
        babble += 0.2 * white
        return normalize_peak(babble, 0.7)

    raise ValueError(f"Unknown noise type: {noise_type}")


def create_demo_dataset(
    out_dir: str | Path,
    samples: int = 12,
    duration: float = 2.0,
    sample_rate: int = 16000,
    seed: int = 42,
) -> Path:
    out_dir = Path(out_dir)
    clean_dir = out_dir / "clean"
    noisy_dir = out_dir / "noisy"
    noise_dir = out_dir / "noise"
    for folder in (clean_dir, noisy_dir, noise_dir):
        folder.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    noise_types = ["white", "fan", "cafe", "babble"]
    snr_levels = [-5, 0, 5, 10]
    rows: list[dict[str, object]] = []

    for idx in range(samples):
        noise_type = noise_types[idx % len(noise_types)]
        snr_db = snr_levels[(idx // len(noise_types)) % len(snr_levels)]
        sample_id = f"demo_{idx:04d}_{noise_type}_{snr_db}db"
        clean = _speech_like_signal(rng, sample_rate, duration)
        noise = _noise(rng, sample_rate, duration, noise_type)
        noisy, scaled_noise = mix_at_snr(clean, noise, snr_db)

        clean_path = clean_dir / f"{sample_id}_clean.wav"
        noisy_path = noisy_dir / f"{sample_id}_noisy.wav"
        noise_path = noise_dir / f"{sample_id}_noise.wav"
        write_wav(clean_path, clean, sample_rate)
        write_wav(noisy_path, noisy, sample_rate)
        write_wav(noise_path, scaled_noise, sample_rate)

        rows.append(
            {
                "sample_id": sample_id,
                "clean_path": str(clean_path.as_posix()),
                "noisy_path": str(noisy_path.as_posix()),
                "noise_path": str(noise_path.as_posix()),
                "dataset": "synthetic_demo",
                "split": "test",
                "noise_type": noise_type,
                "snr_db": snr_db,
                "speaker_id": f"synthetic_spk_{idx % 3}",
            }
        )

    manifest = out_dir / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return manifest
