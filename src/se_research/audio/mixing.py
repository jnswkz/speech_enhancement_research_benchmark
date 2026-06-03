from __future__ import annotations

import numpy as np


def rms(x: np.ndarray, eps: float = 1e-10) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + eps))


def normalize_peak(x: np.ndarray, peak: float = 0.95) -> np.ndarray:
    max_abs = float(np.max(np.abs(x))) if x.size else 0.0
    if max_abs < 1e-12:
        return x.astype(np.float32)
    return (x / max_abs * peak).astype(np.float32)


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> tuple[np.ndarray, np.ndarray]:
    if len(noise) < len(clean):
        repeats = int(np.ceil(len(clean) / max(len(noise), 1)))
        noise = np.tile(noise, repeats)
    noise = noise[: len(clean)]

    clean_rms = rms(clean)
    noise_rms = rms(noise)
    target_noise_rms = clean_rms / (10 ** (snr_db / 20.0))
    scaled_noise = noise * (target_noise_rms / max(noise_rms, 1e-10))
    noisy = clean + scaled_noise

    # Avoid clipping while preserving the SNR relation.
    max_abs = float(np.max(np.abs(noisy)))
    if max_abs > 0.99:
        scale = 0.99 / max_abs
        noisy *= scale
        clean = clean * scale
        scaled_noise = scaled_noise * scale
    return noisy.astype(np.float32), scaled_noise.astype(np.float32)
