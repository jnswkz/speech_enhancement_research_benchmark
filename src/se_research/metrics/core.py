from __future__ import annotations

import importlib
import math
from typing import Any

import numpy as np
from scipy.signal import stft


def _align(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    length = min(len(a), len(b))
    return a[:length].astype(np.float64), b[:length].astype(np.float64)


def snr_db(clean: np.ndarray, estimate: np.ndarray, eps: float = 1e-10) -> float:
    clean, estimate = _align(clean, estimate)
    noise = clean - estimate
    return 10.0 * math.log10((float(np.sum(clean ** 2)) + eps) / (float(np.sum(noise ** 2)) + eps))


def segmental_snr_db(clean: np.ndarray, estimate: np.ndarray, frame_length: int = 512, hop: int = 256) -> float:
    clean, estimate = _align(clean, estimate)
    values: list[float] = []
    for start in range(0, max(1, len(clean) - frame_length + 1), hop):
        c = clean[start : start + frame_length]
        e = estimate[start : start + frame_length]
        if len(c) < frame_length:
            continue
        values.append(np.clip(snr_db(c, e), -10.0, 35.0))
    return float(np.mean(values)) if values else float("nan")


def si_sdr_db(clean: np.ndarray, estimate: np.ndarray, eps: float = 1e-10) -> float:
    clean, estimate = _align(clean, estimate)
    clean = clean - np.mean(clean)
    estimate = estimate - np.mean(estimate)
    projection = (np.dot(estimate, clean) / (np.dot(clean, clean) + eps)) * clean
    distortion = estimate - projection
    return 10.0 * math.log10((float(np.sum(projection ** 2)) + eps) / (float(np.sum(distortion ** 2)) + eps))


def log_spectral_distance(clean: np.ndarray, estimate: np.ndarray, sample_rate: int, n_fft: int = 512, hop: int = 128) -> float:
    clean, estimate = _align(clean, estimate)
    _, _, clean_stft = stft(clean, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)
    _, _, est_stft = stft(estimate, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)
    clean_log = 20.0 * np.log10(np.maximum(np.abs(clean_stft), 1e-7))
    est_log = 20.0 * np.log10(np.maximum(np.abs(est_stft), 1e-7))
    return float(np.mean(np.sqrt(np.mean((clean_log - est_log) ** 2, axis=0))))


def optional_stoi(clean: np.ndarray, estimate: np.ndarray, sample_rate: int, extended: bool = False) -> float | None:
    module = importlib.util.find_spec("pystoi")
    if module is None:
        return None
    from pystoi.stoi import stoi  # type: ignore

    clean, estimate = _align(clean, estimate)
    return float(stoi(clean, estimate, sample_rate, extended=extended))


def optional_pesq(clean: np.ndarray, estimate: np.ndarray, sample_rate: int) -> float | None:
    module = importlib.util.find_spec("pesq")
    if module is None:
        return None
    from pesq import pesq  # type: ignore

    clean, estimate = _align(clean, estimate)
    mode = "wb" if sample_rate >= 16000 else "nb"
    try:
        return float(pesq(sample_rate, clean, estimate, mode))
    except Exception:
        return None


def compute_metrics(clean: np.ndarray, noisy: np.ndarray, enhanced: np.ndarray, sample_rate: int) -> dict[str, Any]:
    noisy_snr = snr_db(clean, noisy)
    enhanced_snr = snr_db(clean, enhanced)
    noisy_si_sdr = si_sdr_db(clean, noisy)
    enhanced_si_sdr = si_sdr_db(clean, enhanced)
    return {
        "input_snr_db": noisy_snr,
        "snr_db": enhanced_snr,
        "snr_improvement_db": enhanced_snr - noisy_snr,
        "segmental_snr_db": segmental_snr_db(clean, enhanced),
        "input_si_sdr_db": noisy_si_sdr,
        "si_sdr_db": enhanced_si_sdr,
        "si_sdr_improvement_db": enhanced_si_sdr - noisy_si_sdr,
        "log_spectral_distance": log_spectral_distance(clean, enhanced, sample_rate),
        "stoi": optional_stoi(clean, enhanced, sample_rate, extended=False),
        "estoi": optional_stoi(clean, enhanced, sample_rate, extended=True),
        "pesq": optional_pesq(clean, enhanced, sample_rate),
    }
