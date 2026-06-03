from __future__ import annotations

from pathlib import Path
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def _to_float32(audio: np.ndarray) -> np.ndarray:
    if audio.dtype == np.float32:
        return audio
    if audio.dtype == np.float64:
        return audio.astype(np.float32)
    if np.issubdtype(audio.dtype, np.integer):
        max_value = np.iinfo(audio.dtype).max
        return (audio.astype(np.float32) / max_value).clip(-1.0, 1.0)
    return audio.astype(np.float32)


def _to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio
    return audio.mean(axis=1)


def read_wav(path: str | Path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    sample_rate, audio = wavfile.read(path)
    audio = _to_mono(_to_float32(audio))
    if target_sr is not None and sample_rate != target_sr:
        divisor = gcd(sample_rate, target_sr)
        audio = resample_poly(audio, target_sr // divisor, sample_rate // divisor).astype(np.float32)
        sample_rate = target_sr
    return audio.astype(np.float32), sample_rate


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.nan_to_num(audio.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    wavfile.write(path, sample_rate, (audio.clip(-1.0, 1.0) * 32767.0).astype(np.int16))


def match_length(audio: np.ndarray, target_length: int) -> np.ndarray:
    if len(audio) == target_length:
        return audio
    if len(audio) > target_length:
        return audio[:target_length]
    return np.pad(audio, (0, target_length - len(audio)))
