from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy.signal import stft, istft

from se_research.audio.io import match_length
from se_research.models.base import EnhancementModel, EnhancementResult


@dataclass
class IdentityModel(EnhancementModel):
    name: str = "noisy_input"

    def enhance(self, noisy: np.ndarray, sample_rate: int) -> EnhancementResult:
        return EnhancementResult(audio=noisy.copy(), metadata={"kind": "identity"})


@dataclass
class SpectralSubtractionModel(EnhancementModel):
    name: str = "spectral_subtraction"
    n_fft: int = 512
    hop_length: int = 128
    noise_frames: int = 8
    oversubtract: float = 1.25
    spectral_floor: float = 0.03

    def enhance(self, noisy: np.ndarray, sample_rate: int) -> EnhancementResult:
        start = time.perf_counter()
        _, _, zxx = stft(noisy, fs=sample_rate, nperseg=self.n_fft, noverlap=self.n_fft - self.hop_length)
        mag = np.abs(zxx)
        phase = np.exp(1j * np.angle(zxx))
        frames = max(1, min(self.noise_frames, mag.shape[1]))
        noise_mag = np.mean(mag[:, :frames], axis=1, keepdims=True)
        enhanced_mag = mag - self.oversubtract * noise_mag
        floor = self.spectral_floor * mag
        enhanced_mag = np.maximum(enhanced_mag, floor)
        enhanced_zxx = enhanced_mag * phase
        _, enhanced = istft(enhanced_zxx, fs=sample_rate, nperseg=self.n_fft, noverlap=self.n_fft - self.hop_length)
        enhanced = match_length(enhanced.astype(np.float32), len(noisy))
        elapsed = time.perf_counter() - start
        return EnhancementResult(audio=enhanced, metadata={"inference_time_sec": elapsed, "kind": "stft_baseline"})


@dataclass
class WienerFilterModel(EnhancementModel):
    name: str = "wiener_filter"
    n_fft: int = 512
    hop_length: int = 128
    noise_frames: int = 8
    spectral_floor: float = 0.02

    def enhance(self, noisy: np.ndarray, sample_rate: int) -> EnhancementResult:
        start = time.perf_counter()
        _, _, zxx = stft(noisy, fs=sample_rate, nperseg=self.n_fft, noverlap=self.n_fft - self.hop_length)
        power = np.abs(zxx) ** 2
        frames = max(1, min(self.noise_frames, power.shape[1]))
        noise_power = np.mean(power[:, :frames], axis=1, keepdims=True)
        speech_power = np.maximum(power - noise_power, 0.0)
        gain = speech_power / np.maximum(speech_power + noise_power, 1e-12)
        gain = np.maximum(gain, self.spectral_floor)
        enhanced_zxx = gain * zxx
        _, enhanced = istft(enhanced_zxx, fs=sample_rate, nperseg=self.n_fft, noverlap=self.n_fft - self.hop_length)
        enhanced = match_length(enhanced.astype(np.float32), len(noisy))
        elapsed = time.perf_counter() - start
        return EnhancementResult(audio=enhanced, metadata={"inference_time_sec": elapsed, "kind": "stft_baseline"})
