from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import spectrogram

from se_research.audio.io import read_wav


def _spec_db(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    freqs, times, spec = spectrogram(audio, fs=sample_rate, nperseg=512, noverlap=384)
    return freqs, times, 10.0 * np.log10(np.maximum(spec, 1e-10))


def save_comparison_spectrogram(clean_path: str | Path, noisy_path: str | Path, enhanced_path: str | Path, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    paths = [("clean", clean_path), ("noisy", noisy_path), ("enhanced", enhanced_path)]

    fig, axes = plt.subplots(len(paths), 1, figsize=(9, 8), sharex=True)
    if len(paths) == 1:
        axes = [axes]
    for ax, (title, path) in zip(axes, paths):
        audio, sr = read_wav(path)
        freqs, times, spec_db = _spec_db(audio, sr)
        image = ax.pcolormesh(times, freqs, spec_db, shading="auto")
        ax.set_title(title)
        ax.set_ylabel("Hz")
        fig.colorbar(image, ax=ax, label="dB")
    axes[-1].set_xlabel("time sec")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
