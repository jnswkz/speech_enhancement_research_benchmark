from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import pandas as pd
from tqdm import tqdm

from se_research.audio.io import read_wav, write_wav, match_length
from se_research.config import load_yaml
from se_research.data.manifest import load_manifest
from se_research.metrics.core import compute_metrics
from se_research.models.registry import build_model


def run_benchmark(config_path: str | Path) -> Path:
    cfg = load_yaml(config_path)
    sample_rate = int(cfg.get("experiment", {}).get("sample_rate", 16000))
    manifest_path = Path(cfg["data"]["manifest"])
    output_root = Path(cfg.get("output", {}).get("root", "results/benchmark"))
    save_enhanced = bool(cfg.get("output", {}).get("save_enhanced_audio", True))
    enhanced_root = output_root / "enhanced"
    enhanced_root.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(manifest_path)
    models = [build_model(m) for m in cfg.get("models", [])]
    if not models:
        raise ValueError("No models configured. Add at least one model under `models:`")

    rows: list[dict[str, Any]] = []
    for _, sample in tqdm(manifest.iterrows(), total=len(manifest), desc="Samples"):
        clean, sr = read_wav(sample["clean_path"], target_sr=sample_rate)
        noisy, _ = read_wav(sample["noisy_path"], target_sr=sample_rate)
        noisy = match_length(noisy, len(clean))

        for model in models:
            start = time.perf_counter()
            result = model.enhance(noisy, sr)
            wall_time = time.perf_counter() - start
            enhanced = match_length(result.audio, len(clean))
            duration_sec = max(len(clean) / sr, 1e-9)
            inference_time_sec = float(result.metadata.get("inference_time_sec", wall_time))
            rtf = inference_time_sec / duration_sec

            enhanced_path = ""
            if save_enhanced:
                model_dir = enhanced_root / model.name
                enhanced_path = str((model_dir / f"{sample['sample_id']}_{model.name}.wav").as_posix())
                write_wav(enhanced_path, enhanced, sr)

            metric_values = compute_metrics(clean, noisy, enhanced, sr)
            rows.append(
                {
                    "sample_id": sample["sample_id"],
                    "model": model.name,
                    "dataset": sample.get("dataset", "unknown"),
                    "split": sample.get("split", "test"),
                    "noise_type": sample.get("noise_type", "unknown"),
                    "snr_condition_db": sample.get("snr_db", None),
                    "speaker_id": sample.get("speaker_id", "unknown"),
                    "enhanced_path": enhanced_path,
                    "inference_time_sec": inference_time_sec,
                    "rtf": rtf,
                    **metric_values,
                }
            )

    output_root.mkdir(parents=True, exist_ok=True)
    metrics_path = output_root / "metrics.csv"
    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    return metrics_path
