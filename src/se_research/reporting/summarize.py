from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save_bar(df: pd.DataFrame, metric: str, out_path: Path) -> None:
    values = df.sort_values(metric, ascending=False)
    plt.figure(figsize=(8, 4.5))
    plt.bar(values["model"], values[metric])
    plt.ylabel(metric)
    plt.xlabel("model")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _save_heatmap(df: pd.DataFrame, metric: str, out_path: Path) -> None:
    pivot = df.pivot_table(index="noise_type", columns="snr_condition_db", values=metric, aggfunc="mean")
    plt.figure(figsize=(8, 4.5))
    data = pivot.to_numpy(dtype=float)
    plt.imshow(data, aspect="auto")
    plt.colorbar(label=metric)
    plt.yticks(np.arange(len(pivot.index)), pivot.index)
    plt.xticks(np.arange(len(pivot.columns)), [str(c) for c in pivot.columns])
    plt.xlabel("SNR condition dB")
    plt.ylabel("noise type")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def summarize_metrics(metrics_path: str | Path, out_dir: str | Path) -> None:
    metrics_path = Path(metrics_path)
    out_dir = Path(out_dir)
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(metrics_path)

    numeric_cols = [
        "input_snr_db",
        "snr_db",
        "snr_improvement_db",
        "segmental_snr_db",
        "input_si_sdr_db",
        "si_sdr_db",
        "si_sdr_improvement_db",
        "log_spectral_distance",
        "rtf",
        "inference_time_sec",
    ]
    existing_numeric = [c for c in numeric_cols if c in df.columns]

    by_model = df.groupby("model", dropna=False)[existing_numeric].mean().reset_index()
    by_model.to_csv(out_dir / "summary_by_model.csv", index=False)

    by_noise_snr = (
        df.groupby(["model", "noise_type", "snr_condition_db"], dropna=False)[existing_numeric]
        .mean()
        .reset_index()
    )
    by_noise_snr.to_csv(out_dir / "summary_by_noise_snr.csv", index=False)

    if "si_sdr_improvement_db" in by_model.columns:
        _save_bar(by_model, "si_sdr_improvement_db", plot_dir / "bar_si_sdr_improvement_by_model.png")
    if "snr_improvement_db" in by_model.columns:
        _save_bar(by_model, "snr_improvement_db", plot_dir / "bar_snr_improvement_by_model.png")

    # Heatmap for each model to support noise/SNR analysis.
    for model_name, subset in df.groupby("model"):
        safe_name = str(model_name).replace("/", "_").replace(" ", "_")
        if "snr_improvement_db" in subset.columns:
            _save_heatmap(subset, "snr_improvement_db", plot_dir / f"heatmap_snr_improvement_{safe_name}.png")
