from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {
    "sample_id",
    "clean_path",
    "noisy_path",
    "dataset",
    "split",
    "noise_type",
    "snr_db",
}


def load_manifest(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Manifest {path} is missing required columns: {sorted(missing)}")
    return df
