from __future__ import annotations

from typing import Any

from se_research.models.baselines import IdentityModel, SpectralSubtractionModel, WienerFilterModel
from se_research.models.external import ExternalCommandModel
from se_research.models.base import EnhancementModel


def build_model(config: dict[str, Any]) -> EnhancementModel:
    model_type = config.get("type")
    name = config.get("name", model_type)

    if model_type == "identity":
        return IdentityModel(name=name)

    if model_type == "spectral_subtraction":
        return SpectralSubtractionModel(
            name=name,
            n_fft=int(config.get("n_fft", 512)),
            hop_length=int(config.get("hop_length", 128)),
            noise_frames=int(config.get("noise_frames", 8)),
            oversubtract=float(config.get("oversubtract", 1.25)),
            spectral_floor=float(config.get("spectral_floor", 0.03)),
        )

    if model_type == "wiener_filter":
        return WienerFilterModel(
            name=name,
            n_fft=int(config.get("n_fft", 512)),
            hop_length=int(config.get("hop_length", 128)),
            noise_frames=int(config.get("noise_frames", 8)),
            spectral_floor=float(config.get("spectral_floor", 0.02)),
        )

    if model_type == "external_command":
        return ExternalCommandModel(
            name=name,
            command=str(config["command"]),
            expected_sample_rate=config.get("expected_sample_rate"),
        )

    raise ValueError(f"Unknown model type: {model_type}")
