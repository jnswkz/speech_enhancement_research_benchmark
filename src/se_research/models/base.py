from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EnhancementResult:
    audio: np.ndarray
    metadata: dict[str, object]


class EnhancementModel:
    """Common interface for all enhancement models."""

    name: str

    def enhance(self, noisy: np.ndarray, sample_rate: int) -> EnhancementResult:
        raise NotImplementedError
