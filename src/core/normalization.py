"""Canonical model-space normalization for registered feature data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dual_representation import decode_physical64, encode_normalized32


@dataclass(frozen=True)
class FeatureNormalization:
    mean: np.ndarray
    std: np.ndarray
    feature_names: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "mean", np.asarray(self.mean, dtype=np.float32))
        object.__setattr__(self, "std", np.clip(np.asarray(self.std, dtype=np.float32), 1e-12, None))

    def denormalize(self, x: np.ndarray) -> np.ndarray:
        """Decode for convenience only, not recovery of pre-float32 truth."""
        return decode_physical64(x, self.feature_names, self.mean, self.std)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Canonical physical float64 -> model float32 encoding."""
        return encode_normalized32(x, self.feature_names, self.mean, self.std)
