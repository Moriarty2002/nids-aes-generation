"""Result and telemetry shared by attack implementations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


@dataclass
class AttackResult:
    """Common container separating generated data from attack telemetry."""
    adversarial: np.ndarray | torch.Tensor | None
    success_mask: np.ndarray | torch.Tensor | None = None
    queries: np.ndarray | None = None
    intrinsic_feasible_mask: np.ndarray | None = None
    raw_adversarial: Any | None = None
    feature_names: tuple[str, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    authoritative_physical: np.ndarray | torch.Tensor | None = None
    budget_stage_failures: tuple[np.ndarray, np.ndarray] | None = None

    def __post_init__(self) -> None:
        for field_name in ("adversarial", "raw_adversarial", "success_mask", "authoritative_physical"):
            value = getattr(self, field_name)
            if isinstance(value, torch.Tensor):
                setattr(self, field_name, value.detach())

    def successful(self) -> np.ndarray:
        # NOTE: success_mask indicates whether the attack succeeded against the bound target/surrogate model
        # DURING generation, BEFORE any post-generation discrete lattice projection is applied.
        # For final, authoritative, post-projection benchmark metrics, rely on the
        # EvaluationEngine's recomputed metrics (e.g., 'asr'), not this internal mask.
        if self.success_mask is None:
            raise ValueError("AttackResult has no success_mask")
        if isinstance(self.success_mask, torch.Tensor):
            return self.success_mask.detach().cpu().numpy().astype(bool)
        return np.asarray(self.success_mask, dtype=bool)
