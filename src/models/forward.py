"""Model forwarding with authoritative packet occupancy."""

from __future__ import annotations

import inspect
from typing import Any

import torch
from torch import nn


def forward_model(model: nn.Module, x: torch.Tensor, valid_mask: Any = None) -> torch.Tensor:
    """Forward with optional real-packet occupancy (never infer from sentinel values)."""
    if "valid_mask" in inspect.signature(model.forward).parameters:
        if valid_mask is None:
            raise ValueError("Sequence-model training/inference requires a valid_mask")
        return model(x, valid_mask=torch.as_tensor(valid_mask, dtype=torch.bool, device=x.device))
    return model(x)
