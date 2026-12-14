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
        raw = (valid_mask.to(device=x.device) if isinstance(valid_mask, torch.Tensor)
               else torch.tensor(valid_mask, device=x.device))
        if raw.dtype != torch.bool and not bool(((raw == 0) | (raw == 1)).all()):
            raise ValueError("valid_mask must be Boolean or exact binary values")
        return model(x, valid_mask=raw.to(torch.bool))
    return model(x)
