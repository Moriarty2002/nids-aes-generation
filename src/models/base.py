"""Interfaces shared by model wrappers and their consumers."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping, Protocol

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from core.exceptions import IncompatibleThreatModelError


@dataclass(frozen=True)
class ModelCapabilities:
    differentiable: bool
    gradient_input: bool
    probabilistic_output: bool
    model_family: str


class ModelWrapper(ABC):
    """Unified target/surrogate contract across differentiable and tree-based models.

    ``extract_features`` is deliberately polymorphic: neural wrappers return a
    penultimate hidden representation, linear estimators return decision margins,
    and tree ensembles return bounded-dimensional aggregated tree margins.
    Inference detectors can therefore operate without knowing model internals.
    """

    capabilities: ModelCapabilities

    @abstractmethod
    def fit(
        self,
        train_loader: DataLoader[Any],
        val_loader: DataLoader[Any],
        config: Mapping[str, Any],
        *,
        logger: logging.Logger | None = None,
        output_dir: Any = None,
        seed: int | None = None,
        perturbation_mask_fn: Any = None,
    ) -> Mapping[str, Any]:
        """Fit the wrapped model and return standardized training metrics."""
        raise NotImplementedError

    def extract_features(self, x: Any) -> torch.Tensor:
        """Return a batch-first CPU tensor representing model features.

        The default raises rather than fabricating a feature representation for a
        plugin that does not implement one. Existing model wrappers remain
        instantiable because this method is not abstract.
        """
        raise IncompatibleThreatModelError(
            f"{type(self).__name__} does not implement extract_features(x)"
        )

    @abstractmethod
    def predict(self, x: Any) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def predict_proba(self, x: Any) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def get_gradients(self, x: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def to(self, device: torch.device) -> "ModelWrapper":
        raise NotImplementedError


class TorchTrainingModel(Protocol):
    """Model and device used by the PyTorch training routines."""

    @property
    def model(self) -> nn.Module: ...

    @property
    def device(self) -> torch.device: ...
