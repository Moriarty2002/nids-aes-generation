from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from core.exceptions import ConfigurationError
from core.normalization import FeatureNormalization
from models.base import ModelWrapper
from models.wrapper import PyTorchModelWrapper, SklearnModelWrapper


def _save_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(_strict_json_values(payload), indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _strict_json_values(value: Any) -> Any:
    """Preserve undefined numeric rates as JSON null (never fake zero)."""
    if isinstance(value, np.ndarray):
        return _strict_json_values(value.tolist())
    if isinstance(value, torch.Tensor):
        return _strict_json_values(value.detach().cpu().tolist())
    if isinstance(value, np.generic):
        return _strict_json_values(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _strict_json_values(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_strict_json_values(v) for v in value]
    return value


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def _effective_constructor_params(model: torch.nn.Module, configured: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize declared architecture hyperparameters against constructor defaults.

    Input dimensions, classes and packet topology are validated separately by
    the registered dataset/checkpoint contract, not treated as tunable settings.
    """
    signature = inspect.signature(type(model))
    excluded = {'input_dim', 'num_classes', 'sequence_features'}
    effective = {}
    for name, parameter in signature.parameters.items():
        if name in excluded or parameter.kind in (inspect.Parameter.VAR_KEYWORD,
                                                  inspect.Parameter.VAR_POSITIONAL):
            continue
        if name in configured:
            effective[name] = configured[name]
        elif parameter.default is not inspect.Parameter.empty:
            effective[name] = parameter.default
    # Do not silently drop extra semantic settings accepted through **kwargs.
    effective.update({key: value for key, value in configured.items()
                      if key not in excluded and key not in effective})
    return effective


def _load_checkpoint(
    wrapper: ModelWrapper,
    checkpoint: str | Path,
    *,
    checkpoint_data: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Restore torch state or a fitted sklearn estimator checkpoint.

    Passing metadata that was already loaded avoids deserializing a potentially
    large Random Forest twice during evaluation.
    """
    if checkpoint_data is None:
        map_location: Any = wrapper.device if isinstance(wrapper, PyTorchModelWrapper) else "cpu"
        data = torch.load(str(checkpoint), map_location=map_location, weights_only=False)
    else:
        data = dict(checkpoint_data)
    if isinstance(wrapper, PyTorchModelWrapper):
        requested_name = getattr(wrapper, '_requested_model_name', None)
        if requested_name is not None:
            saved_params = data.get('model_params')
            if data.get('model_name') != requested_name or not isinstance(saved_params, Mapping):
                raise ConfigurationError('Frozen checkpoint lacks matching model architecture identity')
            requested = _effective_constructor_params(
                wrapper.model, wrapper._requested_model_params)
            recorded = _effective_constructor_params(wrapper.model, saved_params)
            if requested != recorded:
                raise ConfigurationError('Frozen checkpoint architecture parameters differ from requested model')
        model_state = data.get("model_state")
        if model_state is None:
            raise ConfigurationError(f"Checkpoint {checkpoint} has no PyTorch model_state")
        wrapper.model.load_state_dict(model_state, strict=True)
        wrapper.model.eval()
    elif isinstance(wrapper, SklearnModelWrapper):
        estimator = data.get("estimator")
        if estimator is None:
            raise ConfigurationError(
                f"Checkpoint {checkpoint} has no serialized sklearn estimator. "
                "Re-train this model with the updated workflow."
            )
        if not callable(getattr(estimator, "fit", None)) or not callable(getattr(estimator, "predict", None)):
            raise ConfigurationError(f"Checkpoint {checkpoint} contains an invalid sklearn estimator")
        wrapper.estimator = estimator
        wrapper.capabilities = type(wrapper.capabilities)(
            differentiable=False,
            gradient_input=False,
            probabilistic_output=callable(getattr(estimator, "predict_proba", None)),
            model_family="sklearn",
        )
    else:
        raise ConfigurationError(f"Unsupported model wrapper type {type(wrapper).__name__}")
    return data


def _normalization_from_checkpoint(
    checkpoint_data: Mapping[str, Any],
    dataset_feature_names: tuple[str, ...],
    *,
    role: str,
    require_unfloored_positive_std: bool = False,
) -> FeatureNormalization:
    feature_names = tuple(str(x) for x in checkpoint_data["feature_names"])
    if feature_names != dataset_feature_names:
        raise ConfigurationError(
            f"Dataset feature schema differs from {role} checkpoint schema: "
            f"{dataset_feature_names} != {feature_names}"
        )
    mean = np.asarray(checkpoint_data["normalization_mean"], dtype=np.float32)
    std = np.asarray(checkpoint_data["normalization_std"], dtype=np.float32)
    if require_unfloored_positive_std:
        raw_std = np.asarray(checkpoint_data["normalization_std"], dtype=np.float64)
        if (mean.shape != std.shape or mean.size not in (len(feature_names), 20*len(feature_names))
                or not np.isfinite(mean).all() or not np.isfinite(raw_std).all()
                or np.any(raw_std <= 0) or not np.isfinite(std).all()
                or np.any(std < np.float32(1e-12))):
            raise ValueError(f"{role} normalization is invalid or would be silently floored")
    return FeatureNormalization(mean=mean, std=std, feature_names=feature_names)


def _load_checkpoint_metadata(checkpoint: Path) -> dict[str, Any]:
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    return dict(torch.load(checkpoint, map_location="cpu", weights_only=False))
