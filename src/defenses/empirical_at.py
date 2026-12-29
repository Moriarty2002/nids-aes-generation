from __future__ import annotations

from contextlib import nullcontext

import logging
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from attacks._physical_linf_finalizer import finalize, prepare
from attacks.budget_mode import FINALIZER_VERSION
from attacks.base import FeatureSpaceAttack
from attacks.result import AttackResult
from attacks.budget_mode import finalizer_receipt
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.packet_schema import CICIOMT2024_FIELDS
from core.dual_representation import encode_normalized32
from defenses.rf_variants import RF_EMPIRICAL_GENERATORS
from data.ciciomt2024_source import verified_applicability
from core.exceptions import ConfigurationError
from core.provenance import _digest_strings, _file_sha256, manifest_hash, frozen_model_state_sha256
from core.query_meter import ModelQueryMeter, ModelQueryCounts
from models.trainer import train_classifier
from models.wrapper import PyTorchModelWrapper
from runtime.factory import _build_model, _instantiate_attack, _model_requires_flatten

def _as_numpy(value: Any) -> np.ndarray:
    """Convert a tensor/array attack output into a detached CPU NumPy array."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _make_endpoint_perturbation_mask_fn(
    feature_names: Sequence[str],
    normalization: Any,
    *,
    immutable_features: Sequence[str] | None = None,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Define a non-MitM attacker's editable feature set for robust training.

    DIR=1 means the packet belongs to the victim, so its entire feature row
    cannot be changed by an endpoint attacker. All DIR columns are immutable;
    any additional immutable protocol fields (FLG by default) are frozen on
    attacker-owned packets as well. The feature-space attack owns threat-model
    interpretation; the trainer receives only this generic mask callback.

    Padding is *not* inferred from feature values here: shuffled batch masks
    travel as an optional third training tensor and are intersected by the
    trainer before PGD-AT/TRADES optimization.
    """
    names = tuple(str(name).upper() for name in feature_names)
    if not names:
        raise ConfigurationError("Asymmetric robust training requires feature_names")
    immutable = tuple(dict.fromkeys(
        [str(name).upper() for name in (immutable_features or ())]
        + [name for name in ("DIR", "FLG", "FEAT_PAD_MASK") if name in names]
    ))
    unknown = set(immutable).difference(names)
    if unknown:
        raise ConfigurationError(
            f"Unknown robust-training immutable features: {sorted(unknown)}"
        )
    if not hasattr(normalization, "mean") or not hasattr(normalization, "std"):
        raise ConfigurationError("Robust-training directional mask requires normalization metadata")
    mean = normalization.mean
    std = normalization.std
    immutable_indices = tuple(names.index(name) for name in immutable)

    def endpoint_mask(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return a device-local binary edit mask for a normalized training batch."""
        del y  # Packet ownership is determined by DIR, not a class label.
        allowed = FeatureSpaceAttack.victim_packet_perturbation_mask(
            x,
            names,
            normalization_mean=mean,
            normalization_std=std,
        )
        if immutable_indices:
            view = allowed.reshape(x.shape[0], -1, len(names))
            for index in immutable_indices:
                view[..., index] = 0.0
        return allowed

    return endpoint_mask


def _make_physical_projection_result_fn(
    cfg: Mapping[str, Any],
    feature_names: Sequence[str],
    normalization: Any,
    *,
    epsilon: float,
) -> tuple[Callable[..., AttackResult], Counter[str]]:
    """Shared post-generation projector with both physical64 and encoded32 outputs.

    It uses the same budget-aware finalizer as neural PGD-AT/TRADES, never
    queries a model, and does not decide which candidates the gate admits.
    The configured PGD object supplies only the physical/budget contract.
    """
    attack_cls, params = _instantiate_attack(cfg, tuple(feature_names), attack_cfg_override={
        'name': 'pgd', 'epsilon': float(epsilon),
        'physical_finalizer': 'hard_linf_budget_aware',
        'clip_ranges': dict(cfg['dataset']['clip_ranges']),
        'immutable_features': list(cfg['dataset']['immutable_features']),
    })
    attack = attack_cls(**params)
    mean = np.asarray(normalization.mean, dtype=np.float32)
    std = np.asarray(normalization.std, dtype=np.float32)
    counts: Counter[str] = Counter()

    def project(adversarial: Any, clean: Any, *, physical: Any,
                valid_mask: Any, applicable: Any) -> AttackResult:
        context = prepare(attack, _as_numpy(clean), _as_numpy(physical), {
            'valid_mask': _as_numpy(valid_mask).astype(np.bool_),
            '_source_applicable': _as_numpy(applicable),
            'normalization_mean': mean, 'normalization_std': std,
        })
        result = finalize(attack, AttackResult(
            adversarial=_as_numpy(adversarial), feature_names=attack.feature_names), context)
        counts.update(result.metadata['physical_projection']['counts'])
        return result

    return project, counts


def _make_physical_projection_fn(
    cfg: Mapping[str, Any],
    feature_names: Sequence[str],
    normalization: Any,
    *,
    epsilon: float,
) -> tuple[Callable[..., torch.Tensor], Counter[str]]:
    """Neural PGD-AT/TRADES adapter for the shared post-generation projector.

    The optimizer is unchanged; projection occurs once outside autograd.
    A clean fallback is counted, never interpreted as gatekeeper admission.
    """
    project_result, counts = _make_physical_projection_result_fn(
        cfg, feature_names, normalization, epsilon=epsilon)

    def project(adversarial: torch.Tensor, clean: torch.Tensor, *, physical: torch.Tensor,
                valid_mask: torch.Tensor, applicable: torch.Tensor) -> torch.Tensor:
        result = project_result(adversarial, clean, physical=physical,
                                valid_mask=valid_mask, applicable=applicable)
        return torch.as_tensor(result.adversarial, dtype=clean.dtype, device=clean.device)

    return project, counts


class _PacketMaskError(ConfigurationError, ValueError):
    """Invalid occupancy is both an input-value and workflow-configuration error."""


def _validated_packet_mask(
    value: np.ndarray | torch.Tensor | None,
    *,
    sample_count: int,
    input_shape: Sequence[int],
    feature_count: int | None = None,
) -> torch.Tensor:
    """Validate a real-packet bitmap before binding it to shuffled examples.

    The only authoritative source of padding is the dataset's explicit bitmap;
    inspecting zero-valued normalized inputs cannot distinguish empty padding
    from legitimate zero-valued protocol features. Canonical NIDS occupancy is
    a first-20 prefix, including length zero. Exact numeric 0/1 representations
    are explicitly converted only after value, layout and prefix checks.
    """
    if value is None:
        raise _PacketMaskError('Authoritative dataset.valid_mask is required')
    # Registered NumPy occupancy can be read-only. PyTorch must not share
    # that storage, even when the subsequent operation only reads the mask.
    raw_mask = (torch.from_numpy(np.array(value, copy=True))
                if isinstance(value, np.ndarray) else torch.as_tensor(value))
    if not bool(((raw_mask == 0) | (raw_mask == 1)).all()):
        raise _PacketMaskError('dataset.valid_mask must be binary')
    if len(input_shape) not in (2, 3):
        raise _PacketMaskError("Packet masking requires flattened or sequence inputs")
    if raw_mask.ndim != 2 or int(raw_mask.shape[0]) != sample_count:
        raise _PacketMaskError("dataset.valid_mask must have shape (N,T)")
    if raw_mask.shape[1] != 20:
        raise _PacketMaskError('dataset.valid_mask must describe the first 20 packet positions')
    if input_shape[0] != sample_count:
        raise _PacketMaskError("Input/packet-mask sample counts differ")
    if len(input_shape) == 3:
        if int(raw_mask.shape[1]) != int(input_shape[1]):
            raise _PacketMaskError("dataset.valid_mask T disagrees with sequence shape")
    elif (int(raw_mask.shape[1]) < 1 or
          int(input_shape[1]) % int(raw_mask.shape[1]) != 0):
        raise _PacketMaskError("Flattened feature width must be divisible by dataset.valid_mask T")
    if feature_count is not None:
        if feature_count < 1:
            raise _PacketMaskError("feature_count must be positive")
        if len(input_shape) == 3 and input_shape[2] != feature_count:
            raise _PacketMaskError("Sequence width differs from feature_names")
        if len(input_shape) == 2 and input_shape[1] != raw_mask.shape[1] * feature_count:
            raise _PacketMaskError("Flattened width differs from T times feature_names")
    positions = torch.arange(20, device=raw_mask.device)[None, :]
    if not torch.equal(raw_mask, positions < raw_mask.sum(dim=1, keepdim=True)):
        raise _PacketMaskError('dataset.valid_mask must be contiguous prefix occupancy')
    return raw_mask.bool()


def _registered_applicability_for_indices(
    raw_traffic: Any,
    physical: np.ndarray,
    occupied: np.ndarray,
    sample_ids: Sequence[str],
    indices: np.ndarray,
) -> np.ndarray:
    """Bind only selected registered source rows before computing applicability.

    This is the existing source authority, not a feature-value heuristic.
    Returning selected rows in requested order keeps shuffled training batches
    aligned with their corresponding masks.
    """
    if raw_traffic is None:
        raise ConfigurationError('EVIDENCE_HOLD: registered source view is unavailable')
    if np.asarray(physical).dtype != np.float64 or np.asarray(occupied).dtype != np.bool_:
        raise ConfigurationError('EVIDENCE_HOLD: pristine physical64 and boolean occupancy required')
    selected = np.asarray(indices)
    if selected.ndim != 1 or selected.dtype.kind not in 'iu':
        raise ConfigurationError('EVIDENCE_HOLD: source indices must be integers')
    source_view = raw_traffic.select(selected)
    physical_rows = np.asarray(physical[selected], dtype=np.float64)
    occupancy_rows = np.asarray(occupied[selected], dtype=np.bool_)
    ids = tuple(str(sample_ids[int(i)]) for i in selected)
    bound = source_view.bind_reference(physical_rows, occupancy_rows, ids)
    return verified_applicability(bound, physical_rows, occupancy_rows, ids)


def _run_empirical_at(
    *,
    eat_cfg: Mapping[str, Any],
    defense_mode: str = "empirical_at",
    x_tensor: torch.Tensor,
    y_np: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    valid_mask_full: np.ndarray | None,
    raw_traffic: Any = None,
    feature_names: tuple[str, ...],
    normalization: Any,
    num_classes: int,
    device: torch.device,
    seed: int,
    checkpoint_dir: Path,
    logger: logging.Logger | None,
    x_physical: np.ndarray,
    sample_ids: Sequence[str],
    split_manifest: Mapping[str, Any],
    class_mapping: Mapping[str, int],
    seed_roles: Mapping[str, int],
    padding_values: Mapping[str, float] | None = None,
    padding_indicator_name: str | None = None,
    projection_config: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Train a differentiable surrogate and generate gatekeeper-filtered EAT samples.

    Sklearn targets remain flat (N,T*F); sequence surrogates see a bijective
    (N,T,F) view of precisely the same ordered coordinates. Attack and clean
    float64 physical buffers are reshaped together, so the gatekeeper checks
    physical packet ownership before accepted examples return to flat target
    layout. Normalization statistics are unchanged (F or T*F entries), and
    attack batches remain bounded at most 256 samples for memory safety.
    """
    # Canonical CICIoMT never infers field applicability from WIN/FLG values.
    canonical = tuple(feature_names) == CICIOMT2024_FIELDS
    if canonical and raw_traffic is None:
        raise ConfigurationError('EVIDENCE_HOLD: EAT requires registered source authority')
    # Custom TRAIN-only augmentation, not the TRADES defender objective. Bind
    # observed rows to the existing manifest before fitting or querying a source.
    expected_attack = RF_EMPIRICAL_GENERATORS.get(defense_mode)
    if expected_attack is not None:
        configured_attack = (eat_cfg.get('attack') or {}).get('name')
        if configured_attack != expected_attack:
            raise ConfigurationError('RF empirical variant and generator objective disagree')
    ids = tuple(map(str, sample_ids))
    if len(ids) != len(x_tensor) or len(set(ids)) != len(ids):
        raise ConfigurationError('EAT requires unique registered sample IDs')
    partitions = [tuple(map(str, split_manifest[key])) for key in
                  ('train_ids', 'validation_ids', 'test_ids')]
    combined = sum(partitions, ())
    if len(combined) != len(ids) or len(set(combined)) != len(ids) or set(combined) != set(ids):
        raise ConfigurationError('EAT registered train/validation/test memberships overlap or differ')
    for indices, expected in zip((train_idx, val_idx), partitions[:2]):
        if (np.asarray(indices).dtype.kind not in 'iu' or np.any(indices < 0)
                or np.any(indices >= len(ids)) or tuple(ids[int(i)] for i in indices) != expected):
            raise ConfigurationError('EAT observed indices differ from registered membership')
    if (tuple(split_manifest['identity']['feature_names']) != feature_names
            or split_manifest['identity']['sample_ids_sha256'] != _digest_strings(ids)):
        raise ConfigurationError('EAT registered feature/sample identity differs')
    if x_physical.dtype != np.float64 or x_physical.shape != tuple(x_tensor.shape):
        raise ConfigurationError('EAT requires pristine physical float64 in the normalized input layout')
    if valid_mask_full is None:
        raise ConfigurationError('EAT requires authoritative packet valid_mask')
    source_seed = int(seed_roles['surrogate'])
    attack_seed = int(seed_roles['attack'])
    torch.manual_seed(source_seed)
    surrogate_cfg_raw = eat_cfg.get("surrogate", eat_cfg.get("surrogate_model", {}))
    if not isinstance(surrogate_cfg_raw, Mapping):
        raise ConfigurationError("empirical_at.surrogate must be a mapping with a registered model name")
    surrogate_cfg = dict(surrogate_cfg_raw)
    surrogate_name = str(surrogate_cfg.get("name", "jmila_surrogate"))
    surrogate_model_cfg: dict[str, Any] = {
        "name": surrogate_name,
        "params": dict(surrogate_cfg.get("params", {})),
        # Infer from registered architecture unless explicitly overridden.
        # A CNN/LSTM/Transformer cannot be silently treated as a flat MLP.
        "requires_flatten": _model_requires_flatten(surrogate_cfg),
    }
    if x_tensor.ndim != 2:
        raise ConfigurationError(
            "Sklearn EAT targets require flattened (N,T*F) inputs"
        )
    feature_count = len(feature_names)
    if feature_count == 0 or x_tensor.shape[1] % feature_count != 0:
        raise ConfigurationError(
            "Cannot reshape EAT samples: target width must be divisible by feature_names"
        )
    packets_per_flow = int(x_tensor.shape[1] // feature_count)
    if packets_per_flow < 1:
        raise ConfigurationError("EAT samples must contain at least one packet")

    # Only tensor topology changes. This is a row-major, bijective reshape:
    # flat[t*F + j] == sequence[t,j]. Neither packet order nor the physical
    # feature schema changes, and reshape does not copy contiguous inputs.
    surrogate_input = (
        x_tensor if surrogate_model_cfg["requires_flatten"]
        else x_tensor.reshape(len(x_tensor), packets_per_flow, feature_count)
    )

    surrogate_wrapper = _build_model(
        surrogate_model_cfg,
        tuple(surrogate_input.shape),
        device=device,
        num_classes=num_classes,
        seed=source_seed,
    )
    if not isinstance(surrogate_wrapper, PyTorchModelWrapper) or not surrogate_wrapper.capabilities.differentiable:
        raise ConfigurationError(
            "empirical_at.surrogate must be a differentiable PyTorch model, for example jmila_surrogate"
        )

    surrogate_training = dict(surrogate_cfg.get("training", {}))
    surrogate_output = checkpoint_dir / "empirical_at_surrogate"
    surrogate_output.mkdir(parents=True, exist_ok=True)
    s_batch_size = int(surrogate_training.get("batch_size", 128))
    if s_batch_size < 1:
        raise ConfigurationError("empirical_at.surrogate.training.batch_size must be >= 1")
    pin = device.type == "cuda"
    generator = torch.Generator().manual_seed(source_seed)
    # Registered partition indices may be read-only NumPy views. Give PyTorch
    # owned long indices so it never borrows a non-writable NumPy buffer.
    train_torch_idx = torch.from_numpy(np.array(train_idx, dtype=np.int64, copy=True))
    val_torch_idx = torch.from_numpy(np.array(val_idx, dtype=np.int64, copy=True))
    surrogate_train_x = surrogate_input[train_torch_idx]
    surrogate_val_x = surrogate_input[val_torch_idx]
    surrogate_train_y = torch.as_tensor(y_np[train_idx], dtype=torch.long)
    surrogate_train_ds = TensorDataset(surrogate_train_x, surrogate_train_y)
    if valid_mask_full is not None:
        surrogate_packet_mask = _validated_packet_mask(
            valid_mask_full, sample_count=len(x_tensor), input_shape=tuple(x_tensor.shape),
            feature_count=len(feature_names),
        )
        # Keep validity aligned with examples when the loader shuffles.
        surrogate_train_ds = TensorDataset(
            surrogate_train_x, surrogate_train_y, surrogate_packet_mask[train_torch_idx]
        )
    surrogate_val_y = torch.as_tensor(y_np[val_idx], dtype=torch.long)
    surrogate_val_ds = (
        TensorDataset(surrogate_val_x, surrogate_val_y, surrogate_packet_mask[val_torch_idx])
        if valid_mask_full is not None and surrogate_wrapper._supports_valid_mask
        else TensorDataset(surrogate_val_x, surrogate_val_y)
    )
    surrogate_train_loader = DataLoader(
        surrogate_train_ds, batch_size=s_batch_size, shuffle=True, generator=generator,
        num_workers=0, pin_memory=pin,
    )
    surrogate_val_loader = DataLoader(
        surrogate_val_ds, batch_size=s_batch_size, shuffle=False, num_workers=0, pin_memory=pin,
    )

    epsilon = float(surrogate_training.get("pgd_epsilon", 0.04))
    configured_alpha = surrogate_training.get("pgd_alpha")
    alpha = epsilon / 4.0 if configured_alpha is None else float(configured_alpha)
    early_stopping_patience_raw = surrogate_training.get("early_stopping_patience", 0)
    early_stopping_patience = None if early_stopping_patience_raw is None else int(early_stopping_patience_raw)
    early_stopping_min_delta = float(surrogate_training.get("early_stopping_min_delta", 0.0))
    early_stopping_monitor = str(surrogate_training.get("early_stopping_monitor", "val_loss"))

    surrogate_mask_fn = _make_endpoint_perturbation_mask_fn(
        feature_names,
        normalization,
        immutable_features=surrogate_training.get("immutable_features"),
    )
    surrogate_summary = train_classifier(
        surrogate_wrapper,
        surrogate_train_loader,
        surrogate_val_loader,
        epochs=int(surrogate_training.get("epochs", 5)),
        lr=float(surrogate_training.get("lr", 1e-3)),
        weight_decay=float(surrogate_training.get("weight_decay", 1e-5)),
        adversarial_training=bool(
            surrogate_training.get("adversarial_training", False)
        ),
        defense_mode=str(surrogate_training.get("defense_mode", "none")),
        pgd_epsilon=epsilon,
        pgd_alpha=alpha,
        pgd_steps=int(surrogate_training.get("pgd_steps", 10)),
        trades_beta=float(surrogate_training.get("trades_beta", 6.0)),
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
        early_stopping_monitor=early_stopping_monitor,
        output_dir=surrogate_output,
        seed=source_seed,
        logger=logger,
        perturbation_mask_fn=surrogate_mask_fn,
    )
    surrogate_checkpoint = surrogate_output / "nids.pt"
    torch.save(
        {
            "model_state": surrogate_wrapper.model.state_dict(),
            "model_family": "pytorch",
            "model_name": surrogate_name,
            "model_params": surrogate_model_cfg["params"],
            "num_classes": int(num_classes),
            "classes": list(range(num_classes)),
            "feature_names": list(feature_names),
            "input_shape": list(surrogate_input.shape[1:]),
            "normalization_mean": normalization.mean,
            "normalization_std": normalization.std,
            "normalization_version": getattr(normalization, "version", "unknown"),
            "seed": source_seed,
            "seed_roles": dict(seed_roles),
            "training_sample_ids": list(partitions[0]),
            "validation_sample_ids": list(partitions[1]),
            "split_manifest_sha256": manifest_hash(split_manifest),
            "dataset_identity": dict(split_manifest['identity']),
            "class_mapping": dict(class_mapping),
            "model_state_sha256": frozen_model_state_sha256(surrogate_wrapper),
            "training_purpose": "empirical_at_surrogate",
        },
        surrogate_checkpoint,
    )
    surrogate_wrapper.model.eval()
    for parameter in surrogate_wrapper.model.parameters():
        parameter.requires_grad_(False)

    augmentation_cfg = dict(eat_cfg.get("augmentation", {}))
    use_training_projection = bool(augmentation_cfg.get("physical_projection", False))
    if use_training_projection and (not canonical or projection_config is None):
        raise ConfigurationError(
            'RF training physical projection requires registered CICIoMT2024 source and dataset settings')
    ratio = float(augmentation_cfg.get("ratio", 0.5))
    if not 0.0 <= ratio <= 1.0:
        raise ConfigurationError("empirical_at.augmentation.ratio must be in [0, 1]")
    filter_realizable = bool(augmentation_cfg.get("filter_realizable", True))
    if not filter_realizable:
        raise ConfigurationError(
            "Empirical AT requires augmentation.filter_realizable=true so unphysical samples are never fitted."
        )
    requested_batch = int(augmentation_cfg.get("batch_size", 256))
    if requested_batch < 1:
        raise ConfigurationError("empirical_at.augmentation.batch_size must be >= 1")
    attack_batch_size = min(requested_batch, 256)
    if requested_batch > 256 and logger:
        logger.warning("Capping EAT attack batches from %d to 256 for memory safety", requested_batch)

    benign_label = int(augmentation_cfg.get("benign_label", eat_cfg.get("benign_label", 0)))
    if not 0 <= benign_label < num_classes:
        raise ConfigurationError(f"EAT benign_label={benign_label} is outside [0, {num_classes - 1}]")
    train_labels = y_np[train_idx]
    malicious_idx = train_idx[train_labels != benign_label]
    requested_count = int(np.ceil(len(malicious_idx) * ratio)) if ratio > 0 else 0
    requested_count = min(requested_count, len(malicious_idx))
    selection_rng = np.random.default_rng(attack_seed)
    selected_idx = (
        np.sort(selection_rng.choice(malicious_idx, size=requested_count, replace=False)).astype(np.int64)
        if requested_count else np.empty((0,), dtype=np.int64)
    )

    selected_applicable = (
        _registered_applicability_for_indices(
            raw_traffic, x_physical, np.asarray(valid_mask_full, dtype=np.bool_),
            ids, selected_idx,
        ) if canonical else None
    )

    attack_cfg = eat_cfg.get("attack", {"name": "pgd", "params": {}})
    if not isinstance(attack_cfg, Mapping):
        raise ConfigurationError("empirical_at.attack must be a mapping with a registered attack name")
    attack_cls, attack_params = _instantiate_attack(
        {}, feature_names,
        target_label=None if str(attack_cfg.get("name", "")).lower() == "trades" else benign_label,
        attack_cfg_override=attack_cfg,
    )
    if not issubclass(attack_cls, FeatureSpaceAttack):
        raise ConfigurationError("Empirical AT requires a feature-space attack such as PGD")
    if getattr(attack_cls, "requires_gradients", False) and not surrogate_wrapper.capabilities.differentiable:
        raise ConfigurationError(f"EAT attack {attack_cls.__name__} requires a differentiable surrogate")
    attack = attack_cls(**attack_params).bind_model(surrogate_wrapper)
    # An additional training-view projection is opt-in. The attack's own
    # lattice finalizer remains unchanged, and the independent gate checks
    # the *post-projector* physical/encoded pair before sklearn sees a row.
    training_projector = None
    projection_counts: Counter[str] = Counter()
    projection_adjusted = 0
    if use_training_projection:
        if attack.final_budget_contract() is None or attack.hard_budget_norm != 'linf':
            raise ConfigurationError('RF training physical projection requires a native Linf generator')
        training_projector, projection_counts = _make_physical_projection_result_fn(
            projection_config, feature_names, normalization, epsilon=float(attack.epsilon))
    if expected_attack is not None and attack.attack_name != expected_attack:
        raise ConfigurationError('RF EAT registered attack mismatches declared variant')
    if getattr(attack, 'attack_name', None) == 'pgd':
        # PGD makes a singleton target-class probe. A one-row EAT batch
        # guarantees exact source attribution even for duplicate clean flows.
        attack_batch_size = 1
    if isinstance(attack, FeatureSpaceAttack):
        discrete_fields = {"PL", "TTL", "WIN"}
        immutable_features = {
            str(name).upper() for name in getattr(attack, "immutable_features", ())
        }
        if finalizer_receipt(attack)['effective'] == 'continuous' and not discrete_fields.issubset(
            immutable_features
        ):
            mutable_discrete = sorted(discrete_fields - immutable_features)
            raise ConfigurationError(
                "Empirical AT cannot attack discrete protocol features without lattice projection; "
                f"select lattice physical_finalizer or mark these features immutable: {mutable_discrete}"
            )

    gatekeeper = UniversalConstraintGatekeeper(
        strict=True,
        normalization_mean=np.asarray(normalization.mean, dtype=np.float32),
        normalization_std=np.asarray(normalization.std, dtype=np.float32),
        padding_values=padding_values,
        padding_indicator_name=padding_indicator_name,
    )
    valid_adversarial: list[np.ndarray] = []
    valid_adversarial_labels: list[np.ndarray] = []
    generated = 0
    accepted_count = 0
    attack_success_count = 0
    unchanged_count = 0  # Gate-admitted physical no-ops (historical diagnostic).
    physical_noop_count = 0  # All unchanged generation attempts, admitted or not.
    changed_count = 0
    violation_counts: dict[str, int] = {}
    generation_counts = ModelQueryCounts()
    inference_costs: list[int] = []
    gradient_costs: list[int] = []
    admitted_ids: list[str] = []
    if logger:
        logger.info(
            "eat.start seed=%d surrogate=%s attack=%s selected=%d batch_size=%d "
            "target_label=%d",
            seed, surrogate_name, attack_cls.__name__, len(selected_idx),
            attack_batch_size, benign_label,
        )

    # The registered normalization is immutable; external torch attack code
    # must receive writable, value-identical statistics instead of its views.
    attack_mean = np.array(normalization.mean, copy=True)
    attack_std = np.array(normalization.std, copy=True)

    for b_start in range(0, len(selected_idx), attack_batch_size):
        batch_indices = selected_idx[b_start : b_start + attack_batch_size]
        x_clean = x_tensor[batch_indices].detach().cpu().numpy().astype(np.float32, copy=False)
        x_clean_phys = x_physical[batch_indices]
        # Keep authoritative clean coordinates in the SAME topology as the
        # surrogate's attack input. This is essential for physical victim-row
        # restoration and independent gatekeeper directional comparisons.
        if tuple(x_clean_phys.shape) != tuple(x_clean.shape):
            raise ConfigurationError("EAT clean physical and normalized shapes differ")
        x_attack = (
            x_clean if surrogate_model_cfg["requires_flatten"]
            else x_clean.reshape(len(x_clean), packets_per_flow, feature_count)
        )
        x_attack_phys = (
            x_clean_phys if surrogate_model_cfg["requires_flatten"]
            else x_clean_phys.reshape(len(x_clean), packets_per_flow, feature_count)
        )
        y_clean = y_np[batch_indices].astype(np.int64, copy=False)
        batch_kwargs: dict[str, Any] = {
            "seed": int(attack_seed + b_start),
            "target_label": benign_label,
            "normalization_mean": attack_mean,
            "normalization_std": attack_std,
            # The gate's pristine reference is never lent to an attack. This
            # bounded physical64 copy prevents a plugin redefining clean truth.
            "_clean_authoritative_physical": x_attack_phys.copy(),
        }
        batch_valid_mask = None
        if valid_mask_full is not None:
            batch_valid_mask = np.asarray(valid_mask_full, dtype=bool)[batch_indices]
            batch_kwargs["valid_mask"] = batch_valid_mask
        batch_applicable = (
            selected_applicable[b_start:b_start + len(batch_indices)]
            if selected_applicable is not None else None
        )
        if batch_applicable is not None:
            batch_kwargs["_source_applicable"] = batch_applicable
            
        # for feature space attacks that works on raw physical features, we need to pass the physical features to the attack
        physical_feature_attack = bool(getattr(attack, "operates_on_physical_features", False))
        attack_generation_input = (
            np.array(
                x_attack_phys,
                dtype=np.float64,
                copy=True,
                order="C",
            )
            if physical_feature_attack
            else x_attack
        )    
        
        # Attribute each observed model forward to registered source rows.
        # Full forwards charge every row. Smaller probes must exactly match
        # unique pristine rows; otherwise ID attribution is not established.
        inference_per_row = np.zeros(len(batch_indices), dtype=np.int64)
        gradient_per_row = np.zeros(len(batch_indices), dtype=np.int64)

        def observe_forward(_module: torch.nn.Module, args: tuple[Any, ...]) -> None:
            inp = args[0]
            if not isinstance(inp, torch.Tensor) or inp.ndim != x_attack.ndim:
                raise ConfigurationError('EAT model query has incompatible input topology')
            if len(inp) == len(batch_indices):
                rows = np.arange(len(batch_indices), dtype=np.int64)
            else:
                probes = inp.detach().cpu().numpy().reshape(len(inp), -1)
                clean_rows = x_attack.reshape(len(batch_indices), -1)
                matches = (probes[:, None, :] == clean_rows[None, :, :]).all(axis=-1)
                if not np.all(matches.sum(axis=1) == 1):
                    raise ConfigurationError('EAT cannot attribute adaptive model queries to unique source IDs')
                rows = np.argmax(matches, axis=1)
            costs = (gradient_per_row if torch.is_grad_enabled() and inp.requires_grad
                     else inference_per_row)
            np.add.at(costs, rows, 1)

        handle = surrogate_wrapper.model.register_forward_pre_hook(observe_forward)
        try:
            with ModelQueryMeter(surrogate_wrapper) as meter, surrogate_wrapper.attack_mask_context(batch_valid_mask):
                result = attack.generate(attack_generation_input, y_clean, **batch_kwargs)
        finally:
            handle.remove()
        if (int(inference_per_row.sum()) != meter.counts.inference_records
                or int(gradient_per_row.sum()) != meter.counts.gradient_forward_records
                or meter.counts.feature_records):
            raise ConfigurationError('EAT source-attributed costs differ from observed model forwards')
        generation_counts.add(meter.counts)
        inference_costs.extend(inference_per_row.tolist())
        gradient_costs.extend(gradient_per_row.tolist())
        if result.adversarial is None or result.raw_adversarial is not None:
            raise ConfigurationError("EAT feature-space attack must return result.adversarial")
        x_adv = _as_numpy(result.adversarial).astype(np.float32, copy=False)
        if x_adv.shape != x_attack.shape:
            raise ConfigurationError(
                f"EAT attack {attack_cls.__name__} changed surrogate shape "
                f"{x_attack.shape} -> {x_adv.shape}"
            )
        result_names = tuple(result.feature_names or feature_names)
        if result_names != feature_names:
            raise ConfigurationError("EAT attack output feature schema differs from the target dataset")

        physical_candidate = result.authoritative_physical
        if training_projector is not None:
            # Never let the post-generator projector conceal a forged or
            # inconsistent physical/normalized pair. The attack finalizer must
            # first have produced a canonical, source-bound candidate.
            if physical_candidate is None:
                raise ConfigurationError('EAT generator has no authoritative physical64 candidate')
            previous_physical = _as_numpy(physical_candidate)
            if previous_physical.dtype != np.float64 or previous_physical.shape != x_attack_phys.shape:
                raise ConfigurationError('EAT generator physical64 candidate layout mismatch')
            encoded = encode_normalized32(previous_physical, feature_names,
                                          normalization.mean, normalization.std)
            if not np.array_equal(encoded, x_adv):
                raise ConfigurationError('EAT generator physical and normalized candidates disagree')
            projected = training_projector(
                x_adv, x_attack, physical=x_attack_phys,
                valid_mask=batch_valid_mask, applicable=batch_applicable)
            projected_x = _as_numpy(projected.adversarial)
            projection_adjusted += int(np.any(
                projected_x.reshape(len(x_clean), -1) != x_adv.reshape(len(x_clean), -1),
                axis=1).sum())
            x_adv = projected_x.astype(np.float32, copy=False)
            physical_candidate = projected.authoritative_physical

        gate = gatekeeper.validate(
            x_adv,
            feature_names,
            valid_mask=batch_valid_mask,
            source_applicable=batch_applicable,
            authoritative_physical=physical_candidate,  # Authoritative post-projector physical64
            original_physical=x_attack_phys,                       # Pristine baseline in surrogate layout
            attack_budget=attack.final_budget_contract(),
            budget_normalization_mean=np.asarray(normalization.mean, dtype=np.float32),
            budget_normalization_std=np.asarray(normalization.std, dtype=np.float32),
        )
        accepted = np.asarray(gate.accepted, dtype=bool).copy()
        # Do not silently augment sklearn TRAIN with an accepted clean no-op.
        if canonical and physical_candidate is None:
            raise ConfigurationError('EVIDENCE_HOLD: EAT missing finalized physical64 candidate')
        if physical_candidate is not None:
            candidate = _as_numpy(physical_candidate)
            if candidate.shape != x_attack_phys.shape or candidate.dtype != np.float64:
                raise ConfigurationError('EAT finalized physical64 candidate layout mismatch')
            changed = np.any(candidate.reshape(len(x_clean), -1) !=
                             x_attack_phys.reshape(len(x_clean), -1), axis=1)
        else:
            changed = np.any(x_adv.reshape(len(x_clean), -1) !=
                             x_attack.reshape(len(x_clean), -1), axis=1)
        # Physical no-op is counted independently from gate acceptance.
        physical_noop_count += int((~changed).sum())
        unchanged_count += int((accepted & ~changed).sum())
        changed_count += int(changed.sum())
        accepted &= changed
        if result.intrinsic_feasible_mask is not None:
            intrinsic = np.asarray(result.intrinsic_feasible_mask)
            if intrinsic.dtype != np.bool_ or intrinsic.shape != accepted.shape:
                raise ConfigurationError("EAT intrinsic_feasible_mask must have boolean (B,) shape")
            if len(intrinsic) != len(accepted):
                raise ConfigurationError("Attack intrinsic_feasible_mask length does not match generated batch")
            accepted &= intrinsic

        generated += len(x_adv)
        accepted_count += int(accepted.sum())
        if result.success_mask is not None:
            attack_success_count += int(np.asarray(_as_numpy(result.success_mask), dtype=bool).sum())
        for violation in gate.violations:
            violation_counts[violation.rule] = violation_counts.get(violation.rule, 0) + int(
                len(np.unique(np.asarray(violation.indices, dtype=np.int64)))
            )
        if accepted.any():
            admitted_ids.extend(ids[int(i)] for i in batch_indices[accepted])
            # The sklearn target ONLY receives (N,T*F). Reshape after oracle
            # validation, preserving the exact float32 coordinate encoding.
            # Boolean indexing already allocates its necessary output buffer.
            x_adv_target = (
                x_adv.reshape(x_clean.shape) if x_adv.ndim == 3 else x_adv
            )
            if x_adv_target.shape != x_clean.shape:
                raise ConfigurationError("EAT output does not match flat sklearn target shape")
            valid_adversarial.append(x_adv_target[accepted])
            # Keep the original malicious label when robustifying the target NIDS.
            valid_adversarial_labels.append(y_clean[accepted].copy())
        if logger:
            logger.debug(
                "eat.batch seed=%d batch=%d:%d generated=%d accepted=%d success=%d",
                seed, b_start, b_start + len(batch_indices), len(x_adv),
                int(accepted.sum()),
                int(np.asarray(_as_numpy(result.success_mask), dtype=bool).sum())
                if result.success_mask is not None else 0,
            )
        del result, x_adv, x_clean

    if valid_adversarial:
        adversarial_x = np.vstack(valid_adversarial).astype(np.float32, copy=False)
        adversarial_y = np.concatenate(valid_adversarial_labels).astype(np.int64, copy=False)
    else:
        adversarial_x = np.empty((0, *tuple(x_tensor.shape[1:])), dtype=np.float32)
        adversarial_y = np.empty((0,), dtype=np.int64)

    stats = {
        "eat_surrogate_trained": 1.0,
        "eat_samples_selected": float(len(selected_idx)),
        "eat_samples_generated": float(generated),
        "eat_samples_realizable": float(accepted_count),
        "eat_samples_physically_changed": float(changed_count),
        "eat_samples_accepted_unchanged": float(unchanged_count),
        "eat_samples_physical_noop": float(physical_noop_count),
        "eat_samples_rejected": float(generated - accepted_count - physical_noop_count),
        # An empty selected cohort has no scientifically defined admission yield.
        "eat_realizability_rate": float(accepted_count / generated) if generated else float('nan'),
        # KL maximization has no targeted class-success predicate.
        "eat_surrogate_attack_success_count": (
            float(attack_success_count) if attack.attack_name == 'pgd' else float('nan')
        ),
        "eat_surrogate_fit_loss": float(surrogate_summary.train_loss),
        "eat_surrogate_validation_loss": float(surrogate_summary.validation_loss or 0.0),
    }
    stats.update(generation_counts.metrics('eat_surrogate_generation'))
    if use_training_projection:
        for reason, count in projection_counts.items():
            stats[f'eat_training_projection_rows_{reason}'] = float(count)
        stats['eat_training_projection_rows_adjusted'] = float(projection_adjusted)
    evidence = {
        'method': 'custom_empirical_augmentation',
        'defense_mode': defense_mode,
        'generator_attack_name': attack.attack_name,
        'generator_objective': (
            'targeted_surrogate_cross_entropy_to_benign' if attack.attack_name == 'pgd'
            else 'surrogate_clean_to_perturbed_kl_maximization'
        ),
        'generator_settings': {
            'epsilon': float(attack.epsilon), 'alpha': float(attack.alpha),
            'steps': int(attack.steps),
            'targeted': bool(getattr(attack, 'targeted', False)),
            'target_label': benign_label if attack.attack_name == 'pgd' else None,
            'physical_finalizer': finalizer_receipt(attack),
            # TRADESAttack accepts beta for its shared interface; this inner KL
            # generator never uses it to update RF or to weight its KL ascent.
            'trades_beta_constructor_value_not_used': (
                float(attack.trades_beta) if attack.attack_name == 'trades' else None
            ),
        },
        'surrogate_training_defense_mode': str(surrogate_training.get('defense_mode', 'none')),
        'surrogate_training_trades_beta': (
            float(surrogate_training.get('trades_beta', 6.0))
            if str(surrogate_training.get('defense_mode', 'none')) == 'trades' else None
        ),
        'surrogate_reported_success_scope': (
            'pre_finalizer_surrogate_target_prediction' if attack.attack_name == 'pgd'
            else None
        ),
        'rf_outer_objective': 'supervised_tree_fit_on_clean_plus_admitted_train',
        'rf_trades_beta_weighted_outer_loss': False,
        'augmentation_training_physical_projection': {
            'enabled': use_training_projection,
            'policy': FINALIZER_VERSION if use_training_projection else None,
            'stage': 'post_generation_once_before_independent_gatekeeper' if use_training_projection else None,
            'gatekeeper_admission': False,
            'row_counts': dict(projection_counts),
            'rows_adjusted_from_generator': projection_adjusted,
        },
        'population_counts': {
            'eligible_malicious_train': int(len(malicious_idx)),
            'selected': int(len(selected_idx)), 'attempted': int(generated),
            'physically_changed': int(changed_count), 'physical_noop': int(physical_noop_count),
            'rejected': int(generated - accepted_count - physical_noop_count),
            'admitted': int(accepted_count),
            'surrogate_reported_success': (
                int(attack_success_count) if attack.attack_name == 'pgd' else None
            ),
        },
        'surrogate_model_state_sha256': frozen_model_state_sha256(surrogate_wrapper),
        'seed_roles': dict(seed_roles),
        'split_manifest_sha256': manifest_hash(split_manifest),
        'training_sample_ids': list(partitions[0]), 'validation_sample_ids': list(partitions[1]),
        'selected_sample_ids': [ids[int(i)] for i in selected_idx],
        'accepted_sample_ids': admitted_ids,
        'surrogate_checkpoint_sha256': _file_sha256(surrogate_checkpoint),
        'surrogate_inference_costs': inference_costs,
        'surrogate_gradient_forward_costs': gradient_costs,
        'generation_counts': generation_counts.metrics('surrogate'),
    }
    (checkpoint_dir / 'empirical_at_provenance.json').write_text(json.dumps(evidence, indent=2))
    for rule, count in sorted(violation_counts.items()):
        stats[f"eat_violation_{rule}"] = float(count)
    if logger:
        logger.info(
            "[Seed %d] EAT generated %d adversarial samples; %d passed realizability checks (RR=%.2f%%)",
            seed, generated, accepted_count, 100.0 * stats["eat_realizability_rate"],
        )
    return adversarial_x, adversarial_y, stats
