"""Surrogate-distilled packet Transformer-GAN, adapted from Laudanna et al.

The original NIDS Model2 uses Transformer G/D, pooled sequence context,
MSE for G, and classifier-aligned D. Its 2-dimensional generator output and
precise MSE target do not define a six-field packet reconstruction. This
variant uses a context-aware per-packet residual head and a benign-target MSE
through a Transformer discriminator trained to imitate an independent frozen
surrogate (the established MalGAN/IDSGAN mechanism). It is NOT exact Model2.

Only authorized TRAIN samples fit the generator; no frozen-target feedback,
TEST-based selection, or surrogate gradients are used. Physical feasibility
is enforced separately by the registered physical finalizer and gatekeeper.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Mapping, Sequence
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from attacks.base import FeatureSpaceAttack
from attacks.result import AttackResult
from core.registry import register_attack
from core.dual_representation import encode_normalized32
from core.exceptions import ConfigurationError
from core.seed_roles import role_seed
from data.ciciomt2024_source import verified_applicability
from models.wrapper import PyTorchModelWrapper
from orchestrator.runner import seed_everything
from runtime import checkpoints, factory
from runtime.experiment import ExperimentStore
from attacks.provenance import (
    authorized_attack_training_indices,
    trained_generator_provenance,
    verify_generator_artifact_provenance,
)
from orchestrator.device import configure_process_device


def _safe_padding_mask(
    valid_mask: torch.Tensor | None, shape: tuple[int, int], device: torch.device
) -> torch.Tensor | None:
    """Hide padding from attention without producing NaNs for empty sequences.

    A Transformer cannot attend over zero keys. For a wholly padded flow, expose
    one harmless key to attention; the caller subsequently zeroes its outputs.
    Real packet ownership remains the job of the perturbation mask and finalizer.
    """
    if valid_mask is None:
        return None
    valid = torch.as_tensor(valid_mask, device=device)
    if valid.dtype != torch.bool or tuple(valid.shape) != shape:
        raise ValueError(f"valid_mask must be boolean with shape {shape}")
    safe = valid.clone()
    empty = ~safe.any(dim=1)
    safe[empty, 0] = True
    return ~safe


class _TransformerGenerator(nn.Module):
    """Map clean packets plus per-token Gaussian noise back to packet features.

    Both projections derive their widths from ``num_features``. There is no
    causal mask: this is a full-flow perturbation, not an autoregressive model.
    A final unconstrained linear head is intentional; protocol constraints are
    enforced by the framework rather than a potentially incorrect activation.
    """

    def __init__(
        self,
        num_features: int,
        model_dim: int,
        num_heads: int,
        num_layers: int,
        noise_dim: int,
        feedforward_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.noise_dim = noise_dim
        self.input_projection = nn.Linear(num_features + noise_dim, model_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim or 4 * model_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        # Original Table 6 pools the whole sequence before the output head.
        # Preserve its global context, but decode one output per packet to keep
        # the registered 20x6 topology and original packet order intact.
        self.output_projection = nn.Sequential(
            nn.Linear(model_dim * 2, 32), nn.ReLU(), nn.Linear(32, num_features)
        )
        nn.init.zeros_(self.output_projection[-1].weight)
        nn.init.zeros_(self.output_projection[-1].bias)

    def forward(
        self,
        clean: torch.Tensor,
        z: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if clean.ndim != 3 or clean.shape[-1] != self.num_features:
            raise ValueError("clean must have shape [batch, time, num_features]")
        if z.shape != (*clean.shape[:2], self.noise_dim):
            raise ValueError("z must have shape [batch, time, noise_dim]")
        if clean.dtype != torch.float32 or z.dtype != torch.float32:
            raise TypeError("Generator inputs must use normalized float32")
        padding = _safe_padding_mask(valid_mask, clean.shape[:2], clean.device)
        hidden = self.input_projection(torch.cat((clean, z), dim=-1))
        hidden = self.encoder(hidden, src_key_padding_mask=padding)
        if valid_mask is None:
            pooled = hidden.mean(dim=1)
        else:
            weights = valid_mask[..., None].to(hidden.dtype)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        context = pooled[:, None, :].expand_as(hidden)
        delta = self.output_projection(torch.cat((hidden, context), dim=-1))
        if valid_mask is not None:
            delta = delta.masked_fill(~valid_mask[..., None], 0.0)
        return clean + delta


class _TransformerDiscriminator(nn.Module):
    """Score a whole flow with bidirectional attention and temporal mean pooling.

    The output is a raw logit with shape [batch, 1]. Padded time steps do not
    enter the mean; otherwise varying amounts of padding would become an
    accidental discriminator shortcut instead of meaningful traffic evidence.
    """

    def __init__(
        self, num_features: int, model_dim: int, num_heads: int, num_layers: int,
        feedforward_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.input_projection = nn.Linear(num_features, model_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim or 4 * model_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.output_projection = nn.Linear(model_dim, 1)

    def forward(
        self, x: torch.Tensor, valid_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.num_features:
            raise ValueError("Discriminator expects [batch, time, num_features]")
        padding = _safe_padding_mask(valid_mask, x.shape[:2], x.device)
        hidden = self.encoder(
            self.input_projection(x), src_key_padding_mask=padding
        )
        if valid_mask is None:
            pooled = hidden.mean(dim=1)
        else:
            weights = valid_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        return self.output_projection(pooled)


def _sequence_shape(shape: tuple[int, ...], num_features: int) -> tuple[int, int, int]:
    """Derive token topology from dimensions alone, without allocating memory."""
    if not shape or len(shape) not in (2, 3) or shape[0] < 1:
        raise ValueError("Expected nonempty [batch, width] or [batch, time, features]")
    if num_features < 1 or shape[-1] % num_features or (len(shape) == 3 and shape[1] < 1):
        raise ValueError("Model width or time dimension does not match feature_names")
    if len(shape) == 3 and shape[-1] != num_features:
        raise ValueError("Sequence feature width does not match feature_names")
    return (shape[0], shape[-1] // num_features if len(shape) == 2 else shape[1], num_features)


def _plain_config(value: Any) -> Any:
    """Convert Hydra-style nested mappings to plain checkpoint-safe values."""
    if isinstance(value, Mapping):
        return {str(key): _plain_config(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_plain_config(item) for item in value]
    return value


def _save_checkpoint(destination: Path, payload: dict[str, Any]) -> None:
    """Publish a new seed-specific checkpoint without replacing owner artifacts."""
    if destination.exists():
        raise FileExistsError(f"Generator already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".tmp-{uuid4().hex}")
    try:
        torch.save(payload, temporary)
        # Atomic exclusive publication: no partial destination is visible and
        # existing owner artifacts are never replaced.
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


@register_attack("transformer_gan")
class TransformerGANAttack(FeatureSpaceAttack):
    """Checkpointed source-conditional Transformer with surrogate-aligned loss."""

    attack_name = "transformer_gan"
    operates_on_physical_features = False
    query_based = False
    requires_gradients = False

    def __init__(
        self,
        *,
        model_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        noise_dim: int = 32,
        feedforward_dim: int | None = None,
        loss_config: Mapping[str, Any] | None = None,
        categorical_schema: Mapping[str, Any] | None = None,
        feature_names: Sequence[str] = (),
        immutable_features: Sequence[str] = (),
        clip_ranges: Mapping[str, tuple[float, float]] | None = None,
        physical_finalizer: str = "auto",
        seed: int | None = None,
        device: str = "auto",
        checkpoint: str | None = None,
        config: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if feedforward_dim is not None and int(feedforward_dim) < 1:
            raise ValueError("feedforward_dim must be positive")
        if min(model_dim, num_heads, num_layers, noise_dim) <= 0:
            raise ValueError("Transformer dimensions, layer count and noise_dim must be > 0")
        if model_dim % num_heads:
            raise ValueError("model_dim must be divisible by num_heads")
        # Hydra exposes YAML dictionaries as DictConfig, which implements
        # Mapping rather than dict. Copy them so the plugin keeps a stable,
        # ordinary Python configuration without inventing loss/schema logic.
        if loss_config is not None and not isinstance(loss_config, Mapping):
            raise TypeError("loss_config must be a mapping")
        if categorical_schema is not None and not isinstance(categorical_schema, Mapping):
            raise TypeError("categorical_schema must be a mapping")

        names = tuple(str(name).upper() for name in feature_names)
        immutable = tuple(str(name).upper() for name in immutable_features)
        if len(set(names)) != len(names):
            raise ValueError("feature_names must contain unique entries")
        if names and (set(immutable) - set(names)):
            raise ValueError("immutable_features contains names outside feature_names")

        budget_mode = str(kwargs.get("budget_mode", "native"))
        super().__init__(
            feature_names=names,
            immutable_features=immutable,
            clip_ranges=dict(clip_ranges or {}),
            physical_finalizer=physical_finalizer,
            budget_mode=budget_mode,
        )

        self.model_dim = int(model_dim)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.noise_dim = int(noise_dim)
        self.feedforward_dim = 4 * self.model_dim if feedforward_dim is None else int(feedforward_dim)
        self.loss_config = _plain_config(loss_config or {})
        self.categorical_schema = _plain_config(categorical_schema or {})
        self.feature_names = names
        self.immutable_features = immutable
        # An explicit constructor seed pins the training artifact. Otherwise
        # infer the worker seed from generate()'s first batch; later batches
        # advance the noise seed without changing the loaded checkpoint.
        self._configured_checkpoint_seed = None if seed is None else int(seed)
        self.seed = 42 if seed is None else int(seed)
        self.device_name = str(device)
        self.checkpoint = checkpoint
        self.config = config
        self._generator: _TransformerGenerator | None = None
        self._loaded_checkpoint: Path | None = None
        self._checkpoint_normalization: tuple[np.ndarray, np.ndarray] | None = None

    def _device(self) -> torch.device:
        if self.device_name == "auto":
            attached = getattr(getattr(self, "model", None), "device", "cpu")
            device = torch.device(attached or "cpu")
        else:
            device = torch.device(self.device_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"Requested GPU is unavailable: {device}")
        return device

    def _checkpoint_path(self, seed: int | None = None) -> Path:
        """Resolve training's fixed seed or evaluation's first batch seed.

        EvaluationEngine increments its RNG seed for successive batches. The
        first batch selects the trained checkpoint; later batches vary noise
        but must not silently swap model weights.
        """
        root = "runs" if self.config is None else str(self.config.get("output_dir", "runs"))
        template = self.checkpoint or str(
            Path(root) / "checkpoints" / "transformer_gan_seed{seed}.pt"
        )
        selected_seed = self.seed if seed is None else int(seed)
        return Path(str(template).format(seed=selected_seed)).expanduser()

    def _load_generator(
        self,
        num_features: int | None,
        device: torch.device,
        *,
        checkpoint_seed: int | None = None,
    ) -> _TransformerGenerator:
        """Load once, recover dataset feature order, and pin the seed artifact.

        Like amd_gan.yaml, this attack config need not hardcode feature_names.
        Its trusted schema is the checkpoint metadata written during training.
        """
        if self._generator is not None:
            if num_features is not None and self._generator.num_features != num_features:
                raise ValueError("Generator feature width changed across evaluation batches")
            return self._generator.to(device).eval()

        path = self._checkpoint_path(checkpoint_seed)
        if not path.is_file():
            raise FileNotFoundError(
                f"Transformer-GAN checkpoint missing: {path}; run train_attack using the same attack.checkpoint template"
            )
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("attack_name") != self.attack_name:
            raise ValueError("Checkpoint is not a Transformer-GAN artifact")
        verify_generator_artifact_provenance(payload, getattr(self, 'expected_provenance', None))
        if payload.get("format_version") != 2 or payload.get("training_complete") is not True:
            raise RuntimeError(
                "Transformer-GAN checkpoint is incomplete or incompatible; retrain with the configured loss"
            )
        trained_width = int(payload["num_features"])
        if num_features is not None and trained_width != num_features:
            raise ValueError("Checkpoint feature width disagrees with model input")
        names = tuple(str(name).upper() for name in payload["feature_names"])
        if not names or len(names) != trained_width or len(set(names)) != len(names):
            raise ValueError("Checkpoint contains an invalid feature schema")
        if self.feature_names and names != self.feature_names:
            raise ValueError("Checkpoint feature order disagrees with attack configuration")
        if not self.feature_names:
            self.feature_names = names
        num_features = trained_width
        expected = (self.model_dim, self.num_heads, self.num_layers,
                    self.noise_dim, self.feedforward_dim)
        actual = tuple(int(payload[k]) for k in (
            "model_dim", "num_heads", "num_layers", "noise_dim"
        )) + (int(payload.get("feedforward_dim", 4 * int(payload["model_dim"]))),)
        if expected != actual:
            raise ValueError("Transformer hyperparameters disagree with checkpoint")

        generator = _TransformerGenerator(
            num_features, self.model_dim, self.num_heads,
            self.num_layers, self.noise_dim, self.feedforward_dim,
        )
        generator.load_state_dict(payload["generator_state"], strict=True)
        self._generator = generator.to(device).eval()
        self._loaded_checkpoint = path
        self._checkpoint_normalization = (
            np.asarray(payload["normalization_mean"], dtype=np.float64).reshape(-1),
            np.asarray(payload["normalization_std"], dtype=np.float64).reshape(-1),
        )
        return self._generator

    def generate(self, x: Any, y: Any, **kwargs: Any) -> AttackResult:
        """Produce masked float32 proposals plus unchanged physical float64 truth.

        The physical baseline is NEVER reconstructed from normalized floats.
        Instead, the inherited feature-space wrapper projects the candidate
        against that authoritative baseline before the evaluator scores it.
        Success is not guessed: the evaluation engine computes actual evasion.
        """
        if isinstance(x, torch.Tensor):
            if x.dtype != torch.float32:
                raise TypeError("Model input must be normalized torch.float32")
            input_shape = tuple(x.shape)
        else:
            arr = np.asarray(x)
            if arr.dtype != np.float32:
                raise TypeError("Model input must be normalized np.float32")
            input_shape = tuple(arr.shape)

        device = self._device()
        # The evaluation registry does not have to inject feature_names; the
        # checkpoint is the source of truth when YAML omits that optional key.
        # Resolve only once: later batch seeds affect z, never the checkpoint.
        seed = int(kwargs.get("seed", self.seed))
        generator = self._load_generator(
            len(self.feature_names) if self.feature_names else None,
            device,
            checkpoint_seed=(
                self._configured_checkpoint_seed
                if self._configured_checkpoint_seed is not None else seed
            ),
        )
        clean = torch.as_tensor(x, dtype=torch.float32, device=device)
        sequences = clean.reshape(_sequence_shape(input_shape, len(self.feature_names)))
        if tuple(sequences.shape[1:]) != (20, 6):
            raise ConfigurationError("Registered attack requires first-20 six-field packets")
        if kwargs.get("_source_applicable") is None:
            raise ConfigurationError("Authoritative per-packet applicability is required")
        if y is not None and len(y) != len(sequences):
            raise ValueError("Input batches and label batches must have the same length")
        valid = kwargs.get("valid_mask")
        valid_tensor = None
        if valid is None:
            raise ConfigurationError("Authoritative occupancy is required")
        # The registered occupancy mask is immutable source evidence.
        # Give PyTorch independent storage without changing mask values.
        if isinstance(valid, np.ndarray):
            valid = valid.copy()
        valid_tensor = torch.as_tensor(valid, device=device)
        if valid_tensor.dtype != torch.bool or tuple(valid_tensor.shape) != sequences.shape[:2]:
            raise ValueError("valid_mask must have shape [batch, time] and boolean dtype")

        # Query the framework's victim ownership mask on the ORIGINAL model
        # layout; reshape only AFTER checking that every coordinate is covered.
        mean = kwargs.get("normalization_mean")
        std = kwargs.get("normalization_std")
        if (mean is None) != (std is None):
            raise ValueError("normalization_mean and normalization_std must be paired")

        # Check numerical compatibility before applying a surrogate-trained G.
        # A generator fitted in the surrogate's normalized space must receive
        # the same registered normalization at inference. Fail closed rather
        # than quietly changing the numerical meaning of learned weights.
        if mean is None or std is None or self._checkpoint_normalization is None:
            raise ValueError("Transformer-GAN requires registered normalization")
        fitted_mean, fitted_std = self._checkpoint_normalization
        if (np.asarray(mean).reshape(-1).shape != fitted_mean.shape or
                np.asarray(std).reshape(-1).shape != fitted_std.shape or
                not np.array_equal(np.asarray(mean).reshape(-1).astype(np.float32), fitted_mean.astype(np.float32)) or
                not np.array_equal(np.asarray(std).reshape(-1).astype(np.float32), fitted_std.astype(np.float32))):
            raise ConfigurationError("Target and surrogate normalizers differ: cross-normalizer adapter not qualified")
        perturbable = self.victim_packet_perturbation_mask(
            clean,
            self.feature_names,
            normalization_mean=mean,
            normalization_std=std,
            valid_mask=kwargs.get("valid_mask"),
            source_applicable=kwargs.get("_source_applicable"),
        )

        mask = torch.as_tensor(perturbable, device=device, dtype=torch.float32)
        if mask.numel() != clean.numel():
            raise ValueError("victim_packet_perturbation_mask returned an invalid shape")
        mask = mask.reshape_as(sequences)
        if not torch.isfinite(mask).all() or not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("victim packet mask must contain only finite 0/1 values")

        # The victim-packet mask does not necessarily protect named protocol
        # columns (see PGD's separate immutable_feature_mask). Enforce both.
        protected = set(self.immutable_features) | {"DIR", "FLG"}
        mutable_columns = torch.tensor(
            [name not in protected for name in self.feature_names],
            dtype=torch.float32, device=device,
        )
        mask = mask * mutable_columns.view(1, 1, -1)
        if y is not None:
            labels = torch.as_tensor(y, device=device)
            if labels.ndim != 1:
                raise ValueError("Class labels must be one-dimensional")
            mask = mask * (labels != 0).view(-1, 1, 1)
        if valid_tensor is not None:
            mask = mask * valid_tensor.unsqueeze(-1)

        rng = torch.Generator(device=device)
        rng.manual_seed(seed)
        with torch.inference_mode():
            z = torch.randn(
                *sequences.shape[:2], self.noise_dim,
                device=device, dtype=torch.float32, generator=rng,
            )
            x_clean = sequences
            x_raw = generator(x_clean, z, valid_mask=valid_tensor)
            if x_raw.shape != x_clean.shape or not torch.isfinite(x_raw).all():
                raise RuntimeError("Generator produced invalid candidate dimensions or values")
            # Dynamic constraint mask in model space: immutable coordinates and
            # padding are exactly clean, independent of the generator output.
            x_adv = x_clean + mask * (x_raw - x_clean)
            adversarial = x_adv.reshape(input_shape).clone()

        return AttackResult(
            adversarial=adversarial,
            feature_names=self.feature_names,
            queries=np.zeros(len(sequences), dtype=np.int64),
            metadata={
                "attack": self.attack_name,
                "generation_seed": seed,
                "checkpoint_path": str(self._loaded_checkpoint),
                "candidate_domain": "normalized_float32",
                "physical_authority": "original_float64_pending_base_projection",
            },
        )

    @classmethod
    def train(
        cls,
        *,
        config: Mapping[str, Any],
        seed: int,
        gpu: str,
        logger: logging.Logger | None = None,
    ) -> Mapping[str, float]:
        """Fit detector-aligned G/D with authorized TRAIN data and surrogate.

        The frozen evaluation target is never instantiated or queried here.
        The surrogate is independent and frozen: its probability outputs train
        D, while G optimizes the benign MSE through D (MalGAN/IDSGAN adaptation).
        The canonical packet field masks remain authoritative during updates.
        """
        cfg = factory._cfg(config)
        surrogate_cfg = dict(cfg.get("surrogate_model") or {})
        if not surrogate_cfg or not surrogate_cfg.get("enabled", True):
            raise ConfigurationError("Transformer-GAN requires an independent surrogate")
        if not surrogate_cfg.get("checkpoint"):
            raise ConfigurationError("Surrogate checkpoint must be registered")
        device = configure_process_device(gpu).torch_device
        seed_everything(int(seed))
        cfg["model"] = dict(surrogate_cfg)
        factory._inject_dynamic_dataset_shape(cfg)
        dataset_cfg = dict(cfg["dataset"])
        dataset = factory._instantiate_dataset(cfg, seed)
        names = tuple(str(v).upper() for v in dataset.feature_names)
        if names != ("PL", "IAT", "DIR", "WIN", "FLG", "TTL"):
            raise ConfigurationError("Expected canonical six packet fields")
        store = ExperimentStore(cfg["experiment_dir"], dataset=dataset_cfg["name"])
        source_seed = role_seed(cfg, "surrogate", seed)
        surrogate_path = store.model_path(
            surrogate_cfg["name"], "none", source_seed, role="surrogates"
        )
        store.validate_template(
            surrogate_cfg["checkpoint"], surrogate_path, source_seed, role="surrogate_model"
        )
        store.require("model", surrogate_path, seed=source_seed)
        metadata = checkpoints._load_checkpoint_metadata(surrogate_path)
        norm = checkpoints._normalization_from_checkpoint(
            metadata, names, role="surrogate model"
        )
        physical, labels = dataset.raw_arrays()
        labels = np.asarray(labels, dtype=np.int64)
        if np.asarray(physical).dtype != np.float64:
            raise TypeError("TRAIN source must be canonical physical float64")
        permitted = authorized_attack_training_indices(
            dataset, labels, cfg, seed, role="surrogate_model"
        )
        attack_cfg = dict(cfg["attack"])
        attack_cfg.update(dict(attack_cfg.pop("params", {}) or {}))
        max_train = int(attack_cfg.get("max_train_flows", 4096))
        if max_train < 2:
            raise ValueError("max_train_flows must be at least two")
        benign = permitted[labels[permitted] == 0]
        malicious = permitted[labels[permitted] != 0]
        if len(benign) < 1 or len(malicious) < 1:
            raise ValueError("TRAIN split requires benign and malicious examples")
        rng = np.random.default_rng(int(seed))
        # Fixed, target-independent source selection; balance detector examples
        # without touching VAL/TEST membership or TARGET outcomes.
        n_bad = min(len(malicious), (max_train + 1) // 2)
        n_good = min(len(benign), max_train - n_bad)
        selected = np.concatenate((
            rng.choice(malicious, size=n_bad, replace=False),
            rng.choice(benign, size=n_good, replace=False),
        ))
        rng.shuffle(selected)
        selected_physical = np.asarray(physical[selected], dtype=np.float64)
        selected_ids = [str(dataset.sample_ids[int(i)]) for i in selected]
        occupancy = np.asarray(dataset.valid_mask)[selected]
        if occupancy.dtype != np.bool_ or occupancy.shape != (len(selected), 20):
            raise ValueError("Authoritative occupancy must have shape (N,20)")
        view = getattr(dataset, "raw_traffic", None)
        if view is None:
            raise ConfigurationError("Authoritative TRAIN raw-source view is required")
        applicable = np.empty((len(selected), 20, len(names)), dtype=np.bool_)
        for start in range(0, len(selected), 256):
            stop = min(start + 256, len(selected))
            batch = selected_physical[start:stop]
            mask = occupancy[start:stop]
            ids = selected_ids[start:stop]
            bound = view.select(selected[start:stop]).bind_reference(batch, mask, ids)
            applicable[start:stop] = verified_applicability(bound, batch, mask, ids)
        if np.any(applicable & ~occupancy[..., None]):
            raise ConfigurationError("Applicability must exclude padding")
        encoded = encode_normalized32(
            selected_physical, names, norm.mean, norm.std
        )
        if encoded.dtype != np.float32 or not np.isfinite(encoded).all():
            raise ValueError("Canonical TRAIN normalization produced invalid features")
        source_shape = tuple(int(v) for v in metadata["input_shape"])
        if int(np.prod(source_shape)) != 120:
            raise ConfigurationError("Surrogate checkpoint must use 20x6 feature order")
        num_classes = int(metadata["num_classes"])
        if num_classes < 2:
            raise ValueError("Surrogate must distinguish benign and malicious")
        wrapper = factory._build_model(
            surrogate_cfg, (len(selected), *source_shape), device=device,
            num_classes=num_classes, seed=source_seed,
        )
        if not isinstance(wrapper, PyTorchModelWrapper):
            raise TypeError("Transformer-GAN requires a differentiable PyTorch surrogate")
        checkpoints._load_checkpoint(wrapper, surrogate_path, checkpoint_data=metadata)
        wrapper.model.eval().requires_grad_(False)
        settings = cls(
            model_dim=int(attack_cfg.get("model_dim", 128)),
            num_heads=int(attack_cfg.get("num_heads", 2)),
            num_layers=int(attack_cfg.get("num_layers", 2)),
            noise_dim=int(attack_cfg.get("noise_dim", 32)),
            feedforward_dim=int(attack_cfg.get("feedforward_dim", 32)),
            feature_names=names,
            immutable_features=attack_cfg.get("immutable_features", ()),
            clip_ranges=attack_cfg.get("clip_ranges"),
            loss_config=attack_cfg.get("loss_config"),
            physical_finalizer=attack_cfg.get("physical_finalizer", "lattice"),
            seed=seed, device=str(device), checkpoint=attack_cfg.get("checkpoint"),
        )
        loss_cfg = settings.loss_config
        if loss_cfg.get("detector_loss", "bce") != "bce":
            raise ValueError("Detector imitation requires BCE")
        if loss_cfg.get("generator_loss", "mse") != "mse":
            raise ValueError("Generator must use benign-target MSE")
        rec_weight = float(loss_cfg.get("reconstruction_weight", 0.1))
        if not np.isfinite(rec_weight) or rec_weight < 0:
            raise ValueError("reconstruction_weight must be nonnegative and finite")
        epochs = int(attack_cfg.get("epochs", 30))
        batch_size = int(attack_cfg.get("batch_size", 64))
        learning_rate = float(attack_cfg.get("learning_rate", 1e-4))
        if epochs < 1 or batch_size < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Invalid training epochs, batch_size or learning_rate")
        destination = settings._checkpoint_path(seed)
        store_path = store.generator_path(
            cls.attack_name, str(cfg["attack"].get("variant", "default")), seed
        )
        store.validate_template(settings.checkpoint, store_path, seed, role="attack")
        if destination != store_path or destination.exists():
            raise FileExistsError("Expected unused registered generator path")
        provenance = trained_generator_provenance(
            dataset, labels, cfg, seed, source_role="surrogate_model",
            input_shape=source_shape, feature_names=names,
        )
        # Retain only selected arrays. Immutable physical source stays in dataset.
        data = TensorDataset(
            torch.from_numpy(np.ascontiguousarray(encoded.reshape(len(selected), 20, 6))),
            torch.tensor(labels[selected], dtype=torch.long),
            torch.tensor(occupancy.copy(), dtype=torch.bool),
            torch.tensor(applicable.copy(), dtype=torch.bool),
        )
        del physical, selected_physical, encoded, dataset
        generator = _TransformerGenerator(
            len(names), settings.model_dim, settings.num_heads, settings.num_layers,
            settings.noise_dim, settings.feedforward_dim,
        ).to(device)
        discriminator = _TransformerDiscriminator(
            len(names), settings.model_dim, settings.num_heads,
            settings.num_layers, settings.feedforward_dim,
        ).to(device)
        optim_g = torch.optim.Adam(
            generator.parameters(), lr=learning_rate, betas=(0.5, 0.999)
        )
        optim_d = torch.optim.Adam(
            discriminator.parameters(), lr=learning_rate, betas=(0.5, 0.999)
        )
        loader = DataLoader(data, batch_size=batch_size, shuffle=True, num_workers=0)
        surrogate_flat = factory._model_requires_flatten(surrogate_cfg)
        query_records = 0
        generator_steps = 0
        detector_steps = 0
        total_g = 0.0
        total_d = 0.0
        for epoch in range(epochs):
            for clean_cpu, y_cpu, occupied_cpu, applicable_cpu in loader:
                clean = clean_cpu.to(device)
                y = y_cpu.to(device)
                occupied = occupied_cpu.to(device)
                app = applicable_cpu.to(device)
                editable = settings.victim_packet_perturbation_mask(
                    clean, names, normalization_mean=norm.mean,
                    normalization_std=norm.std, valid_mask=occupied,
                    source_applicable=app,
                )
                field_ok = torch.tensor(
                    [name not in {"DIR", "FLG", *settings.immutable_features} for name in names],
                    dtype=torch.float32, device=device,
                )
                editable = editable * field_ok.view(1, 1, -1)
                is_attack = y != 0
                with torch.no_grad():
                    z = torch.randn(
                        len(clean), 20, settings.noise_dim,
                        dtype=torch.float32, device=device,
                    )
                    proposal = generator(clean, z, occupied)
                    candidate = clean + editable * (proposal - clean)
                    # No target model is constructed. This classifier is the
                    # separately registered independent TRAIN surrogate.
                    teacher_clean = wrapper.forward_differentiable(
                        clean.reshape(len(clean), -1) if surrogate_flat else clean,
                        valid_mask=occupied,
                    )
                    teacher_fake = wrapper.forward_differentiable(
                        candidate.reshape(len(clean), -1) if surrogate_flat else candidate,
                        valid_mask=occupied,
                    )
                    if teacher_clean.shape[1] == 1:
                        malicious_clean = torch.sigmoid(teacher_clean)
                        malicious_fake = torch.sigmoid(teacher_fake)
                    else:
                        malicious_clean = 1 - torch.softmax(teacher_clean, dim=1)[:, 0:1]
                        malicious_fake = 1 - torch.softmax(teacher_fake, dim=1)[:, 0:1]
                query_records += 2 * len(clean)
                optim_d.zero_grad(set_to_none=True)
                loss_d = F.binary_cross_entropy_with_logits(
                    discriminator(clean, occupied), malicious_clean.detach()
                ) + F.binary_cross_entropy_with_logits(
                    discriminator(candidate.detach(), occupied), malicious_fake.detach()
                )
                if not torch.isfinite(loss_d):
                    raise RuntimeError("Nonfinite detector imitation loss")
                loss_d.backward()
                optim_d.step()
                detector_steps += 1
                total_d += float(loss_d.detach())
                if is_attack.any():
                    optim_g.zero_grad(set_to_none=True)
                    discriminator.requires_grad_(False)
                    try:
                        attack_x = clean[is_attack]
                        attack_valid = occupied[is_attack]
                        attack_mask = editable[is_attack]
                        attack_z = torch.randn(
                            len(attack_x), 20, settings.noise_dim,
                            dtype=torch.float32, device=device,
                        )
                        raw = generator(attack_x, attack_z, attack_valid)
                        fake = attack_x + attack_mask * (raw - attack_x)
                        # Paper G-MSE ambiguity: declare a MalGAN-style
                        # benign-target detector loss, with independent masked
                        # MSE conserving the original packet representation.
                        malicious_prob = torch.sigmoid(discriminator(fake, attack_valid))
                        loss_benign = F.mse_loss(malicious_prob, torch.zeros_like(malicious_prob))
                        squared = ((fake - attack_x) * attack_mask).square()
                        loss_rec = squared.sum() / attack_mask.sum().clamp_min(1)
                        loss_g = loss_benign + rec_weight * loss_rec
                        if not torch.isfinite(loss_g):
                            raise RuntimeError("Nonfinite generator loss")
                        loss_g.backward()
                        optim_g.step()
                    finally:
                        discriminator.requires_grad_(True)
                    generator_steps += 1
                    total_g += float(loss_g.detach())
            if logger:
                logger.info(
                    "transformer_gan epoch=%d/%d D=%.5f G=%.5f surrogate_records=%d",
                    epoch + 1, epochs, total_d / max(1, detector_steps),
                    total_g / max(1, generator_steps), query_records,
                )
        if not generator_steps:
            raise RuntimeError("No malicious examples reached generator training")
        payload = {
            "attack_name": cls.attack_name,
            "format_version": 2,
            "training_complete": True,
            "training_status": "complete",
            "variant_semantics": "surrogate_distilled_benign_mse_packet_context_v2",
            "seed": int(seed),
            "num_features": len(names),
            "input_shape": source_shape,
            "feature_names": names,
            "immutable_features": settings.immutable_features,
            "model_dim": settings.model_dim,
            "num_heads": settings.num_heads,
            "num_layers": settings.num_layers,
            "noise_dim": settings.noise_dim,
            "feedforward_dim": settings.feedforward_dim,
            "normalization_mean": torch.from_numpy(np.asarray(norm.mean, dtype=np.float64).copy()),
            "normalization_std": torch.from_numpy(np.asarray(norm.std, dtype=np.float64).copy()),
            "generator_state": {
                k: v.detach().cpu().clone() for k, v in generator.state_dict().items()
            },
            "discriminator_state": {
                k: v.detach().cpu().clone() for k, v in discriminator.state_dict().items()
            },
            "loss_config_json": json.dumps(loss_cfg, sort_keys=True),
            "surrogate_training_inference_records": int(query_records),
            "surrogate_training_gradient_records": 0,
            "training_sample_ids": selected_ids,
            "training_malicious_samples": int(n_bad),
            "training_benign_samples": int(n_good),
            "artifact_provenance": provenance,
        }
        _save_checkpoint(destination, payload)
        return {
            "training_samples": float(len(selected)),
            "training_malicious_samples": float(n_bad),
            "training_benign_samples": float(n_good),
            "completed_epochs": float(epochs),
            "generator_steps": float(generator_steps),
            "discriminator_steps": float(detector_steps),
            "generator_loss": total_g / generator_steps,
            "discriminator_loss": total_d / detector_steps,
            "surrogate_training_inference_records": float(query_records),
            "surrogate_training_gradient_records": 0.0,
            "target_generation_queries": 0.0,
        }
