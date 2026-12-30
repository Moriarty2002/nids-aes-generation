"""NIDSGAN: Zolbayar et al., arXiv:2203.06694v1, §3/Table 3.

Original: adversarial classification loss plus α-weighted GAN realism and
β-weighted L2 hinge under constrained malicious-flow evasion.
Mandatory NIDS adaptation: authorized independently trained surrogate,
fixed T=20 masks, strict physical finalizer/budget gate and no target oracle.
Source experiment: Table 3 reports 800 training epochs on CICIDS/NSL-KDD;
Table-3 alpha/beta and Adam settings are retained. Architecture, packet batch
size and critic cadence are local choices. E2 clips to TRAIN class ranges;
Eq8 remains a soft hinge, with independent final-budget acceptance.
Transfer access is not the paper's direct-query case; 800 is not a
demonstrated CICIoMT-optimal value. Research YAML is authoritative and
smoke budget may override epochs to one for CPU tests.
Topology: flat (B,T*F) or masked sequence (B,T,F) via the local wrapper.
"""



from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Any, ClassVar, Mapping, Sequence
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from attacks.base import FeatureSpaceAttack
from attacks.budget_mode import encoded_budget_failures, finalizer_receipt
from constraints.budget import check_final_budget
from core.dual_representation import decode_physical64
from attacks.result import AttackResult
from core.dual_representation import encode_normalized32
from core.exceptions import ConfigurationError
from core.packet_schema import CICIOMT2024_FIELDS
from data.ciciomt2024_source import verified_applicability
from attacks.provenance import (
    authorized_attack_training_indices,
    trained_generator_provenance,
    verify_generator_artifact_provenance,
)
from core.registry import DATASETS, register_attack
from models.wrapper import PyTorchModelWrapper
from orchestrator.device import configure_process_device
from orchestrator.runner import seed_everything
from runtime import checkpoints, factory
from runtime.experiment import ExperimentStore
from core.seed_roles import role_seed


class _Generator(nn.Module):
    """Deterministic conditional mapping x -> additive delta, flat internally."""

    def __init__(self, input_dim: int, hidden_dim: int, depth: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = input_dim
        for _ in range(depth):
            layers.extend((nn.Linear(width, hidden_dim), nn.LeakyReLU(0.2)))
            width = hidden_dim
        final = nn.Linear(width, input_dim)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        layers.append(final)
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x.reshape(x.shape[0], -1)).reshape_as(x)


class _Critic(nn.Module):
    """Unbounded scalar Wasserstein critic (no sigmoid or batch statistics)."""

    def __init__(self, input_dim: int, hidden_dim: int, depth: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = input_dim
        for _ in range(depth):
            layers.extend((nn.Linear(width, hidden_dim), nn.LeakyReLU(0.2)))
            width = hidden_dim
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x.reshape(x.shape[0], -1)).reshape(-1)


def _gradient_penalty(
    critic: _Critic,
    clean: torch.Tensor,
    generated: torch.Tensor,
) -> torch.Tensor:
    """WGAN-GP penalty on straight-line real/fake interpolates."""
    interpolation_weight = torch.rand(
        (clean.shape[0],) + (1,) * (clean.ndim - 1),
        device=clean.device,
        dtype=clean.dtype,
    )
    interpolated = (
        interpolation_weight * clean
        + (1.0 - interpolation_weight) * generated
    ).detach().requires_grad_(True)
    score = critic(interpolated)
    gradients = torch.autograd.grad(
        outputs=score.sum(),
        inputs=interpolated,
        create_graph=True,
        only_inputs=True,
    )[0]
    slopes = torch.linalg.vector_norm(gradients.reshape(len(clean), -1), ord=2, dim=1)
    penalty = ((slopes - 1.0) ** 2).mean()
    del score, gradients, slopes, interpolated, interpolation_weight
    return penalty


def _training_class_envelopes(
    physical: np.ndarray,
    occupied: np.ndarray,
    applicable: np.ndarray,
    labels: np.ndarray,
    feature_names: tuple[str, ...],
    clip_ranges: Mapping[str, Sequence[float]],
    normalization_mean: Any,
    normalization_std: Any,
    output_shape: tuple[int, ...],
) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], dict[int, torch.Tensor]]:
    """E2 class extrema over *applicable occupied TRAIN* values only.

    An unsupported class-feature has no learned interval and is permanently
    frozen by its explicit support bit. Zero bounds there are unused numeric
    placeholders for the shape-stable normalized checkpoint, not measurements.
    """
    packets = np.asarray(physical)
    real = np.asarray(occupied)
    fields = np.asarray(applicable)
    y = np.asarray(labels)
    if (packets.ndim != 3 or packets.dtype != np.float64 or
            packets.shape[2] != len(feature_names) or
            real.shape != packets.shape[:2] or real.dtype != np.bool_ or
            fields.shape != packets.shape or fields.dtype != np.bool_ or
            y.shape != (len(packets),) or
            int(np.prod(output_shape)) != int(np.prod(packets.shape[1:]))):
        raise ValueError('NIDSGAN TRAIN source/occupancy/applicability shape or dtype mismatch')
    if np.any(fields & ~real[..., None]):
        raise ConfigurationError('EVIDENCE_HOLD: applicable padding is contradictory')

    bounds: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    support_by_class: dict[int, torch.Tensor] = {}
    for label in np.unique(y):
        selected = y == label
        usable = fields[selected] & real[selected, :, None]
        lower = np.zeros(len(feature_names), dtype=np.float64)
        upper = np.zeros(len(feature_names), dtype=np.float64)
        supported = np.zeros(len(feature_names), dtype=np.bool_)
        for column, name in enumerate(feature_names):
            observations = packets[selected, :, column][usable[:, :, column]]
            if not len(observations):
                continue
            supported[column] = True
            low, high = float(observations.min()), float(observations.max())
            if name in clip_ranges:
                floor, ceiling = map(float, clip_ranges[name])
                if not np.isfinite([floor, ceiling]).all() or floor > ceiling:
                    raise ValueError('Invalid declared physical range')
                low, high = max(low, floor), min(high, ceiling)
            if not np.isfinite([low, high]).all() or low > high:
                raise ValueError(f'Empty/nonfinite applicable class range for {name}')
            lower[column], upper[column] = low, high

        def normalized_bound(values: np.ndarray) -> torch.Tensor:
            tiled = np.broadcast_to(values, (1, *packets.shape[1:])).copy()
            encoded = encode_normalized32(
                tiled, feature_names, normalization_mean, normalization_std)
            return torch.from_numpy(encoded[0].reshape(output_shape).copy())

        bounds[int(label)] = (normalized_bound(lower), normalized_bound(upper))
        support_by_class[int(label)] = torch.tensor(supported, dtype=torch.bool)
    return bounds, support_by_class


@register_attack("nids_gan")
@dataclass(kw_only=True)
class NIDSGANAttack(FeatureSpaceAttack):
    """Generator-only feature attack with offline WGAN-GP training.

    ``checkpoint`` contains ``{seed}`` so separate worker seeds never collide.
    The evaluation engine changes the ``seed`` kwarg on later batches; weights
    are consequently loaded *once*, from the first batch's original seed.

    For all schemas with FLG, its coordinates are frozen in addition to the
    DIR and padding protections supplied by the native mask.  The inherited
    float64 postprocessor restores the same immutable fields after projecting.
    """

    attack_name: ClassVar[str] = "nids_gan"
    operates_on_physical_features: ClassVar[bool] = False
    requires_gradients: ClassVar[bool] = True
    query_based: ClassVar[bool] = False
    hard_budget_norm = "l2"

    epsilon: float = 0.3
    target_label: int = 0
    hidden_dim: int = 256
    depth: int = 2
    epochs: int = 800
    batch_size: int = 128
    critic_steps: int = 5
    generator_lr: float = 1e-3
    critic_lr: float = 1e-3
    adam_beta1: float = 0.5
    adam_beta2: float = 0.9
    alpha: float = 0.1
    beta: float = 0.2
    gradient_penalty: float = 10.0
    checkpoint: str = "checkpoints/nids_gan/seed_{seed}.pt"
    surrogate_requires_flatten: bool | None = None

    _class_bounds: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict, init=False, repr=False)
    _class_field_support: dict[int, torch.Tensor] = field(default_factory=dict, init=False, repr=False)
    _generator: _Generator | None = field(default=None, init=False, repr=False)
    _loaded_seed: int | None = field(default=None, init=False, repr=False)
    _input_shape: tuple[int, ...] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        # The framework's native mask handles DIR and padding.  FLG and any
        # caller-declared immutable coordinates are additional exclusions.
        names = tuple(str(name).upper() for name in self.feature_names)
        protected = tuple(dict.fromkeys(
            (*self.immutable_features, *(name for name in ("DIR", "FLG") if name in names))
        ))
        self.immutable_features = tuple(str(name).upper() for name in protected)
        self._validate_parameters()

    def _validate_parameters(self) -> None:
        if not np.isfinite(self.epsilon) or self.epsilon <= 0.0:
            raise ValueError("nids_gan epsilon must be finite and strictly positive")
        for name in ("hidden_dim", "depth", "epochs", "batch_size", "critic_steps"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"nids_gan {name} must be >= 1")
        for name in ("generator_lr", "critic_lr"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"nids_gan {name} must be finite and > 0")
        for name in ("alpha", "beta", "gradient_penalty"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"nids_gan {name} must be finite and >= 0")
        for name in ("adam_beta1", "adam_beta2"):
            value = float(getattr(self, name))
            if not 0.0 <= value < 1.0:
                raise ValueError(f"nids_gan {name} must be in [0, 1)")
        if not self.checkpoint:
            raise ValueError("nids_gan checkpoint is required")

    def _mask(
        self,
        x: torch.Tensor,
        feature_names: Sequence[str],
        *,
        normalization_mean: Any,
        normalization_std: Any,
        valid_mask: Any = None,
        source_applicable: Any = None,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Refine the *native* mask; never derive ownership from zero padding.

        The base-class mask is authoritative for DIR and packet validity.
        Setting any additional immutable feature columns to zero extends that
        existing mask, rather than constructing a competing manual mask.
        """
        if normalization_mean is None or normalization_std is None:
            raise ValueError("nids_gan requires surrogate normalization statistics")
        names = tuple(str(name).upper() for name in feature_names)
        if names == CICIOMT2024_FIELDS and (valid_mask is None or source_applicable is None):
            raise ConfigurationError('EVIDENCE_HOLD: NIDSGAN requires trusted occupancy and applicability')
        native = self.victim_packet_perturbation_mask(
            x,
            names,
            normalization_mean=normalization_mean,
            normalization_std=normalization_std,
            valid_mask=valid_mask,
            source_applicable=source_applicable,
        )
        extra_protected = set(self.immutable_features) | ({"FLG"} & set(names))
        unknown = extra_protected.difference(names)
        if unknown:
            raise ValueError(f"Unknown immutable features: {sorted(unknown)}")
        if extra_protected:
            packet_view = native.reshape(x.shape[0], -1, len(names))
            for name in extra_protected:
                packet_view[..., names.index(name)] = 0.0
        if self._class_field_support:
            if labels is None:
                raise ValueError('NIDSGAN labels required for class envelopes')
            native = native * self._supported_coordinates(native, labels)
        return native

    def _supported_coordinates(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if not self._class_field_support:
            return torch.ones_like(x)
        names = tuple(self.feature_names)
        if x.ndim not in (2, 3) or not names or int(np.prod(x.shape[1:])) % len(names):
            raise ValueError('NIDSGAN support layout invalid')
        if len(x) == 0:
            return torch.zeros_like(x)
        try:
            # Target-class (benign) rows are deliberately absent from the
            # malicious TRAIN envelopes. Their generation mask must be empty.
            # An unseen *attack* class remains a strict error, not a fallback.
            empty = torch.zeros(len(names), dtype=torch.bool, device=x.device)
            rows = torch.stack([
                empty if int(label) == self.target_label
                else self._class_field_support[int(label)].to(device=x.device)
                for label in labels
            ])
        except KeyError as exc:
            raise ValueError('Unknown NIDSGAN class field support') from exc
        if rows.shape != (len(x), len(names)) or rows.dtype != torch.bool:
            raise ValueError('NIDSGAN support feature shape or dtype mismatch')
        time_steps = int(np.prod(x.shape[1:])) // len(names)
        return rows[:, None, :].expand(len(x), time_steps, len(names)).reshape_as(x).to(x.dtype)

    def _surrogate_logits(
        self, adversarial: torch.Tensor, valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Backprop through the *bound* PyTorch surrogate, never a proxy model."""
        wrapper = self._require_model()
        if not isinstance(wrapper, PyTorchModelWrapper):
            raise TypeError("NIDSGAN requires a bound PyTorchModelWrapper surrogate")
        if self.surrogate_requires_flatten is None:
            # Model topology is configured explicitly for ambiguous cases.  A
            # 2D input is already flat.  3D inputs are passed through unchanged.
            model_input = adversarial
        elif self.surrogate_requires_flatten:
            model_input = adversarial.reshape(adversarial.shape[0], -1)
        elif adversarial.ndim == 2:
            feature_count = len(self.feature_names)
            if not feature_count or adversarial.shape[1] % feature_count:
                raise ValueError("Cannot reshape flattened attack input to sequence surrogate")
            model_input = adversarial.reshape(adversarial.shape[0], -1, feature_count)
        else:
            model_input = adversarial
        logits = wrapper.forward_differentiable(model_input, valid_mask=valid_mask)
        if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
            raise TypeError("Surrogate must return class logits with shape (B, C)")
        return logits

    def _constrained_candidate(self, x: torch.Tensor, delta: torch.Tensor,
                               mask: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Eq4 E1 then source E2; the L2 hinge is not a radial projection."""
        if self._class_field_support:
            mask = mask * self._supported_coordinates(x, labels)
        proposal = x + delta * mask
        lower = torch.stack([self._class_bounds[int(label)][0].to(x) for label in labels])
        upper = torch.stack([self._class_bounds[int(label)][1].to(x) for label in labels])
        return torch.where(mask.bool(), torch.maximum(torch.minimum(proposal, upper), lower), x)

    def _critic_step(
        self,
        generator: _Generator,
        critic: _Critic,
        optimizer: torch.optim.Optimizer,
        x: torch.Tensor,
        mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Train only the critic; the fake branch contains no generator graph."""
        critic.requires_grad_(True)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            masked = generator(x) * mask
            fake = self._constrained_candidate(x, masked, mask, labels)
        real_scores = critic(x)
        fake_scores = critic(fake)
        gp = _gradient_penalty(critic, x.detach(), fake.detach())
        loss = fake_scores.mean() - real_scores.mean() + self.gradient_penalty * gp
        loss.backward()
        optimizer.step()
        scalar = loss.detach()
        del masked, fake, real_scores, fake_scores, gp, loss
        return scalar

    def _generator_step(
        self,
        generator: _Generator,
        critic: _Critic,
        optimizer: torch.optim.Optimizer,
        x: torch.Tensor,
        mask: torch.Tensor,
        valid_mask: torch.Tensor | None,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Joint targeted CE + Wasserstein fooling + masked L2 hinge loss."""
        critic.requires_grad_(False)
        critic.zero_grad(set_to_none=True)
        optimizer.zero_grad(set_to_none=True)
        raw_delta = generator(x)
        masked_delta = raw_delta * mask
        norms = torch.linalg.vector_norm(masked_delta.reshape(len(x), -1), ord=2, dim=1)
        perturbation_loss = F.relu(norms - self.epsilon).mean()
        adversarial = self._constrained_candidate(x, masked_delta, mask, labels)
        logits = self._surrogate_logits(adversarial, valid_mask)
        target = torch.full(
            (len(x),), self.target_label, dtype=torch.long, device=x.device,
        )
        adversarial_loss = (F.binary_cross_entropy_with_logits(logits.reshape(-1), target.to(logits.dtype))
                            if logits.shape[-1] == 1 else F.cross_entropy(logits, target))
        wgan_loss = -critic(adversarial).mean()
        total = adversarial_loss + self.alpha * wgan_loss + self.beta * perturbation_loss
        total.backward()
        optimizer.step()
        metrics = (
            total.detach(), adversarial_loss.detach(),
            wgan_loss.detach(), perturbation_loss.detach(),
        )
        del raw_delta, masked_delta, norms, adversarial
        del logits, target, adversarial_loss, wgan_loss, perturbation_loss, total
        return metrics

    @staticmethod
    def _configured_parameters(config: Mapping[str, Any]) -> dict[str, Any]:
        block = dict(config["attack"])
        params = {key: value for key, value in block.items()
                  if key not in {"name", "params", "training", "variant"}}
        params.update(dict(block.get("params", {})))
        return params

    @classmethod
    def train(
        cls,
        *,
        config: Mapping[str, Any],
        seed: int,
        gpu: str,
    ) -> dict[str, float]:
        """Train from the configured PyTorch *surrogate* and its normalizer.

        ``workflow.train_attack_seed`` does not supply a bound model, so the
        existing workflow factory restores the configured surrogate checkpoint.
        Only that wrapper is bound to the attack; no other classifier is built.
        Dataset physical truth is read once, canonically normalized to float32
        with surrogate checkpoint statistics, then dropped before optimization.
        """
        cfg = factory._cfg(config)
        surrogate_cfg = dict(cfg.get("surrogate_model") or {})
        if not surrogate_cfg or not bool(surrogate_cfg.get("enabled", True)):
            raise ValueError("train_attack nids_gan requires an enabled surrogate_model")
        if not surrogate_cfg.get("checkpoint"):
            raise ValueError("surrogate_model.checkpoint must point to a trained surrogate")
        device = configure_process_device(gpu).torch_device
        seed_everything(seed)
        # Offline training belongs to the authorized surrogate's topology,
        # not the frozen evaluation target's. The engine later reshapes the
        # same ordered coordinates when target and surrogate layouts differ.
        cfg["model"] = dict(surrogate_cfg)
        factory._inject_dynamic_dataset_shape(cfg)
        dataset_cfg = dict(cfg["dataset"])
        dataset = factory._instantiate_dataset(cfg, seed)
        feature_names = tuple(str(name) for name in dataset.feature_names)
        store = ExperimentStore(cfg.get("experiment_dir"), dataset=dataset_cfg["name"])
        source_seed = role_seed(cfg, "surrogate", seed)
        surrogate_path = store.model_path(
            surrogate_cfg["name"], "none", source_seed, role="surrogates",
        )
        store.validate_template(
            surrogate_cfg["checkpoint"], surrogate_path, source_seed,
            role="surrogate_model",
        )
        store.require("model", surrogate_path, seed=source_seed)
        surrogate_metadata = checkpoints._load_checkpoint_metadata(surrogate_path)
        normalization = checkpoints._normalization_from_checkpoint(
            surrogate_metadata, feature_names, role="surrogate model",
        )
        x_physical, labels = dataset.raw_arrays()
        labels = np.asarray(labels, dtype=np.int64)
        permitted_indices = authorized_attack_training_indices(dataset, labels, cfg, seed, role='surrogate_model')
        malicious_indices = permitted_indices[labels[permitted_indices] != int(cls._configured_parameters(cfg).get('target_label', 0))]
        if not len(malicious_indices):
            raise ValueError("NIDSGAN training requires non-benign flows")
        if np.asarray(x_physical).dtype != np.float64:
            raise TypeError('NIDSGAN requires original pre-normalization float64 features')
        # Encode only permitted training records, never test/validation data.
        x_physical = x_physical[malicious_indices]
        training_ids = [str(dataset.sample_ids[i]) for i in malicious_indices]
        training_labels = labels[malicious_indices].copy()
        normalized = encode_normalized32(x_physical, feature_names, normalization.mean, normalization.std)
        x_tensor = torch.from_numpy(np.ascontiguousarray(normalized))
        valid = getattr(dataset, "valid_mask", None)
        if valid is None:
            raise ConfigurationError('EVIDENCE_HOLD: NIDSGAN requires authoritative occupancy')
        selected_occupied = np.asarray(valid)[malicious_indices]
        valid_tensor = torch.tensor(selected_occupied, dtype=torch.bool)
        if valid_tensor.shape != (len(x_tensor), 20):
            raise ValueError('dataset.valid_mask must be Boolean (N,20)')
        if str(dataset_cfg['name']).lower() == 'ciciomt2024':
            view = getattr(dataset, 'raw_traffic', None)
            if view is None:
                raise ConfigurationError('EVIDENCE_HOLD: registered NIDSGAN source view required')
            bound = view.select(malicious_indices).bind_reference(
                x_physical, selected_occupied, training_ids)
            applicable = verified_applicability(
                bound, x_physical, selected_occupied, training_ids)
        else:
            # Unregistered legacy datasets have no protocol-applicability policy.
            applicable = np.broadcast_to(selected_occupied[..., None],
                                         (len(x_tensor), 20, len(feature_names))).copy()
        applicable_tensor = torch.tensor(applicable, dtype=torch.bool)
        training_samples = TensorDataset(
            x_tensor, torch.from_numpy(training_labels), torch.arange(len(x_tensor)),
            valid_tensor, applicable_tensor)
        attack_params = cls._configured_parameters(cfg)
        attack_params["feature_names"] = feature_names
        attack_params["surrogate_requires_flatten"] = factory._model_requires_flatten(surrogate_cfg)
        attack = cls(**attack_params)
        packet_truth = x_physical.reshape(len(x_physical), -1, len(feature_names))
        if valid_tensor is None:
            raise ValueError('NIDSGAN requires authoritative packet occupancy')
        if packet_truth.shape[1] > 20:
            raise ValueError('NIDSGAN supports the first 20 packets')
        class_bounds, class_field_support = _training_class_envelopes(
            packet_truth, selected_occupied, applicable, training_labels,
            feature_names, attack.clip_ranges, normalization.mean, normalization.std,
            tuple(x_physical.shape[1:]),
        )
        attack._class_bounds = class_bounds
        attack._class_field_support = class_field_support
        applicability_sha256 = hashlib.sha256(np.ascontiguousarray(applicable).tobytes()).hexdigest()
        num_classes = int(surrogate_metadata["num_classes"])
        if not 0 <= attack.target_label < num_classes:
            raise ValueError("NIDSGAN target_label is outside surrogate class indices")
        input_shape = tuple(int(n) for n in x_tensor.shape[1:])
        # Use the surrogate's original model topology, not the target dataset's
        # potentially flattened representation, to construct its checkpointed
        # architecture.  _surrogate_logits reshapes each batch correspondingly.
        surrogate_input_shape = tuple(int(d) for d in surrogate_metadata["input_shape"])
        if int(np.prod(surrogate_input_shape)) != int(np.prod(input_shape)):
            raise ValueError("Surrogate input width and normalized dataset disagree")
        wrapper = factory._build_model(
            surrogate_cfg,
            (len(x_tensor), *surrogate_input_shape),
            device=device,
            num_classes=num_classes,
            seed=seed,
        )
        if not isinstance(wrapper, PyTorchModelWrapper):
            raise TypeError("NIDSGAN surrogate_model must be a PyTorch model")
        checkpoints._load_checkpoint(wrapper, surrogate_path, checkpoint_data=surrogate_metadata)
        attack.bind_model(wrapper)
        wrapper.model.eval()
        wrapper.model.requires_grad_(False)
        # Capture verified, compact training provenance *before* releasing source
        # arrays and dataset references. The actual generator checkpoint seed
        # may differ from the authorized surrogate's model-training seed.
        artifact_provenance = trained_generator_provenance(
            dataset, labels, cfg, seed, source_role="surrogate_model",
            input_shape=surrogate_input_shape, feature_names=feature_names,
        )
        # The original authoritative x_physical remains solely in the dataset.
        # There is no data-dependent physical reconstruction in this trainer.
        del x_physical, normalized, labels, applicable
        release = getattr(dataset, "release_raw_features", None)
        if callable(release):
            release()
        if callable(getattr(dataset, 'close', None)):
            dataset.close()
        del dataset

        training_loader = DataLoader(
            training_samples,
            batch_size=attack.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        dimension = int(np.prod(input_shape))
        generator = _Generator(dimension, attack.hidden_dim, attack.depth).to(device)
        critic = _Critic(dimension, attack.hidden_dim, attack.depth).to(device)
        generator_optimizer = torch.optim.Adam(
            generator.parameters(),
            lr=attack.generator_lr,
            betas=(attack.adam_beta1, attack.adam_beta2),
        )
        critic_optimizer = torch.optim.Adam(
            critic.parameters(),
            lr=attack.critic_lr,
            betas=(attack.adam_beta1, attack.adam_beta2),
        )
        aggregate = {"loss": 0.0, "adversarial_loss": 0.0,
                     "wgan_loss": 0.0, "perturbation_loss": 0.0, "critic_loss": 0.0}
        steps = 0
        gradient_costs = np.zeros(len(x_tensor), dtype=np.int64)
        inference_costs = np.zeros(len(x_tensor), dtype=np.int64)
        completed_epochs = 0
        for _epoch in range(attack.epochs):
            generator.train()
            critic.train()
            for sample in training_loader:
                x = sample[0].to(device=device, dtype=torch.float32, non_blocking=True)
                batch_labels = sample[1].to(device)
                record_indices = sample[2].numpy()
                batch_valid = sample[3].to(device, non_blocking=True)
                batch_applicable = sample[4].to(device, non_blocking=True)
                mask = attack._mask(
                    x, feature_names,
                    normalization_mean=normalization.mean,
                    normalization_std=normalization.std,
                    valid_mask=batch_valid,
                    source_applicable=batch_applicable,
                    labels=batch_labels,
                )
                critic.requires_grad_(True)
                for _ in range(attack.critic_steps):
                    critic_value = attack._critic_step(
                        generator, critic, critic_optimizer, x, mask, batch_labels,
                    )
                critic.requires_grad_(False)
                losses = attack._generator_step(
                    generator, critic, generator_optimizer, x, mask, batch_valid, batch_labels,
                )
                for name, value in zip(
                    ("loss", "adversarial_loss", "wgan_loss", "perturbation_loss"),
                    losses,
                ):
                    aggregate[name] += float(value.item())
                aggregate["critic_loss"] += float(critic_value.item())
                steps += 1
                gradient_costs[record_indices] += 1
                # Keep no live graph, logits or batch on the attack object.
                del x, batch_valid, batch_applicable, mask, critic_value, losses, sample
                generator_optimizer.zero_grad(set_to_none=True)
                critic_optimizer.zero_grad(set_to_none=True)
            critic.requires_grad_(True)

            completed_epochs += 1
            all_success = True
            with torch.no_grad():
                for start in range(0, len(x_tensor), attack.batch_size):
                    stop = min(start + attack.batch_size, len(x_tensor))
                    clean = x_tensor[start:stop].to(device)
                    occupancy = valid_tensor[start:stop].to(device)
                    cls_labels = torch.from_numpy(training_labels[start:stop]).to(device)
                    allowed = attack._mask(clean, feature_names, normalization_mean=normalization.mean,
                                           normalization_std=normalization.std, valid_mask=occupancy,
                                           source_applicable=applicable_tensor[start:stop].to(device),
                                           labels=cls_labels)
                    candidate = attack._constrained_candidate(clean, generator(clean), allowed, cls_labels)
                    logits = attack._surrogate_logits(candidate, occupancy)
                    prediction = ((logits.reshape(-1) >= 0).long() if logits.shape[-1] == 1 else logits.argmax(1))
                    all_success &= bool((prediction == attack.target_label).all())
                    inference_costs[start:stop] += 1
            if all_success:
                break

        checkpoint = store.generator_path(
            cls.attack_name, str(cfg["attack"].get("variant", "default")), seed,
        )
        store.validate_template(attack.checkpoint, checkpoint, seed, role="attack")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "artifact_provenance": artifact_provenance,
            "attack_name": cls.attack_name,
            "format_version": 3,
            "class_bounds": class_bounds,
            "class_field_support": class_field_support,
            "training_applicability_sha256": applicability_sha256,
            "training_sample_ids": training_ids,
            "surrogate_gradient_forward_costs": gradient_costs.tolist(),
            "surrogate_inference_costs": inference_costs.tolist(),
            "seed": int(seed),
            "generator_state": {key: tensor.detach().cpu()
                                for key, tensor in generator.state_dict().items()},
            "feature_names": feature_names,
            "input_shape": input_shape,
            "hidden_dim": attack.hidden_dim,
            "depth": attack.depth,
            "epsilon": attack.epsilon,
            "target_label": attack.target_label,
            "surrogate_requires_flatten": attack.surrogate_requires_flatten,
        }
        temporary = checkpoint.with_name(checkpoint.name + f".tmp-{uuid4().hex}")
        try:
            torch.save(payload, temporary)
            temporary.replace(checkpoint)
        finally:
            temporary.unlink(missing_ok=True)
        # The optimizer states and critic are deliberately not part of inference.
        del payload, generator, critic, wrapper, attack
        return {
            **{key: value / max(1, steps) for key, value in aggregate.items()},
            "training_steps": float(steps),
            "completed_epochs": float(completed_epochs),
            "surrogate_training_gradient_forward_records": float(gradient_costs.sum()),
            "surrogate_training_inference_records": float(inference_costs.sum()),
            "training_samples": float(len(malicious_indices)),
        }

    def _load_generator_once(self, seed: int, shape: tuple[int, ...], device: torch.device) -> _Generator:
        """Lazy checkpoint restore; subsequent batches ignore their offset seed."""
        if self._generator is not None:
            if shape != self._input_shape:
                raise ValueError("NIDSGAN input shape differs from loaded checkpoint")
            return self._generator
        checkpoint = Path(self.checkpoint.format(seed=seed))
        if not checkpoint.is_file():
            raise FileNotFoundError(f"NIDSGAN generator checkpoint not found: {checkpoint}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        verify_generator_artifact_provenance(payload, getattr(self, 'expected_provenance', None))
        if payload.get("format_version") != 3 or payload.get("attack_name") != self.attack_name or int(payload.get("seed", -1)) != seed:
            raise ValueError('NIDSGAN checkpoint version/attack/seed mismatch; retrain legacy generator')
        supports = payload.get('class_field_support')
        bounds = payload.get('class_bounds')
        if (not isinstance(supports, dict) or not isinstance(bounds, dict) or
                set(supports) != set(bounds) or not isinstance(payload.get('training_applicability_sha256'), str) or
                len(payload['training_applicability_sha256']) != 64 or
                any(not isinstance(value, torch.Tensor) or value.dtype != torch.bool or
                    tuple(value.shape) != (len(self.feature_names),) for value in supports.values())):
            raise ValueError('NIDSGAN class envelope applicability checkpoint is incomplete')
        if tuple(payload["feature_names"]) != tuple(self.feature_names):
            raise ValueError("NIDSGAN checkpoint feature schema mismatch")
        stored_shape = tuple(int(d) for d in payload["input_shape"])
        if stored_shape != shape:
            raise ValueError(f"NIDSGAN input shape {shape} != checkpoint shape {stored_shape}")
        if float(payload["epsilon"]) != float(self.epsilon):
            raise ValueError("NIDSGAN epsilon differs from trained checkpoint")
        if int(payload.get("target_label", self.target_label)) != self.target_label:
            raise ValueError("NIDSGAN target_label differs from trained checkpoint")
        if (int(payload["hidden_dim"]) != self.hidden_dim or
                int(payload["depth"]) != self.depth):
            raise ValueError("NIDSGAN generator architecture differs from checkpoint")
        generator = _Generator(int(np.prod(stored_shape)), self.hidden_dim, self.depth)
        generator.load_state_dict(payload["generator_state"], strict=True)
        generator.to(device=device, dtype=torch.float32).eval()
        generator.requires_grad_(False)
        self._class_bounds = payload["class_bounds"]
        self._class_field_support = supports
        self._generator = generator
        self._loaded_seed = seed
        self._input_shape = shape
        return generator

    def _project_native_l2(
        self, physical: np.ndarray | torch.Tensor,
        clean_physical: np.ndarray | torch.Tensor,
        clean: np.ndarray | torch.Tensor, proposal: np.ndarray | torch.Tensor,
        names: tuple[str, ...], *, normalization_mean: Any,
        normalization_std: Any, valid_mask: Any, source_applicable: Any,
    ) -> dict[str, Any]:
        """Feasible post-inference proposal using the framework physical projector.

        The trained GAN and its soft L2 hinge are unchanged. Only the native
        evaluation proposal is shortened along the original generated ray.
        Every trial follows the *existing* range, lattice, bit-preserving and
        immutable-source finalizer, then the independent normalized32 L2 check.
        No candidate is accepted here on target-model feedback.
        """
        if self.budget_mode != 'native':
            return {'policy': 'none_unbounded', 'projected': 0}
        if clean_physical is None or valid_mask is None or source_applicable is None:
            raise ConfigurationError('EVIDENCE_HOLD: NIDSGAN L2 projection requires trusted physical, occupancy and applicability')
        def numpy(value: Any) -> np.ndarray:
            return (value.detach().cpu().numpy() if isinstance(value, torch.Tensor)
                    else np.asarray(value))
        clean_norm = numpy(clean)
        raw_norm = numpy(proposal)
        pristine = numpy(clean_physical)
        valid = numpy(valid_mask)
        applicable = numpy(source_applicable)
        if (pristine.dtype != np.float64 or pristine.shape != clean_norm.shape or
                clean_norm.dtype != np.float32 or raw_norm.dtype != np.float32 or
                valid.dtype != np.bool_ or applicable.dtype != np.bool_ or
                applicable.shape != (len(clean), 20, len(names)) or
                valid.shape != (len(clean), 20)):
            raise ConfigurationError('EVIDENCE_HOLD: NIDSGAN L2 projector source layout/dtype mismatch')
        if not np.isfinite(raw_norm).all() or not np.isfinite(clean_norm).all():
            raise ValueError('NIDSGAN generator produced nonfinite coordinates')
        if not np.array_equal(
            encode_normalized32(pristine, names, normalization_mean, normalization_std).view(np.uint32),
            clean_norm.view(np.uint32),
        ):
            raise ConfigurationError('EVIDENCE_HOLD: NIDSGAN clean source normalization mismatch')
        budget = self.final_budget_contract()
        if budget is None or budget.norm != 'l2':
            raise ValueError('NIDSGAN native projection requires registered L2 budget')
        finalizer_mode = finalizer_receipt(self)['effective']
        if finalizer_mode not in ('lattice', 'continuous'):
            raise ConfigurationError('EVIDENCE_HOLD: unsupported NIDSGAN native physical finalizer')

        # All interpolation is done against the originally generated E2 proposal.
        # Bisection is bounded and deterministic; a lattice may leave no
        # nonzero feasible edit, in which case we return the pristine proposal.
        displacement = raw_norm.astype(np.float64) - clean_norm.astype(np.float64)

        def physical_at(scale: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            weights = scale.reshape((len(scale),) + (1,) * (clean_norm.ndim - 1))
            candidate = (clean_norm.astype(np.float64) + weights * displacement).astype(np.float32)
            physical = decode_physical64(candidate, names, normalization_mean, normalization_std)
            self._apply_range_clipping(physical, names, clip_ranges=self.clip_ranges,
                                       source_applicable=applicable, clean_reference=pristine)
            if finalizer_mode == 'lattice':
                self._apply_discrete_lattice_projection(physical, names,
                                                        source_applicable=applicable, clean_reference=pristine)
            # This matches FeatureSpaceAttack's float32-bit preservation before
            # protected source restoration. Float32 inverse decoding is never
            # treated as the authoritative pristine float64 value.
            np.copyto(physical, pristine, where=candidate.view(np.uint32) == clean_norm.view(np.uint32))
            self._restore_protected_values(physical, pristine, names,
                                           valid_mask=valid, source_applicable=applicable)
            return candidate, physical, check_final_budget(
                physical, pristine, names, budget, normalization_mean, normalization_std)

        full = np.ones(len(clean_norm), dtype=np.float64)
        _, _, feasible = physical_at(full)
        too_large = ~feasible
        low = np.zeros(len(clean_norm), dtype=np.float64)
        high = full.copy()
        if too_large.any():
            for _ in range(20):
                midpoint = (low + high) / 2.0
                _, _, accepted = physical_at(np.where(too_large, midpoint, full))
                low = np.where(too_large & accepted, midpoint, low)
                high = np.where(too_large & ~accepted, midpoint, high)
        scale = np.where(too_large, low, full)
        projected, resolved, accepted = physical_at(scale)
        if not accepted.all():
            raise RuntimeError('NIDSGAN projected output exceeds independent L2 budget')
        native_over = encoded_budget_failures(raw_norm, clean_norm, budget)
        # No successful attack is implied by a changed, budget-feasible output.
        report = {
            'policy': 'native_l2_ray_to_shared_physical_finalizer_v1',
            'physical_finalizer': finalizer_mode,
            'raw_optimizer_over_budget': int(native_over.sum()),
            'raw_finalized_over_budget': int(too_large.sum()),
            'ray_projected': int(too_large.sum()),
            'budget_feasible_after_projection': int(accepted.sum()),
            'normalized_noop_after_projection': int(np.all(projected == clean_norm, axis=tuple(range(1, clean_norm.ndim))).sum()),
            'bisection_steps': 20,
        }
        # The base finalizer has already run; update only its owned physical
        # output, before the one canonical normalized32 forward encoding.
        if isinstance(physical, torch.Tensor):
            physical.copy_(torch.tensor(resolved, device=physical.device, dtype=torch.float64))
        else:
            np.copyto(physical, resolved)
        return report

    def generate(self, x: Any, y: Any, **kwargs: Any) -> AttackResult:
        """Deterministic inference in float32; base class handles float64 finality."""
        seed = kwargs.get("seed")
        if self._generator is None and seed is None:
            raise ValueError("First NIDSGAN generation batch requires the worker seed")
        if self._generator is None:
            worker_seed = int(seed)
        else:
            worker_seed = int(self._loaded_seed)
        wrapper = self._require_model()
        if not isinstance(wrapper, PyTorchModelWrapper):
            raise TypeError("NIDSGAN requires a bound PyTorch surrogate")
        device = torch.device(wrapper.device)
        normalized = torch.as_tensor(x, dtype=torch.float32, device=device)
        if normalized.ndim not in (2, 3):
            raise ValueError("NIDSGAN expects normalized (B,F) or (B,T,F) features")
        generator = self._load_generator_once(worker_seed, tuple(normalized.shape[1:]), device)
        names = tuple(kwargs.get("feature_names") or self.feature_names)
        labels = torch.as_tensor(y, device=device, dtype=torch.long).reshape(-1)
        if len(labels) != len(normalized):
            raise ValueError('NIDSGAN label shape mismatch')
        with torch.no_grad():
            mask = self._mask(
                normalized, names,
                normalization_mean=kwargs.get("normalization_mean"),
                normalization_std=kwargs.get("normalization_std"),
                valid_mask=kwargs.get("valid_mask"),
                source_applicable=kwargs.get('_source_applicable'),
                labels=labels,
            )
            delta = generator(normalized) * mask
            # Benign rows are ineligible and remain clean; unknown attack classes fail closed.
            adversarial = normalized.clone()
            active = labels != self.target_label
            if bool(active.any()):
                if any(int(label) not in self._class_bounds for label in labels[active]):
                    raise ValueError("Unknown NIDSGAN attack class")
                adversarial[active] = self._constrained_candidate(normalized[active], delta[active], mask[active], labels[active])
            adversarial = adversarial.detach()
        del delta, mask, normalized
        # Generation uses the fitted generator, not surrogate decisions.
        return AttackResult(adversarial=adversarial, feature_names=names,
                            queries=np.zeros(len(adversarial), dtype=np.int64))
