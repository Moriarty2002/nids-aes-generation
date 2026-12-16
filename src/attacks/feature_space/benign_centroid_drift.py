"""TRAIN-only benign-centroid interpolation (Atif and Ali, 2026, Sec. 3.5).

Original rule: x' = (1 - strength) * x + strength * mean(TRAIN benign).
NIDS adaptation: a separate mean for each first-20 packet position/channel;
only observed, applicable, first-sender TRAIN values contribute. Unknown
centroid coordinates and protected source coordinates are never altered.
The shared physical finalizer and independent gate own physical admission.
This is not a hard Lp-radius attack or a PCAP-realizability claim.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import json
from pathlib import Path
from typing import Any, ClassVar, Mapping

import numpy as np
import torch

from attacks.base import FeatureSpaceAttack
from attacks.provenance import (
    authorized_attack_training_indices,
    trained_generator_provenance,
    verify_generator_artifact_provenance,
)
from attacks.result import AttackResult
from core.exceptions import ConfigurationError
from core.packet_schema import CICIOMT2024_FIELDS
from core.registry import DATASETS, register_attack
from core.seed_roles import role_seed
from data.ciciomt2024_source import verified_applicability

_FORMAT_VERSION = 1


def _benign_centroid(
    packets: np.ndarray, occupied: np.ndarray, applicable: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sum physical64 benign TRAIN measurements, never absent/sentinel values.

    Return sums and counts, not means, so bounded batches can be accumulated
    without weighting small and large chunks equally.
    """
    if (packets.ndim != 3 or packets.shape[1:] != (20, 6)
            or packets.dtype != np.float64 or occupied.dtype != np.bool_
            or occupied.shape != packets.shape[:2] or applicable.dtype != np.bool_
            or applicable.shape != packets.shape):
        raise ValueError('Benign centroid requires canonical physical64 and Boolean (20,6) masks')
    if np.any(applicable & ~occupied[..., None]):
        raise ConfigurationError('EVIDENCE_HOLD: applicable padding contradicts occupancy')
    # The source direction defines endpoint ownership; do not average victim
    # response packets into the attacker-controllable benign reference.
    allowed = applicable & occupied[..., None] & (packets[..., 2:3] == 0.0)
    allowed[..., 2] = False  # DIR: fixed, not a drift coordinate
    allowed[..., 4] = False  # FLG: fixed categorical/TCP semantics
    if not np.isfinite(packets[allowed]).all():
        raise ValueError('Nonfinite applicable benign TRAIN measurements')
    return (np.where(allowed, packets, 0.0).sum(axis=0, dtype=np.float64),
            allowed.sum(axis=0, dtype=np.int64))


@register_attack('benign_centroid_drift')
@dataclass(kw_only=True)
class BenignCentroidDriftAttack(FeatureSpaceAttack):
    attack_name: ClassVar[str] = 'benign_centroid_drift'
    operates_on_physical_features: ClassVar[bool] = True
    requires_gradients: ClassVar[bool] = False
    query_based: ClassVar[bool] = False

    strength: float = 0.2
    target_label: int = 0
    checkpoint: str | None = None
    _centroid: np.ndarray | None = field(default=None, init=False, repr=False)
    _support: np.ndarray | None = field(default=None, init=False, repr=False)
    _loaded_seed: int | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.strength, bool) or not np.isfinite(self.strength) or not 0 <= self.strength <= 1:
            raise ValueError('strength must be finite in [0,1] (interpolation, not an Lp radius)')
        if isinstance(self.target_label, bool) or not isinstance(self.target_label, (int, np.integer)) or self.target_label != 0:
            raise ValueError('Registered CICIoMT benign label is 0')
        self.feature_names = tuple(str(name).upper() for name in self.feature_names)
        self.immutable_features = tuple(dict.fromkeys(
            [*(str(name).upper() for name in self.immutable_features), 'DIR', 'FLG']))
        if self.feature_names and self.feature_names != CICIOMT2024_FIELDS:
            raise ValueError('Benign centroid drift requires canonical PL/IAT/DIR/WIN/FLG/TTL order')

    def _checkpoint_path(self, seed: int) -> Path:
        if not self.checkpoint:
            raise ConfigurationError('Benign centroid drift requires a registered fitted checkpoint')
        return Path(str(self.checkpoint).format(seed=int(seed))).expanduser()

    @classmethod
    def train(cls, *, config: Mapping[str, Any], seed: int, gpu: str) -> dict[str, float]:
        """Fit a descriptive statistic from the source classifier's TRAIN only.

        ``train_attack`` supplies a registered, independent surrogate solely
        to attest split/schema provenance. Its weights/outputs are not used.
        """
        del gpu
        block = dict(config['attack'])
        params = {key: value for key, value in block.items()
                  if key not in {'name', 'params', 'variant', 'training'}}
        params.update(dict(block.get('params', {})))
        attack = cls(**params)
        source = config.get('surrogate_model')
        if not isinstance(source, Mapping) or not source.get('enabled', True) or not source.get('checkpoint'):
            raise ConfigurationError('train_attack centroid fitting requires a registered surrogate split source')
        if str(config['dataset']['name']) != 'ciciomt2024':
            raise ConfigurationError('Packet centroid fitter requires registered CICIoMT2024 source')

        # Match the source checkpoint's flat/sequence topology, not a guessed
        # normalization or a new random split. Only source metadata is read.
        source_path = Path(str(source['checkpoint']).format(seed=role_seed(config, 'surrogate', seed)))
        sidecar = source_path.parent / 'training_provenance.json'
        if not sidecar.is_file():
            raise ConfigurationError('Missing registered surrogate training provenance')
        source_meta = json.loads(sidecar.read_text(encoding='utf-8'))
        shape = tuple(int(v) for v in source_meta['input_shape'])
        if shape not in {(120,), (20, 6)}:
            raise ConfigurationError('Surrogate input shape is not the first-20 canonical packet schema')
        dataset_cfg = dict(config['dataset'])
        constructor = DATASETS.get(str(dataset_cfg['name']))
        options = dict(dataset_cfg.get('params', {}))
        if 'flatten' in inspect.signature(constructor).parameters:
            options['flatten'] = len(shape) == 1
        dataset = constructor(**options)
        try:
            if tuple(dataset.feature_names) != CICIOMT2024_FIELDS:
                raise ConfigurationError('Dataset feature identity differs from canonical six fields')
            original, labels = dataset.raw_arrays()
            if dict(dataset.class_mapping).get('benign') != 0:
                raise ConfigurationError('Registered benign class mapping must be 0')
            labels = np.asarray(labels, dtype=np.int64)
            chosen = authorized_attack_training_indices(dataset, labels, config, seed,
                                                         role='surrogate_model')
            benign = chosen[labels[chosen] == attack.target_label]
            if not len(benign):
                raise ConfigurationError('No benign records in authorized TRAIN partition')
            if getattr(dataset, 'raw_traffic', None) is None:
                raise ConfigurationError('EVIDENCE_HOLD: source-bound canonical packet view missing')
            totals = np.zeros((20, 6), dtype=np.float64)
            counts = np.zeros((20, 6), dtype=np.int64)
            # Bound small batches against immutable registered source occurrence
            # IDs. No VAL/TEST samples can enter the fit or centroid support.
            for start in range(0, len(benign), 256):
                indices = benign[start:start + 256]
                # Preserve the registered source layout when binding the clean
                # reference. A flat surrogate requires (B, 120), not (B, 20, 6).
                source_batch = np.asarray(original[indices], dtype=np.float64)
                physical = source_batch.reshape(-1, 20, 6)
                occupied = np.asarray(dataset.valid_mask)[indices]
                ids = tuple(str(dataset.sample_ids[int(i)]) for i in indices)
                bound = dataset.raw_traffic.select(indices).bind_reference(source_batch, occupied, ids)
                applicable = verified_applicability(bound, source_batch, occupied, ids)
                subtotal, subcount = _benign_centroid(physical, occupied, applicable)
                totals += subtotal
                counts += subcount
            center = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
            provenance = trained_generator_provenance(
                dataset, labels, config, seed, source_role='surrogate_model',
                input_shape=shape, feature_names=CICIOMT2024_FIELDS)
            payload = {
                'attack_name': cls.attack_name, 'format_version': _FORMAT_VERSION,
                'seed': int(seed), 'feature_names': CICIOMT2024_FIELDS,
                'input_shape': shape, 'target_label': attack.target_label,
                'artifact_provenance': provenance,
                'centroid': torch.from_numpy(center.copy()),
                'support_counts': torch.from_numpy(counts.copy()),
            }
            path = attack._checkpoint_path(seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + '.tmp')
            torch.save(payload, temporary)
            temporary.replace(path)
            return {'benign_centroid_train_flows': float(len(benign)),
                    'benign_centroid_supported_coordinates': float((counts > 0).sum()),
                    'benign_centroid_supported_measurements': float(counts.sum())}
        finally:
            close = getattr(dataset, 'close', None)
            if callable(close):
                close()

    def _load_centroid(self, seed: int) -> None:
        if self._centroid is not None:
            return
        payload = torch.load(self._checkpoint_path(seed), map_location='cpu', weights_only=True)
        verify_generator_artifact_provenance(payload, getattr(self, 'expected_provenance', None))
        if (payload.get('attack_name') != self.attack_name
                or payload.get('format_version') != _FORMAT_VERSION
                or payload.get('seed') != int(seed)
                or tuple(payload.get('feature_names', ())) != CICIOMT2024_FIELDS
                or tuple(payload.get('input_shape', ())) not in {(120,), (20, 6)}
                or payload.get('target_label') != self.target_label):
            raise ConfigurationError('Centroid checkpoint algorithm/seed/schema mismatch')
        center = np.asarray(payload['centroid'], dtype=np.float64)
        counts = np.asarray(payload['support_counts'], dtype=np.int64)
        if (center.shape != (20, 6) or counts.shape != (20, 6)
                or (counts < 0).any() or not np.isfinite(center).all()):
            raise ConfigurationError('Invalid fitted centroid values or support counts')
        self._centroid = center.copy()
        self._support = (counts > 0).copy()
        self._loaded_seed = int(seed)

    def generate(self, x: Any, y: Any, **kwargs: Any) -> AttackResult:
        """Interpolate one batch; do not query or score any classifier."""
        original = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
        if (original.dtype != np.float64 or original.ndim not in (2, 3)
                or original.shape[1:] not in ((120,), (20, 6))):
            raise ValueError('Benign centroid generation requires physical float64 first-20 packets')
        if self.feature_names != CICIOMT2024_FIELDS or not np.isfinite(original).all():
            raise ValueError('Canonical schema and finite physical64 input required')
        labels = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
        if labels.shape != (len(original),) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError('Labels must match batch rows')
        valid = np.asarray(kwargs.get('valid_mask'))
        applicable = np.asarray(kwargs.get('_source_applicable'))
        if (valid.dtype != np.bool_ or valid.shape != (len(original), 20)
                or applicable.dtype != np.bool_ or applicable.shape != (len(original), 20, 6)):
            raise ConfigurationError('EVIDENCE_HOLD: authoritative occupancy and applicability required')
        if np.any(applicable & ~valid[..., None]):
            raise ConfigurationError('EVIDENCE_HOLD: applicable padding contradicts occupancy')
        self._load_centroid(int(kwargs['seed']))
        assert self._centroid is not None and self._support is not None
        physical = original.reshape(-1, 20, 6)
        permitted = (valid[..., None] & applicable & self._support[None]
                     & (physical[..., 2:3] == 0.0)
                     & (labels[:, None, None] != self.target_label))
        permitted[..., 2] = False
        permitted[..., 4] = False
        for name in self.immutable_features:
            permitted[..., self.feature_names.index(name)] = False
        # The original interpolation is the sole candidate-generation update.
        # Shared finalization owns lattice quantization and physical clipping.
        proposal = np.array(original, dtype=np.float64, copy=True, order='C')
        view = proposal.reshape(-1, 20, 6)
        blended = physical + float(self.strength) * (self._centroid[None] - physical)
        np.copyto(view, blended, where=permitted)
        changed = np.any(view.view(np.uint64) != physical.view(np.uint64), axis=(1, 2))
        candidates = np.any(permitted, axis=(1, 2))
        return AttackResult(
            adversarial=proposal, feature_names=self.feature_names,
            queries=np.zeros(len(original), dtype=np.int64),
            metadata={'attack': self.attack_name, 'strength': float(self.strength),
                      'centroid_seed': self._loaded_seed,
                      'method_diagnostics': {
                          'nonbenign_rows': int(np.count_nonzero(labels != self.target_label)),
                          'supported_rows': int(candidates.sum()),
                          'proposal_changed_rows': int(changed.sum()),
                          'unsupported_or_protected_rows': int(np.count_nonzero((labels != self.target_label) & ~candidates)),
                      }},
        )
