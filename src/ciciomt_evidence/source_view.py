"""Canonical model-free input view for one independently designated source flow.

This bounded evidence view uses independently committed statistics and context.
The registered clean-data adapter does not infer packet ownership or authorize
candidate generation.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Mapping

import numpy as np

from core.dual_representation import encode_normalized32
from core.packet_schema import (CICIOMT2024_FIELDS, CICIOMT2024_PAD_VALUES,
                                validate_clean_window)
from . import capture
from .binding import scope
from .interfaces import slice_proof


@dataclass(frozen=True, init=False)
class CanonicalWindow:
    """Immutable, checked clean representation, not independent source authority.

    Both clean constructors use this same validation and forward encoding.
    Callers must establish statistics and applicability provenance separately.
    """
    physical: np.ndarray
    normalized: np.ndarray
    occupied: np.ndarray
    applicable: np.ndarray

    def __init__(self, physical: np.ndarray, occupied: np.ndarray,
                 applicable: np.ndarray, *, mean: np.ndarray, std: np.ndarray) -> None:
        if not all(isinstance(array, np.ndarray) for array in (physical, occupied, applicable)):
            raise TypeError('Canonical physical and masks must be ndarrays')
        validate_clean_window(physical, occupied, applicable)
        # Bounded bytes-backed snapshots cannot be made writable and never
        # alias the caller's data. Do not coerce either mask or physical dtype.
        for name, array in (('physical', physical), ('occupied', occupied),
                            ('applicable', applicable)):
            snapshot = np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)
            object.__setattr__(self, name, snapshot)
        if mean is None or std is None:
            raise ValueError('CLEAN_STATISTICS_REQUIRED')
        normalized = encode_normalized32(self.physical[None], CICIOMT2024_FIELDS, mean, std)[0]
        if not np.isfinite(normalized).all():
            raise ValueError('NONFINITE_NORMALIZED32')
        snapshot = np.frombuffer(normalized.tobytes(), dtype=np.float32).reshape(self.physical.shape)
        object.__setattr__(self, 'normalized', snapshot)

    def receipt(self) -> dict:
        return dict(physical64_bits=self.physical.view(np.uint64).tolist(),
                    normalized32_bits=self.normalized.view(np.uint32).tolist(),
                    occupied=self.occupied.tolist(), applicable=self.applicable.tolist())


def canonical_window(flow: Mapping[str, Any], statistics_bytes: bytes,
                     statistics_pin: str) -> CanonicalWindow:
    """Check first20 consistency before encoding with pinned statistics.

    The supplied applicability is separate evidence, not inferred from values.
    This consistency check does not replace independent physical validation.
    """
    capture.require(type(statistics_bytes) is bytes and
                    capture.digest(statistics_bytes) == statistics_pin,
                    'STATISTICS_IDENTITY_MISMATCH')
    stats = json.loads(statistics_bytes)
    stats = {name: np.asarray(stats[name], dtype=np.float32) for name in ('mean', 'std')}
    visible = flow.get('visible')
    stored = flow.get('physical')
    capture.require(type(stored) is list, 'MALFORMED_PHYSICAL_MEASUREMENT')
    rows = stored[:20]
    capture.require(type(visible) is int and 1 <= visible <= 20 and
                    len(rows) == visible, 'VISIBLE_WINDOW_COUNT_MISMATCH')
    # The ledger is decoded JSON-compatible numeric evidence. Do not turn
    # strings, booleans or missing values into apparently valid measurements.
    capture.require(all(
        type(row) is list and len(row) == len(CICIOMT2024_FIELDS) and
        all(type(value) in (int, float) for value in row) for row in rows),
        'MALFORMED_PHYSICAL_MEASUREMENT')
    pad = [CICIOMT2024_PAD_VALUES[name] for name in CICIOMT2024_FIELDS]
    try:
        physical = np.array(rows + [pad] * (20 - visible), dtype=np.float64)
        if any(type(value) is int and int(physical[i, j]) != value
               for i, row in enumerate(rows) for j, value in enumerate(row)):
            raise ValueError('Integer measurement is not exactly representable in float64')
    except (ValueError, TypeError, OverflowError) as exc:
        raise capture.Hold('MALFORMED_PHYSICAL_MEASUREMENT') from exc
    try:
        occupied = np.asarray(flow.get('occupied'))
    except (ValueError, TypeError) as exc:
        raise capture.Hold('BOOLEAN_OCCUPANCY_REQUIRED') from exc
    try:
        applicable = np.asarray(flow.get('window_applicability'))
    except (ValueError, TypeError) as exc:
        raise capture.Hold('BOOLEAN_APPLICABILITY_REQUIRED') from exc
    try:
        window = CanonicalWindow(physical, occupied, applicable,
                                 mean=stats['mean'], std=stats['std'])
    except ValueError as exc:
        raise capture.Hold(str(exc)) from exc
    capture.require(int(window.occupied.sum()) == visible, 'VISIBLE_OCCUPANCY_MISMATCH')
    return window


@dataclass(frozen=True)
class CanonicalSource:
    """An aligned source occurrence view, not authority or a runnable attack input."""
    flow_index: int
    window: CanonicalWindow
    native_source: bytes
    provenance: dict

    def receipt(self) -> dict:
        return {**self.provenance, 'window': self.window.receipt()}


def build_source_view(source: capture.Capture, ledger: Mapping[str, Any],
                      policy: Mapping[str, Any], policy_sha256: str, native_source: bytes,
                      statistics_bytes: bytes, statistics_pin: str) -> CanonicalSource:
    """Require the exact independently scoped target slice, including its suffix.

    The caller supplies separately pinned source and policy evidence and has
    checked frozen parity. Recheck the exact scope against the source ledger;
    no target subset or packet roles are inferred from DIR.
    """
    capture.require(source.role == 'source' and ledger == capture.reconstruct(source),
                    'SOURCE_INVENTORY_MISMATCH')
    capture.require(capture.pin(policy) == policy_sha256 and
                    policy == scope(source, ledger, policy['method'], policy['F'][0],
                                    policy['E'], policy['insert'], policy['protected_retime']),
                    'ROOT_MISMATCH')
    flow_index = next((i for i, flow in enumerate(ledger['flows'])
                       if flow['id'] == policy['flow_id']), None)
    capture.require(flow_index is not None, 'SOURCE_TARGET_MISSING')
    flow = ledger['flows'][flow_index]
    capture.require(flow['members'] == policy['F'], 'SOURCE_TARGET_MEMBERSHIP_MISMATCH')
    native = capture.parse(native_source, source.namespace + '/native', 'source')
    proof = slice_proof(source, native, flow['members'])
    provenance = dict(flow_id=flow['id'], source_sha256=source.artifact,
                      normalization_sha256=statistics_pin,
                      policy_sha256=policy_sha256, method=policy['method'], native_slice=proof,
                      members=[source.identity(i) for i in flow['members']],
                      editable=[source.identity(i) for i in policy['E']],
                      protected=[source.identity(i) for i in policy['Vp']],
                      context=[source.identity(i) for i in policy['K']],
                      visible_members=flow['visible_members'], stored_only=flow['stored_only'],
                      overflow=flow['overflow'], label_verified=False, role_verified=False)
    return CanonicalSource(flow_index, canonical_window(flow, statistics_bytes, statistics_pin),
                           native_source, provenance)
