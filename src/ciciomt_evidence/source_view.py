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

from constraints.ciciomt2024_numerical import FIELDS, PAD
from core.dual_representation import encode_normalized32
from . import capture
from .binding import scope
from .interfaces import slice_proof


@dataclass(frozen=True)
class CanonicalWindow:
    physical: np.ndarray
    normalized: np.ndarray
    occupied: np.ndarray
    applicable: np.ndarray

    def receipt(self) -> dict:
        return dict(physical64_bits=self.physical.view(np.uint64).tolist(),
                    normalized32_bits=self.normalized.view(np.uint32).tolist(),
                    occupied=self.occupied.tolist(), applicable=self.applicable.tolist())


def canonical_window(flow: Mapping[str, Any], statistics_bytes: bytes,
                     statistics_pin: str) -> CanonicalWindow:
    """Encode the first20 view with separately verified statistics."""
    capture.require(type(statistics_bytes) is bytes and
                    capture.digest(statistics_bytes) == statistics_pin,
                    'STATISTICS_IDENTITY_MISMATCH')
    stats = json.loads(statistics_bytes)
    stats = {name: np.asarray(stats[name], dtype=np.float32) for name in ('mean', 'std')}
    physical = np.array(flow['physical'][:20] + [PAD.tolist()] * (20 - flow['visible']),
                        dtype=np.float64)
    occupied = np.array(flow['occupied'], dtype=np.bool_)
    applicable = np.array(flow['window_applicability'], dtype=np.bool_)
    normalized = encode_normalized32(physical[None], FIELDS, stats['mean'], stats['std'])[0]
    for array in (physical, normalized, occupied, applicable):
        array.setflags(write=False)
    return CanonicalWindow(physical, normalized, occupied, applicable)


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
