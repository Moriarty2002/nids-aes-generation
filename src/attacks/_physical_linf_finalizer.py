"""Shared physical final-proposal adaptation, hard_linf_budget_aware_v1.

The attack's optimizer or generator remains unchanged. This optional NIDS
adapter chooses directional wire-legal physical64
values by canonical float32 forward predicates, because lattice rounding can
escape its normalized budget. It is not an author projection or admission gate.
Only coordinate-separable fixed-20 CICIoMT fields are supported. No model access.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from constraints.budget import check_final_budget
from constraints.rules import RuleSet
from core.dual_representation import decode_physical64, encode_normalized32, layout, stats_views
from core.exceptions import UnknownComponentError
from core.packet_schema import (CICIOMT2024_FIELDS, CICIOMT2024_PAD_VALUES,
                                validate_clean_window)
from core.registry import ATTACKS

from ._linf_utils import _bound_tensor, immutable_feature_mask
from .budget_mode import FINALIZER_VERSION
from .result import AttackResult

POLICY = FINALIZER_VERSION
_WIRE_MAX = {'PL': 1500, 'TTL': 255, 'WIN': 65535}
_MUTABLE = {'PL', 'IAT', 'WIN', 'TTL'}


def _numpy(value: Any) -> np.ndarray:
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def physical_ranges(attack: Any) -> dict[str, tuple[float, float]]:
    # Preserve the method's operational range profile, not canonical source truth.
    ranges = {'IAT': (0., float('inf'))}
    for rule in RuleSet.default().rules:
        name = getattr(rule, 'feature', None)
        if name not in _WIRE_MAX:
            continue
        if hasattr(rule, 'lower'):
            ranges[name] = (float(rule.lower), float(rule.upper))
        allowed = getattr(rule, 'allowed_values', None)
        if allowed is not None:
            ranges[name] = (float(min(allowed)), float(max(allowed)))
    for name, (lo, hi) in attack.clip_ranges.items():
        wire_lo, wire_hi = ranges[name]
        ranges[name] = (max(float(lo), wire_lo), min(float(hi), wire_hi))
    return ranges


def validate_config(attack: Any) -> None:
    if attack.attack_name == 'fgsm':
        try:
            fgsm_class = ATTACKS.get('fgsm')
        except UnknownComponentError as exc:
            raise ValueError('Budget-aware physical finalization is FGSM-only') from exc
        if type(attack) is not fgsm_class:
            raise ValueError('Budget-aware physical finalization is FGSM-only')
    if attack.hard_budget_norm != 'linf':
        raise ValueError('Budget-aware physical projection requires a registered Linf budget')
    names = attack.feature_names
    if names != CICIOMT2024_FIELDS:
        raise ValueError('Budget-aware FGSM requires the fixed CICIoMT field schema')
    if not {'DIR', 'FLG'} <= set(attack.immutable_features) or set(attack.immutable_features) - set(names):
        raise ValueError('DIR/FLG must be immutable; unknown immutable fields are unsupported')
    attack.final_budget_contract()
    if ((attack.attack_name == 'fgsm' and set(attack.clip_ranges) != _MUTABLE)
            or set(attack.clip_ranges) - _MUTABLE):
        raise ValueError('Declare independent physical bounds for PL/IAT/WIN/TTL only')
    for name, bounds in attack.clip_ranges.items():
        if len(bounds) != 2:
            raise ValueError(f'Invalid physical bounds for {name}')
        lo, hi = map(float, bounds)
        if not np.isfinite([lo, hi]).all() or lo < 0 or lo > hi:
            raise ValueError(f'Invalid physical bounds for {name}')
        if name in _WIRE_MAX and np.ceil(lo) > min(np.floor(hi), _WIRE_MAX[name]):
            raise ValueError(f'Empty legal integer domain for {name}')
    _normalized_bounds(attack, np.zeros((1, 20, len(names)), np.float32))


def _normalized_bounds(attack: Any, encoded: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    boxes = []
    for value, default in [(getattr(attack, 'clip_min', None), -float('inf')),
                           (getattr(attack, 'clip_max', None), float('inf'))]:
        if value is not None and _numpy(value).size not in (1, len(attack.feature_names), 20*len(attack.feature_names)):
            raise ValueError('Normalized bounds must be scalar, F, or 20F')
        bound = _bound_tensor(value, torch.from_numpy(encoded), attack.feature_names, default=default)
        boxes.append(np.broadcast_to(_numpy(torch.as_tensor(bound, dtype=torch.float32)), encoded.shape)
                     .reshape(len(encoded), 20, -1))
    lower, upper = boxes
    if (np.isnan(lower).any() or np.isnan(upper).any() or np.isposinf(lower).any()
            or np.isneginf(upper).any() or np.any(lower > upper)):
        raise ValueError('Invalid normalized bounds')
    return lower, upper


@dataclass(frozen=True)
class _Context:
    clean: np.ndarray
    encoded: np.ndarray
    valid: np.ndarray
    applicable: np.ndarray
    eligible: np.ndarray
    support_reasons: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    normalizer_hash: str


def prepare(attack: Any, original: Any, clean: Any, kwargs: dict[str, Any]) -> _Context:
    """Fail malformed requests before the original generator's first forward."""
    validate_config(attack)
    x, z = _numpy(clean), _numpy(original)
    physical_mode = attack.operates_on_physical_features
    if x.dtype != np.float64 or z.dtype != (np.float64 if physical_mode else np.float32):
        raise TypeError('Budget-aware FGSM requires physical64 and normalized32 inputs')
    if x.shape != z.shape or len(x) == 0 or layout(x, attack.feature_names)[1] != 20:
        raise ValueError('Budget-aware FGSM requires matching nonempty fixed-20 layouts')
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError('Physical source and optimizer input must be finite')
    mask = _numpy(kwargs.get('valid_mask'))
    if mask.dtype != np.bool_ or mask.shape != (len(x), 20):
        raise ValueError('Authoritative boolean (N,20) valid_mask is required')
    if np.any(mask != (np.arange(20)[None, :] < mask.sum(axis=1)[:, None])):
        raise ValueError('Authoritative packet occupancy must be a prefix')
    applicable = _numpy(kwargs.get('_source_applicable'))
    if applicable.dtype != np.bool_ or applicable.shape != (len(x), 20, len(attack.feature_names)):
        raise ValueError('EVIDENCE_HOLD: source-bound Boolean (N,20,F) applicability is required')
    if tuple(attack.feature_names) != CICIOMT2024_FIELDS:
        raise ValueError('Source applicability requires six canonical CICIoMT fields')
    mean, std = kwargs.get('normalization_mean'), kwargs.get('normalization_std')
    if mean is None or std is None:
        raise ValueError('Explicit source normalization statistics are required')
    mu, sigma = stats_views(x, attack.feature_names, _numpy(mean), _numpy(std))
    canonical = encode_normalized32(x, attack.feature_names, mu.reshape(-1), sigma.reshape(-1))
    if not np.isfinite(canonical).all():
        raise ValueError('Source normalization must produce finite float32')
    if physical_mode:
        if not np.array_equal(np.ascontiguousarray(z).view(np.uint64), np.ascontiguousarray(x).view(np.uint64)):
            raise ValueError('Physical generator input must bit-match the authoritative clean reference')
    elif not np.array_equal(np.ascontiguousarray(z).view(np.uint32), canonical.view(np.uint32)):
        raise ValueError('Optimizer input must bit-match canonical source forward encoding')
    lower, upper = _normalized_bounds(attack, canonical)
    physical = x.reshape(len(x), 20, -1)
    for i in range(len(x)):
        validate_clean_window(physical[i], mask[i], applicable[i])
    eligible = np.ones(len(x), dtype=bool)
    support_reasons = [''] * len(x)
    normalized = canonical.reshape(physical.shape)
    # Method boxes restrict editable coordinates, not source-attested -1
    # sentinels, immutable FLG, or protected original occurrences.
    editable = (mask & (physical[..., attack.feature_names.index('DIR')] == 0.))[..., None] & applicable
    for j, name in enumerate(attack.feature_names):
        if name not in _MUTABLE or name in attack.immutable_features:
            editable[..., j] = False
    outside_box = ((normalized < lower) | (normalized > upper)) & editable
    for row in np.flatnonzero(np.any(outside_box, axis=(1, 2))):
        packet, feature = np.argwhere(outside_box[row])[0]
        support_reasons[row] = f'normalized_box:{attack.feature_names[feature]}:packet{packet}'
        eligible[row] = False
    ranges = physical_ranges(attack)
    for j, name in enumerate(attack.feature_names):
        if name in ranges:
            lo, hi = ranges[name]
            outside_range = ((physical[..., j] < lo) | (physical[..., j] > hi)) & editable[..., j]
            for row in np.flatnonzero(np.any(outside_range, axis=1)):
                if not support_reasons[row]:
                    packet = int(np.flatnonzero(outside_range[row])[0])
                    support_reasons[row] = f'physical_range:{name}:packet{packet}:allowed={lo}..{hi}'
                eligible[row] = False
        sentinel = CICIOMT2024_PAD_VALUES.get(name, 1.)
        eligible &= ~np.any((physical[..., j].view(np.uint64) != np.float64(sentinel).view(np.uint64)) & ~mask, axis=1)
    # The original optimizer decodes DIR in float32 to build its mask. Reject
    # statistics that alias conservative DIR-based protection without changing it.
    tensor = torch.from_numpy(canonical)
    optimizer_mask = attack.victim_packet_perturbation_mask(tensor, attack.feature_names,
        normalization_mean=mu.reshape(-1), normalization_std=sigma.reshape(-1), valid_mask=mask)
    optimizer_mask *= immutable_feature_mask(tensor, attack.feature_names, attack.immutable_features)
    expected = np.broadcast_to((mask & (physical[..., attack.feature_names.index('DIR')] == 0.))[..., None], physical.shape).copy()
    for name in set(attack.immutable_features) | {'DIR'}:
        expected[..., attack.feature_names.index(name)] = False
    disagreement = _numpy(optimizer_mask).reshape(physical.shape).astype(bool) != expected
    if not physical_mode and np.any(disagreement & eligible[:, None, None]):
        raise ValueError('Source normalization cannot preserve conservative DIR-based protection in the original FGSM mask')
    # Hash the exact canonical arithmetic statistics, including F/20F shape.
    # A float32 cast here would alias distinct direct-call float64 transforms.
    digest = hashlib.sha256(mu.astype('<f8').tobytes() + sigma.astype('<f8').tobytes()).hexdigest()
    return _Context(np.array(x, copy=True, order='C'), canonical, mask.copy(), applicable.copy(), eligible,
                    tuple(support_reasons), mu, sigma, lower, upper, digest)


def require_method_support(ctx: _Context, *, row_offset: int = 0,
                           source_ids: tuple[str, ...] | None = None) -> None:
    """Block a mixed or unsupported batch before any generator/model access.

    Skipping only unsupported rows would change the published batch/RNG path.
    The selected population remains unchanged; no attack or ASR is reported
    for a batch held here.
    """
    unsupported = np.flatnonzero(~ctx.eligible)
    if not len(unsupported):
        return
    if source_ids is not None and len(source_ids) != len(ctx.eligible):
        raise ValueError('EVIDENCE_HOLD: preflight source-ID count differs from batch')
    details = []
    for row in unsupported:
        identifier = (f' id={source_ids[row]}' if source_ids is not None else '')
        details.append(f'row={int(row) + row_offset}{identifier} reason={ctx.support_reasons[row]}')
    raise ValueError(
        f'METHOD_UNSUPPORTED: {len(unsupported)}/{len(ctx.eligible)} source rows lie outside '
        f'the hard-Linf method domain ({"; ".join(details)}). Entire batch held before '
        'generation and querying; no candidate, score, or ASR is defined for this batch.'
    )


def _column_encoding(values: np.ndarray, j: int, names: tuple[str, ...], ctx: _Context) -> np.ndarray:
    return encode_normalized32(values[..., None], (names[j],),
                               ctx.mean[..., j].reshape(-1), ctx.std[..., j].reshape(-1))[..., 0]


def _integer_endpoint(x: np.ndarray, direction: np.ndarray, lo: int, hi: int,
                      active: np.ndarray, feasible: Any) -> np.ndarray:
    # Search the entire finite legal wire ray, never an epsilon*std bracket.
    distance = np.where(direction > 0, hi-x, x-lo)
    left = np.zeros(x.shape, np.int64)
    right = np.where(active, distance, 0).astype(np.int64)
    while np.any(left < right):
        pending = left < right
        middle = left + (right-left+1)//2
        fits = feasible(x + direction*middle)
        left = np.where(pending & fits, middle, left)
        right = np.where(pending & ~fits, middle-1, right)
    return x + direction*left


def _iat_endpoint(x: np.ndarray, end: np.ndarray, active: np.ndarray, feasible: Any) -> np.ndarray:
    # Nonnegative finite binary64 values are numerically ordered by their bits.
    # Collapse -0 only in search workspaces; output pristine bits for tied zero.
    start = np.where(x == 0., 0., x).astype(np.float64)
    end = np.where(active, end, start).astype(np.float64)
    end = np.where(end == 0., 0., end)
    increasing = end >= start
    start_rank, end_rank = start.view(np.uint64), end.view(np.uint64)
    left, right = np.minimum(start_rank, end_rank).copy(), np.maximum(start_rank, end_rank).copy()
    for _ in range(64):
        pending = right-left > 1
        if not np.any(pending):
            break
        middle = left + (right-left)//2
        fits = feasible(middle.view(np.float64))
        take_left = np.where(increasing, fits, ~fits) & pending
        left = np.where(take_left, middle, left)
        right = np.where(pending & ~take_left, middle, right)
    endpoint = np.where(increasing, left, right).view(np.float64)
    # If the requested endpoint itself fits, it is the nearest physical point.
    endpoint = np.where(feasible(end), end, endpoint)
    neighbor = np.nextafter(endpoint, np.where(increasing, np.inf, -np.inf))
    inside = np.where(increasing, neighbor <= end, neighbor >= end)
    if np.any(active & inside & feasible(neighbor)):
        raise RuntimeError('IAT search did not reach the nearest feasible binary64 endpoint')
    return endpoint


def finalize(attack: Any, result: AttackResult, ctx: _Context) -> AttackResult:
    """Choose a physical candidate; the external gate alone owns admission."""
    budget = attack.final_budget_contract()
    if budget is None or budget.norm != 'linf':
        raise ValueError('Shared hard-Linf finalization requires a native final Linf budget')
    q = _numpy(result.adversarial)
    physical_mode = attack.operates_on_physical_features
    if q.dtype != (np.float64 if physical_mode else np.float32) or q.shape != ctx.clean.shape or not np.isfinite(q).all():
        raise ValueError('Physical proposal must be matching finite float64' if physical_mode else
                         'FGSM proposal must be matching finite normalized float32' if attack.attack_name == 'fgsm' else
                         'Proposal must be matching finite normalized float32')
    if tuple(result.feature_names or attack.feature_names) != attack.feature_names:
        raise ValueError('FGSM proposal schema changed')
    names = attack.feature_names
    decoded = q.copy() if physical_mode else decode_physical64(q, names, ctx.mean.reshape(-1), ctx.std.reshape(-1))
    if not np.isfinite(decoded).all():
        raise ValueError('Decoded FGSM proposal must be finite')
    x = ctx.clean.reshape(len(q), 20, -1)
    z = ctx.encoded.reshape(x.shape)
    raw = (encode_normalized32(q, names, ctx.mean.reshape(-1), ctx.std.reshape(-1))
           if physical_mode else q).reshape(x.shape)
    a = decoded.reshape(x.shape)
    output = ctx.clean.copy(); p = output.reshape(x.shape)
    limit = max(float(attack.epsilon), float(np.float32(attack.epsilon)))
    changed_from_proposal = np.zeros(len(q), dtype=bool)
    ranges = physical_ranges(attack)
    for j, name in enumerate(names):
        if name not in _MUTABLE or name in attack.immutable_features:
            continue
        direction = np.sign(a[..., j]-x[..., j]) if physical_mode else np.sign(raw[..., j].astype(np.float64) - z[..., j].astype(np.float64))
        active = (ctx.eligible[:, None] & ctx.valid & ctx.applicable[...,j] & (x[..., names.index('DIR')] == 0.)
                  & (direction != 0.) & ((a[..., j]-x[..., j])*direction > 0.) & (attack.epsilon > 0.))
        if not np.any(active):
            continue
        lo, hi = ranges[name]
        # Keep invalid rows out of rank/integer workspaces without repairing the
        # authoritative output. Protected valid coordinates remain singletons.
        start = np.where(active, x[..., j], np.clip(x[..., j], lo, hi)).astype(np.float64)

        def feasible(values: np.ndarray) -> np.ndarray:
            encoded = _column_encoding(values, j, names, ctx)
            return (np.isfinite(encoded) & (values >= lo) & (values <= hi)
                    & (encoded >= ctx.lower[..., j]) & (encoded <= ctx.upper[..., j])
                    & (np.abs(encoded.astype(np.float64)-z[..., j].astype(np.float64)) <= limit))

        if name in _WIRE_MAX:
            low, high = int(np.ceil(lo)), min(int(np.floor(hi)), _WIRE_MAX[name])
            start = np.where(active, start, low)
            endpoint = _integer_endpoint(start, direction, low, high, active, feasible)
            ray_lo, ray_hi = np.minimum(start, endpoint), np.maximum(start, endpoint)
            below = np.clip(np.floor(a[..., j]), ray_lo, ray_hi)
            above = np.clip(np.ceil(a[..., j]), ray_lo, ray_hi)
            db, da = np.abs(below-a[..., j]), np.abs(above-a[..., j])
            cb, ca = np.abs(below-start), np.abs(above-start)
            choose_below = (db < da) | ((db == da) & ((cb < ca) | ((cb == ca) & (below <= above))))
            selected = np.where(choose_below, below, above)
        else:
            end = np.clip(a[..., j], lo, hi)
            selected = _iat_endpoint(start, end, active, feasible)
        if np.any(active & ~feasible(selected)):
            raise RuntimeError('Physical projection violated its canonical coordinate predicate')
        move = active & (selected != x[..., j])
        np.copyto(p[..., j], selected, where=move)
        changed_from_proposal |= np.any(active & (selected != a[..., j]), axis=1)

    attack._restore_protected_values(output, ctx.clean, names,
                                     valid_mask=ctx.valid, source_applicable=ctx.applicable)
    encoded = encode_normalized32(output, names, ctx.mean.reshape(-1), ctx.std.reshape(-1))
    physical_change = np.any(p != x, axis=(1, 2))
    effective = np.any(encoded.reshape(x.shape) != z, axis=(1, 2))
    reasons = np.full(len(q), 'source_effective', dtype=object)
    reasons[~physical_change] = 'physical_noop'
    reasons[physical_change & ~effective] = 'source_encoded_noop'
    reasons[~ctx.eligible] = 'method_unsupported'
    restore = ~ctx.eligible | ~physical_change | ~effective
    np.copyto(output, ctx.clean, where=restore.reshape((-1,) + (1,)*(output.ndim-1)))
    encoded = encode_normalized32(output, names, ctx.mean.reshape(-1), ctx.std.reshape(-1))
    if not check_final_budget(output, ctx.clean, names, budget,
                              ctx.mean.reshape(-1), ctx.std.reshape(-1)).all():
        raise RuntimeError('Physical finalizer exceeded the unchanged hard budget')
    result.authoritative_physical = output
    result.adversarial = (torch.as_tensor(encoded, device=result.adversarial.device)
                          if isinstance(result.adversarial, torch.Tensor) else encoded)
    counts = {reason: int(np.count_nonzero(reasons == reason)) for reason in
              ('method_unsupported', 'physical_noop', 'source_encoded_noop', 'source_effective')}
    result.metadata.update(clean_baseline_provenance='pre_normalization_physical',
                           dual_authoritative_representation=True,
                           source_domain='physical_float64' if physical_mode else 'normalized_float32',
                           range_clipping_enabled=True, range_clipping_applied=True,
                           lattice_projection_enabled=True, lattice_projection_applied=True)
    result.metadata['physical_projection'] = dict(policy=POLICY, norm='linf', epsilon=float(attack.epsilon),
        normalization_sha256=ctx.normalizer_hash, counts=counts, projected_count=int(changed_from_proposal.sum()),
        reasons=reasons.tolist(), effective_mask=(ctx.eligible & physical_change & effective).tolist())
    return result
