"""Explicit evaluation treatments; this is capability data, not another registry.

Native equations and intrinsic limits stand. Unbounded removes only an explicit
hard Lp radius from the named NIDS treatment, never physical or oracle limits.
"""
from __future__ import annotations

from enum import Enum
import hashlib
from numbers import Integral, Real
from typing import Any, Mapping

import numpy as np
import torch

from constraints.budget import check_final_budget
from core.dual_representation import decode_physical64, encode_normalized32, stats_views


class BudgetMode(str, Enum):
    NATIVE = 'native'
    UNBOUNDED = 'unbounded'


TREATMENTS = {
    'fgsm': ('linf', 'fgsm_no_hard_radius_adaptation', 'implemented'),
    'bim': ('linf', 'bim_unprojected_radius_adaptation', 'implemented'),
    'pgd': ('linf', 'pgd_unprojected_radius_adaptation', 'implemented'),
    'nids_constrained_pointwise': ('linf', 'pointwise_no_linf_radius_NIDS_adaptation', 'implemented'),
    'nids_gan': ('l2', 'nids_gan_no_hard_l2_acceptance', 'implemented'),
    'tdtce': ('linf', 'tdtce_no_linf_clip_adaptation', 'implemented'),
    **{name: (None, 'native_no_hard_lp_norm', 'natively_no_hard_norm')
       for name in ('cw', 'deepfool', 'jsma', 'a2pm')},
    'benign_centroid_drift': (None, 'native_centroid_interpolation', 'natively_no_hard_norm'),
    'amd_gan': (None, 'not_per_flow_evasion', 'not_applicable'),
    'trades': ('linf', 'defense_primitive_not_applicable', 'not_applicable'),
    'transformer_gan': (None, 'native_surrogate_distilled_packet_transformer', 'natively_no_hard_norm'),
    # These methods are released only through the registered PCAP workflow.
    # This status does not authorize an unqualified learned checkpoint.
    **{name: (None, 'registered_native_pcap_conditional', 'conditional')
       for name in ('deepred', 'mirage', 'tantra')},
    'problem_space_dummy': (None, 'diagnostic_only_not_a_native_attack', 'blocked'),
}
_REUSABLE_GENERATORS = frozenset({'nids_gan', 'tdtce', 'a2pm', 'benign_centroid_drift'})
FINALIZER_VERSION = 'hard_linf_budget_aware_v1'
_HARD_FINALIZER_METHODS = frozenset({'fgsm', 'bim', 'pgd', 'nids_constrained_pointwise', 'tdtce'})


def resolve_finalizer(name: str, mode: str, requested: Any = 'auto') -> dict[str, Any]:
    if not isinstance(requested, str) or requested not in {
            'auto', 'continuous', 'lattice', 'hard_linf_budget_aware'}:
        raise ValueError('attack.physical_finalizer must be auto | continuous | lattice | hard_linf_budget_aware')
    effective = requested
    if requested == 'auto':
        effective = ('hard_linf_budget_aware' if mode == 'native' else 'lattice') if name == 'fgsm' else 'continuous'
        if name == 'trades':
            effective = 'lattice'
    if effective == 'hard_linf_budget_aware':
        if mode != 'native':
            raise ValueError('hard_linf_budget_aware requires native budget_mode')
        if name not in _HARD_FINALIZER_METHODS:
            raise ValueError(f'{name}: hard_linf_budget_aware is unsupported; method-specific compatibility is required')
    if name in {'deepred', 'mirage', 'tantra', 'problem_space_dummy'} and requested != 'auto':
        raise ValueError(f'{name}: physical_finalizer is only available for feature-space methods')
    return dict(requested=requested, effective=effective,
                version=FINALIZER_VERSION if effective == 'hard_linf_budget_aware' else None)


def finalizer_receipt(attack: Any) -> dict[str, Any]:
    return resolve_finalizer(getattr(attack, 'attack_name', type(attack).__name__),
                             validate_mode(getattr(attack, 'budget_mode', 'native')),
                             getattr(attack, 'physical_finalizer', 'auto'))


def encoded_budget_failures(proposal: np.ndarray, clean: np.ndarray, budget: Any) -> np.ndarray:
    """Optimizer-space counterpart of the independent physical comparator.

    Widen *before* subtracting float32 coordinates. Physical stages use the
    independent comparator itself, avoiding a decode of normalized clean truth.
    """
    if proposal.dtype != np.float32 or clean.dtype != np.float32 or proposal.shape != clean.shape:
        raise ValueError('Budget diagnostics require aligned normalized float32 arrays')
    if not np.isfinite(proposal).all() or not np.isfinite(clean).all():
        raise ValueError('Budget diagnostics require finite encodings')
    differences = np.abs(proposal.reshape(len(proposal), -1).astype(np.float64)
                         - clean.reshape(len(clean), -1).astype(np.float64))
    limit = max(float(budget.epsilon), float(np.float32(budget.epsilon)))
    return (~np.all(differences <= limit, axis=1) if budget.norm == 'linf' else
            np.sqrt(np.einsum('ij,ij->i', differences, differences)) > limit)


def capture_budget_stages(attack: Any, proposal: Any, clean: Any, names: tuple[str, ...],
                          mean: Any, std: Any) -> tuple[np.ndarray, np.ndarray] | None:
    budget = attack.final_budget_contract()
    if budget is None:
        return None
    def numpy(value):
        return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    proposal, clean = numpy(proposal), numpy(clean)
    if clean.dtype != np.float64:
        raise TypeError('Budget diagnostics require authoritative physical64 clean truth')
    physical = (proposal if attack.operates_on_physical_features else
                decode_physical64(proposal, names, mean, std))
    conversion = ~check_final_budget(physical, clean, names, budget, mean, std)
    optimizer = (conversion.copy() if attack.operates_on_physical_features else
                 encoded_budget_failures(proposal, encode_normalized32(clean, names, mean, std), budget))
    return optimizer, conversion


def normalization_identity(clean: np.ndarray, names: tuple[str, ...], mean: Any, std: Any) -> str:
    mu, sigma = stats_views(clean, names, mean, std)
    return hashlib.sha256(mu.astype('<f8').tobytes()+sigma.astype('<f8').tobytes()).hexdigest()


def budget_stage_counts(optimizer: np.ndarray, conversion: np.ndarray, final: np.ndarray) -> dict[str, int]:
    if any(v.dtype != np.bool_ or v.ndim != 1 or v.shape != final.shape
           for v in (optimizer, conversion, final)):
        raise ValueError('Budget stage masks must be aligned boolean per-record vectors')
    return dict(attempted_count=len(final), optimizer_out_of_budget_count=int(optimizer.sum()),
                conversion_introduced_budget_overrun_count=int((~optimizer & conversion).sum()),
                finalizer_introduced_budget_overrun_count=int((~conversion & final).sum()),
                final_out_of_budget_count=int(final.sum()),
                optimizer_overrun_persisted_to_final_count=int((optimizer & final).sum()),
                finalizer_resolved_budget_overrun_count=int((conversion & ~final).sum()))


def validate_mode(value: Any) -> str:
    if not isinstance(value, str) or value not in ('native', 'unbounded'):
        raise ValueError('attack.budget_mode must be native | unbounded (a string)')
    return str(value.value if isinstance(value, BudgetMode) else value)


def contract(name: str, mode: Any = 'native') -> dict[str, Any]:
    mode = validate_mode(mode)
    norm, variant, status = TREATMENTS.get(name, (None, 'native_unclassified', 'blocked'))
    if mode == 'unbounded' and status not in {'implemented', 'natively_no_hard_norm'}:
        raise ValueError(f'{name}: unbounded is unsupported ({variant}); supported mode: native')
    effective = (f'unbounded_no_hard_{norm}' if mode == 'unbounded' and norm else
                 f'native_hard_{norm}' if norm else variant)
    return dict(budget_mode_requested=mode, budget_mode_effective=effective,
                variant=variant if mode == 'unbounded' else 'native',
                method=name, support_status=status)


def _numeric(parameters: Mapping[str, Any]) -> None:
    for key in ('epsilon', 'alpha'):
        if key not in parameters:
            continue
        value = parameters[key]
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not np.isfinite(value) or value < 0
                or value > float(np.finfo(np.float32).max)):
            raise ValueError(f'{key} must be a finite nonnegative float32-representable number')
    for key in ('steps', 'max_queries', 'init_queries', 'binary_steps'):
        if key in parameters:
            value = parameters[key]
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
                    or value < (0 if key == 'binary_steps' else 1)):
                raise ValueError(f'{key} must be an integer >= {0 if key == "binary_steps" else 1}')


def validate_configuration(block: Mapping[str, Any], *, action: str | None = None) -> dict[str, Any]:
    params = block.get('params', {})
    if not isinstance(params, Mapping):
        raise ValueError('attack.params must be a mapping')
    if {'discrete_projection', 'physical_projection_policy'} & (set(block) | set(params)):
        raise ValueError('obsolete attack projection controls; use physical_finalizer')
    if 'physical_finalizer' in block and 'physical_finalizer' in params:
        raise ValueError('Declare physical_finalizer once')
    if 'budget_mode' in params:
        raise ValueError('Declare budget_mode once at attack.budget_mode, never in attack.params')
    result = contract(str(block.get('name', '')), block.get('budget_mode', 'native'))
    result['physical_finalizer'] = resolve_finalizer(result['method'], result['budget_mode_requested'],
        params.get('physical_finalizer', block.get('physical_finalizer', 'auto')))
    _numeric({**block, **params})
    if action == 'train_attack' and result['budget_mode_requested'] == 'unbounded':
        raise ValueError('unbounded is an evaluation-only treatment; train_attack requires native mode')
    return result


def validate_attack(attack: Any) -> dict[str, Any]:
    result = contract(getattr(attack, 'attack_name', type(attack).__name__),
                      getattr(attack, 'budget_mode', 'native'))
    _numeric({key: getattr(attack, key) for key in
              ('epsilon', 'alpha', 'steps', 'max_queries', 'init_queries', 'binary_steps')
              if hasattr(attack, key)})
    result['physical_finalizer'] = finalizer_receipt(attack)
    if result['physical_finalizer']['effective'] == 'hard_linf_budget_aware' and attack.hard_budget_norm != 'linf':
        raise ValueError('hard_linf_budget_aware requires a registered native Linf budget')
    if result['method'] == 'nids_constrained_pointwise' and not 0 < attack.epsilon <= 1:
        raise ValueError('Pointwise epsilon must satisfy 0 < epsilon <= 1 in either budget_mode')
    if result['method'] == 'nids_constrained_pointwise' and result['budget_mode_requested'] == 'unbounded':
        protected = set(attack.immutable_features) | {'DIR', 'FLG', 'FEAT_PAD_MASK'}
        limits = {'PL':1500., 'WIN':65535., 'TTL':255., 'IAT':float('inf')}
        for name in set(attack.feature_names) - protected:
            bounds = attack.clip_ranges.get(name) if isinstance(attack.clip_ranges, Mapping) else None
            if name not in limits or bounds is None or len(bounds) != 2:
                raise ValueError(f'Pointwise unbounded requires declared finite legal support for {name}')
            lo, hi = map(float, bounds)
            if not np.isfinite([lo, hi]).all() or lo < 0 or lo > hi or lo > limits[name]:
                raise ValueError(f'Pointwise unbounded has invalid legal support for {name}')
            if name != 'IAT' and np.ceil(lo) > np.floor(min(hi, limits[name])):
                raise ValueError(f'Pointwise unbounded has empty integer support for {name}')
    return result


def training_configuration(config: Mapping[str, Any]) -> dict[str, Any]:
    """Only these validated evaluation-only modes share unchanged fitted weights.

    All scientific TRAIN parameters and artifact locators remain in this view.
    The existing provenance/registry functions still own their usual exclusions.
    """
    result = dict(config)
    if str(result.get('name')) in _REUSABLE_GENERATORS:
        validate_configuration(result)
        result.pop('budget_mode', None)
        result.pop('physical_finalizer', None)
        if isinstance(result.get('params'), Mapping):
            result['params'] = {k:v for k,v in result['params'].items() if k != 'physical_finalizer'}
    if str(result.get('name')) == 'benign_centroid_drift':
        # Centroid fitting does not depend on interpolation strength. The same
        # verified TRAIN artifact must support the paper's epsilon sweep.
        result['params'] = {k:v for k,v in dict(result.get('params', {})).items()
                            if k != 'strength'}
    return result


def attack_receipt(attack: Any, *, seed_provider: str | None = None) -> dict[str, Any]:
    result = validate_attack(attack)
    final = attack.final_budget_contract()
    result.update(final_hard_budget=None if final is None else
                  dict(norm=final.norm, epsilon=final.epsilon, domain=final.domain),
                  declared_epsilon=getattr(attack, 'epsilon', None),
                  initialization=('clean' if result['method'] in {'fgsm', 'bim'} or
                                  (result['method'] == 'pgd' and attack.budget_mode == 'unbounded')
                                  else 'epsilon_uniform' if result['method'] == 'pgd'
                                  else ('uniform_legal_support_then_round' if attack.budget_mode == 'unbounded'
                                        else 'uniform_epsilon_intersection_then_round')
                                  if result['method'] == 'nids_constrained_pointwise'
                                  else 'native'),
                  training_identity=('unchanged_native_generator' if result['method'] in _REUSABLE_GENERATORS else None),
                  epsilon_role=('finite_signed_step' if result['method'] == 'fgsm' else
                                'retained_soft_l2_hinge' if result['method'] == 'nids_gan' else
                                'inactive_radius' if attack.budget_mode == 'unbounded' and hasattr(attack, 'epsilon')
                                else 'native'),
                  intrinsic_limits={key: getattr(attack, key) for key in
                      ('alpha', 'steps', 'max_queries', 'init_queries', 'binary_steps',
                       'gamma', 'max_iter', 'max_iterations', 'overshoot') if hasattr(attack, key)})
    if result['method'] == 'nids_constrained_pointwise':
        # Distinguish the actual initialization from the final normalized cap.
        # The provider is supplied by the generation result or validated cache.
        relative = attack.relative_init_fraction
        if seed_provider is not None:
            result['initialization'] = 'external_adversarial_seed'
        elif relative is not None:
            result['initialization'] = 'source_relative'
        result.update(relative_fraction=relative, seed_provider=seed_provider,
                      zero_source='frozen' if relative is not None else None)
    return result


def require_finite(*values: Any) -> None:
    """NaN gradients must not turn into a seemingly harmless signed update."""
    if any(not bool(torch.isfinite(v).all()) for v in values):
        raise ValueError('Nonfinite attack optimization value')
