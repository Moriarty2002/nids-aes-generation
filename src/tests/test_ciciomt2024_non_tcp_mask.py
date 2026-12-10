"""Bounded model-free CICIoMT fixed-coordinate applicability controls.

These synthetic masks prove numerical consistency only; they do not prove
registered source identity, a physical-PCAP candidate, or operational release.
"""

import numpy as np
import pytest
import torch

from constraints.gatekeeper import UniversalConstraintGatekeeper
from constraints.budget import FinalAttackBudget
from constraints.rules import DirectionalImmutabilityRule, RangeRule, RuleSet
from core.dual_representation import (
    _restore_target_physical_protected_inplace,
    encode_normalized32,
)
from core.packet_schema import CICIOMT2024_FIELDS, CICIOMT2024_PAD_VALUES
from attacks.base import FeatureSpaceAttack
from attacks._physical_linf_finalizer import prepare
from attacks.feature_space.nids_constrained_pointwise import NIDSConstrainedPointwiseAttack


NAMES = CICIOMT2024_FIELDS
PAD = np.asarray([CICIOMT2024_PAD_VALUES[name] for name in NAMES], dtype=np.float64)


class _ProjectionOnly(FeatureSpaceAttack):
    def generate(self, x, y, **kwargs):
        raise AssertionError('Model-free test must not generate attacks')


def clean_pair():
    """One occupied non-TCP, one protected TCP, remaining canonical padding."""
    physical = np.broadcast_to(PAD, (1, 20, 6)).copy()
    physical[0, 0] = (80., 0., 0., -1., -1., 64.)
    physical[0, 1] = (80., 1., 1., 0., 0., 0.)
    occupied = np.zeros((1, 20), dtype=np.bool_)
    occupied[0, :2] = True
    applicable = np.zeros((1, 20, 6), dtype=np.bool_)
    applicable[0, 0, :3] = True
    applicable[0, 0, 5] = True
    applicable[0, 1] = True
    return physical, occupied, applicable


def gate(candidate, source, occupied, applicable, *, rules=None, method_ranges=None):
    return UniversalConstraintGatekeeper(rules=rules).validate(
        encode_normalized32(candidate, NAMES, None, None), NAMES,
        authoritative_physical=candidate,
        original_physical=source,
        valid_mask=occupied,
        source_applicable=applicable,
        method_ranges=method_ranges,
    )


@pytest.mark.parametrize('flat', [False, True])
def test_source_and_candidate_canonical_sentinels_and_tcp_zero(flat):
    source, occupied, applicable = clean_pair()
    candidate = source.copy()
    candidate[0, 0, 0] += 1.
    if flat:
        source = source.reshape(1, 120)
        candidate = candidate.reshape(1, 120)
    result = gate(candidate, source, occupied, applicable)
    assert result.accepted.tolist() == [True]
    assert result.metadata['canonical_applicability_checked'] is True


def test_tcp_nine_bit_flag_and_non_tcp_not_false_rejected():
    source, occupied, applicable = clean_pair()
    source[0, 1, 4] = 256.
    assert gate(source, source, occupied, applicable).accepted.tolist() == [True]


def test_nonapplicable_change_and_protected_packet_rejected_independently():
    source, occupied, applicable = clean_pair()
    edited = source.copy()
    edited[0, 0, 3] = 0.
    result = gate(edited, source, occupied, applicable)
    assert not result.accepted[0]
    assert 'inapplicable_field_changed' in {v.rule for v in result.violations}
    edited = source.copy()
    edited[0, 1, 0] = 90.
    result = gate(edited, source, occupied, applicable)
    assert not result.accepted[0]
    assert 'directional_immutability' in {v.rule for v in result.violations}


def test_nonapplicable_ttl_signed_zero_and_padding_bits():
    source, occupied, applicable = clean_pair()
    source[0, 0, 5] = 0.
    applicable[0, 0, 5] = False  # IPv6/ARP-style TTL inapplicability
    edited = source.copy()
    edited[0, 0, 5] = np.float64(-0.)
    result = gate(edited, source, occupied, applicable)
    assert not result.accepted[0]
    assert 'inapplicable_field_changed' in {v.rule for v in result.violations}
    edited = source.copy()
    edited[0, 2, 0] = 1.
    assert not gate(edited, source, occupied, applicable).accepted[0]


def test_contradictory_missing_and_typed_applicability_fail_closed():
    source, occupied, applicable = clean_pair()
    from core.exceptions import ConfigurationError
    with pytest.raises(ConfigurationError, match='EVIDENCE_HOLD'):
        UniversalConstraintGatekeeper().validate(
            encode_normalized32(source, NAMES, None, None), NAMES,
            authoritative_physical=source, original_physical=source,
            valid_mask=occupied)
    forged = applicable.copy()
    forged[0, 0, 3:5] = True
    with pytest.raises(ValueError, match='CONTRADICTORY_PROTOCOL_APPLICABILITY'):
        gate(source, source, occupied, forged)
    with pytest.raises(ValueError, match='Boolean'):
        gate(source, source, occupied, applicable.astype(np.uint8))
    with pytest.raises(ValueError, match='shape|Boolean'):
        gate(source, source, occupied, applicable[:, :1])
    with pytest.raises(ValueError, match='Source applicability'):
        UniversalConstraintGatekeeper().validate(
            encode_normalized32(source, NAMES, None, None), NAMES,
            authoritative_physical=source, source_applicable=applicable,
            valid_mask=occupied, is_problem_space=True,
        )


def test_custom_rule_preserved_and_noop_is_accepted():
    source, occupied, applicable = clean_pair()
    assert gate(source, source, occupied, applicable).accepted.tolist() == [True]
    rules = RuleSet((RangeRule('PL', 0., 70.), DirectionalImmutabilityRule()))
    result = gate(source, source, occupied, applicable, rules=rules)
    assert not result.accepted[0]
    assert 'range' in {v.rule for v in result.violations}


def test_method_range_is_candidate_specific_not_source_canonical_validity():
    source, occupied, applicable = clean_pair()
    changed = source.copy()
    changed[0, 0, 0] = 1510.
    ranges = {'PL': (0., 1500.), 'WIN': (0., 65535.)}
    result = gate(changed, source, occupied, applicable, method_ranges=ranges)
    assert not result.accepted[0]
    assert 'method_range_PL' in {v.rule for v in result.violations}
    unchanged = source.copy()
    unchanged[0, 0, 0] = 1510.
    assert gate(unchanged, unchanged, occupied, applicable, method_ranges=ranges).accepted[0]


@pytest.mark.parametrize('as_torch', [False, True])
def test_applicability_clipping_and_final_restoration(as_torch):
    source, occupied, applicable = clean_pair()
    candidate = source.copy()
    candidate[0, 0, 0] = 1700.  # applicable, must clip to method limit
    candidate[0, 1, 3] = 60000.  # TCP applicable but protected by conservative DIR rule
    candidate[0, 0, 3] = -1.  # inapplicable sentinel, never clip to zero
    if as_torch:
        candidate = torch.from_numpy(candidate)
        clean = torch.from_numpy(source)
    else:
        clean = source
    # No attack or model generation: test only shared post-optimizer routines.
    adapter = _ProjectionOnly(feature_names=NAMES, immutable_features=('DIR', 'FLG'))
    adapter._apply_range_clipping(candidate, NAMES, clip_ranges={'PL': (0., 1500.), 'WIN': (0., 65535.)},
                                  source_applicable=applicable, clean_reference=clean)
    physical = candidate.detach().numpy() if as_torch else candidate
    assert physical[0, 0, 0] == 1500.
    assert physical[0, 0, 3] == -1.
    adapter._restore_protected_values(candidate, clean, NAMES, valid_mask=occupied,
                                      source_applicable=applicable)
    physical = candidate.detach().numpy() if as_torch else candidate
    assert physical[0, 1, 3] == 0.
    assert np.array_equal(physical[0, 2:].view(np.uint64), source[0, 2:].view(np.uint64))
    assert gate(physical, source, occupied, applicable).accepted.tolist() == [True]


def test_unchanged_applicable_clean_observation_is_not_repaired():
    source, occupied, applicable = clean_pair()
    source[0, 0, 0] = 1510.  # canonical-valid but outside method's declared range
    candidate = source.copy()
    adapter = _ProjectionOnly(feature_names=NAMES, immutable_features=('DIR', 'FLG'))
    adapter._apply_range_clipping(candidate, NAMES, clip_ranges={'PL': (0., 1500.)},
                                  source_applicable=applicable, clean_reference=source)
    assert candidate[0, 0, 0] == 1510.


def test_evaluator_restoration_preserves_inapplicable_and_protected_bits():
    source, occupied, applicable = clean_pair()
    candidate = source.copy()
    candidate[0, 0, 3] = 0.
    candidate[0, 1, 0] = 92.
    _restore_target_physical_protected_inplace(candidate, source, NAMES,
        immutable_features=('DIR', 'FLG'), valid_mask=occupied, source_applicable=applicable)
    assert np.array_equal(candidate.view(np.uint64), source.view(np.uint64))


def test_lattice_projection_skips_clean_and_inapplicable_coordinates():
    source, occupied, applicable = clean_pair()
    candidate = source.copy()
    candidate[0, 0, 0] = 80.6
    adapter = _ProjectionOnly(feature_names=NAMES, physical_finalizer='lattice')
    adapter._apply_discrete_lattice_projection(candidate, NAMES,
        source_applicable=applicable, clean_reference=source)
    assert candidate[0, 0, 0] == 81.
    assert candidate[0, 0, 3:5].tolist() == [-1., -1.]
    assert np.array_equal(candidate[0, 1:].view(np.uint64), source[0, 1:].view(np.uint64))


def test_independent_final_budget_still_rejects_normalized_overrun():
    source, occupied, applicable = clean_pair()
    candidate = source.copy()
    candidate[0, 0, 0] += 1.
    gatekeeper = UniversalConstraintGatekeeper()
    normalized = encode_normalized32(candidate, NAMES, None, None)
    result = gatekeeper.validate(normalized, NAMES,
        authoritative_physical=candidate, original_physical=source,
        valid_mask=occupied, source_applicable=applicable,
        attack_budget=FinalAttackBudget(norm='linf', epsilon=0.5),
        budget_normalization_mean=np.zeros(6),
        budget_normalization_std=np.ones(6))
    assert not result.accepted[0]
    assert any(v.rule.startswith('attack_budget_linf') for v in result.violations)


def test_hard_linf_preflight_does_not_invalidate_udp_sentinel():
    source, occupied, applicable = clean_pair()

    class _PreflightOnly(_ProjectionOnly):
        attack_name = 'pgd'
        hard_budget_norm = 'linf'
        epsilon = 0.1

    attack = _PreflightOnly(
        feature_names=NAMES, immutable_features=('DIR', 'FLG'),
        physical_finalizer='hard_linf_budget_aware',
        clip_ranges={'PL': (0., 1500.), 'IAT': (0., 1e6),
                     'WIN': (0., 65535.), 'TTL': (0., 255.)},
    )
    mean = np.zeros(6, dtype=np.float64)
    std = np.ones(6, dtype=np.float64)
    context = prepare(attack, encode_normalized32(source, NAMES, mean, std), source,
        dict(normalization_mean=mean, normalization_std=std,
             valid_mask=occupied, _source_applicable=applicable))
    assert context.eligible.tolist() == [True]
    assert not context.applicable[0, 0, 3:5].any()


def test_attack_mask_copy_cannot_change_independent_evidence():
    from evaluator.engine import _isolated_attack_mask

    _, occupied, applicable = clean_pair()
    for authoritative in (occupied, applicable):
        method_mask = _isolated_attack_mask(authoritative)
        assert method_mask.dtype == np.bool_ and method_mask.shape == authoritative.shape
        assert not np.shares_memory(method_mask, authoritative)
        assert method_mask.flags.writeable is False
        with pytest.raises(ValueError):
            method_mask.flat[0] = not bool(method_mask.flat[0])
        mutable_clone = method_mask.copy()
        mutable_clone[:] = ~mutable_clone
        assert not np.array_equal(mutable_clone, authoritative)
        assert np.array_equal(method_mask, authoritative)


def test_pointwise_coordinate_support_and_protected_noop():
    source, occupied, applicable = clean_pair()
    method = NIDSConstrainedPointwiseAttack(feature_names=NAMES, immutable_features=('DIR', 'FLG'))
    editable = method._eligible_coordinates(source, occupied, applicable).reshape(1, 20, 6)
    assert editable[0, 0].tolist() == [True, True, False, False, False, True]
    assert not editable[0, 1:].any()  # protected TCP packet plus padding
    occupied[0, 0] = False
    occupied[0, 1] = True
    # This mask deliberately has a hole: local coordinate policy still cannot
    # turn inapplicable or protected rows into editable positions.
    assert not method._eligible_coordinates(source, occupied, applicable).any()
