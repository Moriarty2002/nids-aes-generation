"""Bounded source-bound CICIoMT applicability regression (model-free).

The miniature validates source registration logic only, not production PCAP
physical feasibility, source authenticity, or operational authorization.
"""

import numpy as np
import pytest
import torch

from attacks.base import FeatureSpaceAttack
from core.dual_representation import encode_normalized32
from core.packet_schema import CICIOMT2024_FIELDS, CICIOMT2024_PAD_VALUES
from data.ciciomt2024_source import verified_applicability
from test_ciciomt2024_curated_source import miniature, dataset_for


NAMES = CICIOMT2024_FIELDS
PAD = np.asarray([CICIOMT2024_PAD_VALUES[name] for name in NAMES], dtype=np.float64)


def physical_example():
    original = np.broadcast_to(PAD, (2, 20, 6)).copy()
    original[0, 0] = [100., 0., 0., -1., -1., 64.]
    original[1, 0] = [100., 0., 0., 1024., 256., 0.]
    valid = np.zeros((2, 20), dtype=np.bool_)
    valid[:, 0] = True
    applicable = np.zeros((2, 20, 6), dtype=np.bool_)
    applicable[:, 0, :3] = True
    applicable[0, 0, 5] = True
    applicable[1, 0, :] = True
    return original, valid, applicable


@pytest.mark.parametrize('flat', [False, True])
def test_original_optimizer_mask_intersects_declared_applicability(flat):
    physical, valid, applicable = physical_example()
    encoded = encode_normalized32(physical, NAMES, None, None)
    if flat:
        encoded = encoded.reshape(2, 120)
    mask = FeatureSpaceAttack.victim_packet_perturbation_mask(
        torch.from_numpy(encoded), NAMES, valid_mask=valid,
        source_applicable=applicable).reshape(2, 20, 6).numpy().astype(bool)
    assert mask[0, 0].tolist() == [True, True, False, False, False, True]
    assert mask[1, 0].tolist() == [True, True, False, True, True, True]
    assert not mask[:, 1:].any()
    with pytest.raises(ValueError, match='applicability'):
        FeatureSpaceAttack.victim_packet_perturbation_mask(
            torch.from_numpy(encoded), NAMES, valid_mask=valid,
            source_applicable=applicable.astype(np.int8))


def test_bound_source_applicability_survives_cache_release_and_cannot_reorder(miniature):
    with dataset_for(miniature, flatten=False) as dataset:
        positions = [7, 0, 3]
        physical = dataset.raw_arrays()[0][positions].copy()
        occupied = dataset.valid_mask[positions].copy()
        ids = [dataset.sample_ids[i] for i in positions]
        bound = dataset.raw_traffic.select(positions).bind_reference(physical, occupied, ids)
        dataset.release_raw_features()
        attested = verified_applicability(bound, physical, occupied, ids)
        assert attested.shape == (3, 20, 6) and attested.dtype == np.bool_
        assert not attested.flags.writeable
        with pytest.raises(Exception, match='EVIDENCE_HOLD'):
            verified_applicability(bound, physical[[1, 0, 2]], occupied, ids)
        with pytest.raises(Exception, match='EVIDENCE_HOLD'):
            verified_applicability(bound, physical, occupied, ids[::-1])
        with pytest.raises(Exception, match='EVIDENCE_HOLD'):
            verified_applicability(dataset.raw_traffic, physical, occupied, ids)


class _NeverRunGenerator(FeatureSpaceAttack):
    attack_name = 'pgd'
    hard_budget_norm = 'linf'
    epsilon = 0.1
    clip_min = None
    clip_max = None

    def generate(self, x, y, **kwargs):
        raise AssertionError('CONCRETE_GENERATOR_WAS_INVOKED')


def _hard_linf_adapter(pl_ceiling):
    return _NeverRunGenerator(
        feature_names=NAMES, immutable_features=('DIR', 'FLG'),
        physical_finalizer='hard_linf_budget_aware',
        clip_ranges={'PL': (0., pl_ceiling), 'IAT': (0., 1e6),
                     'WIN': (0., 65535.), 'TTL': (0., 255.)},
    )


def test_unsupported_preflight_never_enters_concrete_generator():
    """Model-free sentinel: ineligible source must stop before query-producing code."""
    from attacks._physical_linf_finalizer import prepare

    physical, valid, applicable = physical_example()
    physical = physical[:1].copy()
    valid = valid[:1].copy()
    applicable = applicable[:1].copy()
    mean, std = np.zeros(6, dtype=np.float64), np.ones(6, dtype=np.float64)
    encoded = encode_normalized32(physical, NAMES, mean, std)
    attack = _hard_linf_adapter(70.)
    context = prepare(attack, encoded, physical,
        dict(valid_mask=valid, _source_applicable=applicable,
             normalization_mean=mean, normalization_std=std))
    assert context.eligible.tolist() == [False]

    with pytest.raises(ValueError, match='METHOD_UNSUPPORTED'):
        attack.generate(encoded, np.zeros(len(encoded), dtype=np.int64),
            valid_mask=valid, _source_applicable=applicable,
            normalization_mean=mean, normalization_std=std,
            _clean_authoritative_physical=physical)


def test_mixed_eligibility_fails_closed_with_exact_rows_and_ids():
    """Do not subset a published optimizer batch or silently skip a TCP/UDP row."""
    from attacks._physical_linf_finalizer import prepare, require_method_support

    physical, valid, applicable = physical_example()
    physical[0, 0, 0] = 200.  # canonical-valid but outside declared method PL range
    mean, std = np.zeros(6, dtype=np.float64), np.ones(6, dtype=np.float64)
    encoded = encode_normalized32(physical, NAMES, mean, std)
    attack = _hard_linf_adapter(150.)
    kwargs = dict(valid_mask=valid, _source_applicable=applicable,
                  normalization_mean=mean, normalization_std=std)
    context = prepare(attack, encoded, physical, kwargs)
    assert context.eligible.tolist() == [False, True]
    with pytest.raises(ValueError, match='METHOD_UNSUPPORTED') as blocked:
        require_method_support(context, row_offset=37, source_ids=('udp-id', 'tcp-id'))
    assert 'row=37 id=udp-id' in str(blocked.value)
    assert 'physical_range:PL' in str(blocked.value)
    assert 'tcp-id' not in str(blocked.value)
    assert 'Entire batch held' in str(blocked.value)
    with pytest.raises(ValueError, match='METHOD_UNSUPPORTED'):
        attack.generate(encoded, np.zeros(2, dtype=np.int64),
                        _clean_authoritative_physical=physical, **kwargs)


def test_supported_unchanged_source_is_noop_not_method_unsupported():
    """Validate the no-op result without executing an attack or classifier."""
    from attacks._physical_linf_finalizer import prepare, require_method_support, finalize
    from attacks.result import AttackResult

    physical, valid, applicable = physical_example()
    physical, valid, applicable = physical[:1], valid[:1], applicable[:1]
    mean, std = np.zeros(6, dtype=np.float64), np.ones(6, dtype=np.float64)
    encoded = encode_normalized32(physical, NAMES, mean, std)
    attack = _hard_linf_adapter(1500.)
    context = prepare(attack, encoded, physical,
        dict(valid_mask=valid, _source_applicable=applicable,
             normalization_mean=mean, normalization_std=std))
    assert context.eligible.tolist() == [True]
    require_method_support(context)
    result = finalize(attack, AttackResult(adversarial=encoded.copy(), feature_names=NAMES), context)
    assert result.metadata['physical_projection']['reasons'] == ['physical_noop']
    assert result.metadata['physical_projection']['counts']['method_unsupported'] == 0
    assert np.array_equal(result.authoritative_physical.view(np.uint64), physical.view(np.uint64))
