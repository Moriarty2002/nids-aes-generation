"""E5B-P scientific fixtures; synthetic only, no Lee population-policy changes."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from attacks.base import AttackResult
from attacks.feature_space.fgsm import FGSMAttack
from constraints.budget import FinalAttackBudget, check_final_budget
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.dual_representation import encode_normalized32
from core.query_meter import ModelQueryMeter
from models.wrapper import PyTorchModelWrapper

NAMES = ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')
RANGES = {'PL': (0., 1500.), 'IAT': (0., 1e6), 'WIN': (0., 65535.), 'TTL': (0., 255.)}
POLICY = 'hard_linf_budget_aware_v1'


def test_fgsm_default_has_one_canonical_policy_identity():
    from attacks.budget_mode import finalizer_receipt
    assert finalizer_receipt(FGSMAttack())['version'] == POLICY


@pytest.mark.parametrize('policy', ['legacy_round_v1', 'unknown', None])
def test_obsolete_or_unknown_policy_is_not_selectable(policy):
    with pytest.raises(ValueError, match='physical_finalizer'):
        attack(physical_finalizer=policy).generate(None, None)


@pytest.mark.parametrize('change', [dict(physical_finalizer='unknown'), dict(clip_ranges={}),
    dict(feature_names=()), dict(immutable_features=('DIR',))])
def test_default_fgsm_rejects_malformed_physics_before_forward(change):
    clean, mask, names, mean, std = fixture()
    params = dict(feature_names=names, immutable_features=('DIR', 'FLG'),
                  clip_ranges=RANGES, physical_finalizer='auto')
    params.update(change)
    model = PyTorchModelWrapper(nn.Sequential(nn.Flatten(), nn.Linear(120, 2)))
    with ModelQueryMeter(model) as meter, pytest.raises((ValueError, TypeError)):
        FGSMAttack(**params).bind_model(model).generate(
            encode_normalized32(clean, names, mean, std), np.ones(1, np.int64),
            valid_mask=mask, normalization_mean=mean, normalization_std=std,
            _source_applicable=synthetic_applicability(mask),
            _clean_authoritative_physical=clean)
    assert meter.counts.gradient_forward_records == meter.counts.inference_records == 0


def fixture(n=1, flat=False, non_tcp=False, per_position=False):
    """Six-field synthetic source with nonempty prefix occupancy in every row.

    This is numerical test metadata, NOT independent source attestation. The
    companion synthetic_applicability() supplies the declared protocol facts.
    """
    names = NAMES
    pad = [0., 0., -1., -1., -1., 0.]
    clean = np.tile(np.array(pad, np.float64), (n, 20, 1))
    lengths = np.resize([2, 1, 5, 20], n)
    mask = np.arange(20)[None, :] < lengths[:, None]
    clean[mask] = [100., 4., 0., 2048., 2., 64.]
    clean[0, 1, 2] = 1.
    clean[0, 1, 1] = -0.
    if non_tcp:
        clean[0, 0, 3:5] = -1.
    mean = np.zeros(6, np.float32)
    std = np.array([159.45155334472656, 1., 1., 1e4, 1., 1.], np.float32)
    if per_position:
        mean, std = np.tile(mean, 20), np.tile(std, 20)
    if flat:
        clean = clean.reshape(n, -1)
    return clean, mask, names, mean, std


def synthetic_applicability(occupancy, non_tcp=False):
    """Explicit, controlled protocol metadata for model-free numerical tests."""
    result = np.broadcast_to(occupancy[..., None], (*occupancy.shape, 6)).copy()
    if non_tcp:
        result[0, 0, 3:5] = False
    return result


def attack(names=NAMES, **overrides):
    immutable = ('DIR', 'FLG') + (('FEAT_PAD_MASK',) if 'FEAT_PAD_MASK' in names else ())
    args = dict(feature_names=names, immutable_features=immutable,
                clip_ranges=RANGES, physical_finalizer='auto')
    args.update(overrides)
    return FGSMAttack(**args)


def project(clean, mask, names, mean, std, q, **overrides):
    from attacks._physical_linf_finalizer import prepare, finalize
    applicable = overrides.pop('synthetic_applicable', None)
    a = attack(names, **overrides)
    z = encode_normalized32(clean, names, mean, std)
    if applicable is None:
        applicable = synthetic_applicability(mask)
    ctx = prepare(a, z, clean, dict(valid_mask=mask, normalization_mean=mean,
                                    normalization_std=std, _source_applicable=applicable))
    return finalize(a, AttackResult(adversarial=q, feature_names=names), ctx)


def gate(out, clean, mask, names, mean, std, eps=.01, target_std=None, synthetic_applicable=None):
    target_std = std if target_std is None else target_std
    encoded = encode_normalized32(out.authoritative_physical, names, mean, target_std)
    return UniversalConstraintGatekeeper(normalization_mean=mean, normalization_std=target_std).validate(
        encoded, names, authoritative_physical=out.authoritative_physical,
        original_physical=clean, valid_mask=mask,
        source_applicable=(synthetic_applicability(mask) if synthetic_applicable is None
                           else synthetic_applicable),
        attack_budget=FinalAttackBudget('linf', eps),
        budget_normalization_mean=mean, budget_normalization_std=std)


@pytest.mark.parametrize('flat', [False, True])
@pytest.mark.parametrize('per_position', [False, True])
@pytest.mark.parametrize('sign', [-1, 1])
def test_registered_pl_projects_two_to_one(flat, per_position, sign):
    clean, mask, names, mean, std = fixture(flat=flat, per_position=per_position)
    mean.reshape(-1, 6)[:, 0] = np.float32(76.02333068847656)
    z = encode_normalized32(clean, names, mean, std)
    q = z.copy(); q.reshape(1, 20, 6)[0, 0, 0] += np.float32(sign * .01)
    out = project(clean, mask, names, mean, std, q)
    assert out.authoritative_physical.reshape(1, 20, 6)[0, 0, 0] == 100 + sign
    assert gate(out, clean, mask, names, mean, std).accepted.tolist() == [True]
    old = clean.copy(); old.reshape(1, 20, 6)[0, 0, 0] = 100 + 2 * sign
    assert not check_final_budget(old, clean, names, FinalAttackBudget('linf', .01), mean, std)[0]


@pytest.mark.parametrize('field,scale,value,sign', [
    ('PL', 60., 100., 1), ('PL', 100., 100., -1), ('PL', 100., 1500., 1),
    ('PL', 100., 0., -1), ('TTL', 1., 64., 1), ('TTL', 1e6, 255., -1),
    ('WIN', 1., 2048., -1), ('WIN', 1e9, 65535., -1), ('WIN', 1e9, 0., 1),
])
def test_integer_matches_exhaustive_independent_forward_oracle(field, scale, value, sign):
    clean, mask, names, mean, std = fixture()
    j = names.index(field); clean[0, 0, j] = value; std[j] = scale
    z = encode_normalized32(clean, names, mean, std)
    q = z.copy(); q[0, 0, j] += np.float32(sign * .01)
    out = project(clean, mask, names, mean, std, q)
    domain = np.arange(int(RANGES[field][0]), int(RANGES[field][1]) + 1, dtype=np.float64)
    encoded = encode_normalized32(domain[:, None], (field,), mean[j:j+1], std[j:j+1])[:, 0]
    keep = (np.abs(encoded.astype(np.float64) - float(z[0, 0, j])) <= .01) & ((domain-value)*sign >= 0)
    proposed = float(q[0, 0, j]) * float(std[j]) + float(mean[j])
    legal = domain[keep]
    expected = min(legal, key=lambda v: (abs(v-proposed), abs(v-value), v))
    assert out.authoritative_physical[0, 0, j] == expected
    assert gate(out, clean, mask, names, mean, std).accepted[0]


def test_integer_tie_favors_pristine_and_zero_epsilon_freezes_plateaus():
    clean, mask, names, mean, std = fixture()
    std[0] = 200.
    z = encode_normalized32(clean, names, mean, std); q = z.copy(); q[0, 0, 0] = np.float32(.5025)
    # Exact decoded half-integer, representable by choosing a power-of-two scale.
    std[0] = 256.; z = encode_normalized32(clean, names, mean, std)
    q = z.copy(); q[0, 0, 0] = np.float32(100.5 / 256.)
    assert project(clean, mask, names, mean, std, q).authoritative_physical.tobytes() == clean.tobytes()
    mean[0] = np.float32(1e16)
    z = encode_normalized32(clean, names, mean, std)
    out = project(clean, mask, names, mean, std, z.copy(), epsilon=0.)
    assert out.authoritative_physical.tobytes() == clean.tobytes()


def test_iat_exact_midpoint_predecessor_and_next_neighbor_rejection():
    clean, mask, names, mean, std = fixture()
    z = encode_normalized32(clean, names, mean, std); q = z.copy(); q[0, 0, 1] += np.float32(.01)
    out = project(clean, mask, names, mean, std, q)
    midpoint = float.fromhex('0x1.00a3d70000000p+2')
    expected = np.nextafter(midpoint, -np.inf)
    assert out.authoritative_physical[0, 0, 1] == expected
    assert gate(out, clean, mask, names, mean, std).accepted[0]
    out.authoritative_physical[0, 0, 1] = midpoint
    assert not gate(out, clean, mask, names, mean, std).accepted[0]


@pytest.mark.parametrize('value,sign', [(0., 1), (-0., -1), (1e-300, -1), (1e6, 1), (1e6, -1)])
def test_iat_extremes_preserve_direction_and_exact_budget(value, sign):
    clean, mask, names, mean, std = fixture(); clean[0, 0, 1] = value
    z = encode_normalized32(clean, names, mean, std); q = z.copy(); q[0, 0, 1] += np.float32(sign*.01)
    out = project(clean, mask, names, mean, std, q)
    assert (out.authoritative_physical[0, 0, 1] - value) * sign >= 0
    assert gate(out, clean, mask, names, mean, std).accepted[0]
    if value == 0 and sign < 0:
        assert out.authoritative_physical.tobytes() == clean.tobytes()


@pytest.mark.parametrize('flat', [False, True])
@pytest.mark.parametrize('non_tcp', [False, True])
@pytest.mark.parametrize('per_position', [False, True])
def test_protection_raw_zero_and_readonly_authority(flat, non_tcp, per_position):
    clean, mask, names, mean, std = fixture(4, flat, non_tcp, per_position)
    applicability = synthetic_applicability(mask, non_tcp)
    clean.reshape(4, 20, -1)[0, 0, 1] = 1e-230
    z = encode_normalized32(clean, names, mean, std)
    q = z.copy(); q += np.float32(.01)
    q.reshape(4, 20, -1)[0, 0, 1] = z.reshape(4, 20, -1)[0, 0, 1]
    before = clean.tobytes(), z.tobytes(), q.tobytes(); clean.flags.writeable = False
    out = project(clean, mask, names, mean, std, q, synthetic_applicable=applicability)
    p = out.authoritative_physical.reshape(4, 20, -1); x = clean.reshape(p.shape)
    protected = np.broadcast_to((~mask | (x[..., 2] == 1))[..., None], p.shape).copy()
    protected[..., 2] = True; protected[..., 4] = True
    protected |= ~applicability
    assert np.array_equal(p.view(np.uint64)[protected], x.view(np.uint64)[protected])
    assert p[0, 0, 1] == 1e-230
    assert before == (clean.tobytes(), z.tobytes(), q.tobytes())
    assert gate(out, clean, mask, names, mean, std,
                synthetic_applicable=applicability).accepted.all()


@pytest.mark.parametrize('field', ['WIN', 'FLG', 'padding', 'TTL'])
def test_invalid_source_fails_without_repair(field):
    clean, mask, names, mean, std = fixture()
    if field in ('WIN', 'FLG'):
        clean[0, 0, names.index(field)] = -1.  # Invalid in the declared TCP fixture.
    elif field == 'padding':
        clean[0, 19, 1] = -0.  # Padding is bit-exact.
    else:
        clean[0, 0, names.index(field)] = 256.  # Outside TTL physical domain.
    initial = clean.tobytes()
    q = encode_normalized32(clean, names, mean, std) + np.float32(.01)
    with pytest.raises(ValueError, match='INVALID_|NONCANONICAL_PADDING'):
        project(clean, mask, names, mean, std, q)
    # Failure occurs before physical candidate finalization; source is untouched.
    assert clean.tobytes() == initial



@pytest.mark.parametrize('kind', ['missing_clean', 'missing_mean', 'missing_std', 'missing_mask', 'nonprefix', 'mask_dtype', 'wrong_mask',
                                  'mismatched_input', 'wrong_dtype', 'nonfinite', 'std_zero', 'std_nan'])
def test_preflight_rejects_before_surrogate_forward(kind):
    clean, mask, names, mean, std = fixture()
    z = encode_normalized32(clean, names, mean, std)
    if kind == 'missing_clean': clean = None
    if kind == 'missing_mean': mean = None
    if kind == 'missing_std': std = None
    if kind == 'missing_mask': mask = None
    if kind == 'nonprefix': mask[0, 0] = False
    if kind == 'mask_dtype': mask = mask.astype(int)
    if kind == 'wrong_mask': mask = mask[:, :1]
    if kind == 'mismatched_input': z[0, 0, 0] += 1.
    if kind == 'wrong_dtype': clean = clean.astype(np.float32)
    if kind == 'nonfinite': clean[0, 0, 1] = np.nan
    if kind == 'std_zero': std[0] = 0.
    if kind == 'std_nan': std[0] = np.nan
    model = PyTorchModelWrapper(nn.Sequential(nn.Flatten(), nn.Linear(120, 2)))
    a = attack().bind_model(model)
    with ModelQueryMeter(model) as meter, pytest.raises((ValueError, TypeError, RuntimeError)):
        a.generate(z, np.ones(1, np.int64), valid_mask=mask,
                   normalization_mean=mean, normalization_std=std,
                   _source_applicable=synthetic_applicability(mask), _clean_authoritative_physical=clean)
    assert meter.counts.gradient_forward_records == meter.counts.inference_records == 0


@pytest.mark.parametrize('change', [dict(physical_projection_policy='unknown'), dict(physical_finalizer='unknown'),
    dict(feature_names=('PL',)), dict(immutable_features=('DIR',)), dict(clip_ranges={}),
    dict(clip_ranges={**RANGES, 'IAT':(-1., 1e6)}), dict(epsilon=float('inf'))])
def test_unsupported_configuration_rejected_before_forward(change):
    clean, mask, names, mean, std = fixture()
    model = PyTorchModelWrapper(nn.Sequential(nn.Flatten(), nn.Linear(120, 2)))
    with ModelQueryMeter(model) as meter, pytest.raises((ValueError, TypeError)):
        attack(**change).bind_model(model).generate(
            encode_normalized32(clean, names, mean, std), np.ones(1, np.int64),
            valid_mask=mask, normalization_mean=mean, normalization_std=std,
            _source_applicable=synthetic_applicability(mask),
            _clean_authoritative_physical=clean)
    assert meter.counts.gradient_forward_records == meter.counts.inference_records == 0


@pytest.mark.parametrize('bad', [0., -1., 1e-20, np.nan, np.inf])
def test_strict_checkpoint_normalization_rejects_raw_or_floored_std(bad):
    from runtime.checkpoints import _normalization_from_checkpoint
    data = dict(feature_names=NAMES, normalization_mean=np.zeros(6), normalization_std=np.ones(6))
    data['normalization_std'][0] = bad
    with pytest.raises(ValueError):
        _normalization_from_checkpoint(data, NAMES, role='surrogate', require_unfloored_positive_std=True)


@pytest.mark.parametrize('flat', [False, True])
@pytest.mark.parametrize('targeted', [False, True])
def test_canonical_finalizer_keeps_raw_optimizer_telemetry_and_costs(flat, targeted):
    clean, mask, names, mean, std = fixture(4, flat)
    z = encode_normalized32(clean, names, mean, std)
    torch.manual_seed(12)
    model = PyTorchModelWrapper(nn.Sequential(nn.Flatten(), nn.Linear(120, 2)))
    outputs = []
    a = attack(targeted=targeted, target_label=0 if targeted else None).bind_model(model)
    for generate in (a.generate.__wrapped__.__get__(a), a.generate):
        with ModelQueryMeter(model) as meter:
            out = generate(z, np.ones(4, np.int64), valid_mask=mask,
                normalization_mean=mean, normalization_std=std,
                _source_applicable=synthetic_applicability(mask), _clean_authoritative_physical=clean)
        assert meter.counts.gradient_forward_records == meter.counts.inference_records == 4
        assert out.queries.tolist() == [0]*4
        outputs.append(out)
    assert torch.equal(outputs[0].success_mask, outputs[1].success_mask)
    assert 'physical_projection' not in outputs[0].metadata
    assert outputs[1].metadata['physical_projection']['counts']['source_effective'] > 0
    projected = project(clean, mask, names, mean, std, outputs[0].adversarial.detach().numpy())
    assert projected.authoritative_physical.tobytes() == outputs[1].authoritative_physical.tobytes()
    assert gate(outputs[1], clean, mask, names, mean, std).accepted.all()


def test_source_budget_ignores_target_normalizer_and_false_acceptance_claim():
    clean, mask, names, mean, std = fixture()
    q = encode_normalized32(clean, names, mean, std); q[0, 0, 0] += np.float32(.01)
    out = project(clean, mask, names, mean, std, q)
    target_std = np.ones(6, np.float32)
    assert gate(out, clean, mask, names, mean, std, target_std=target_std).accepted[0]
    out.authoritative_physical[0, 0, 0] = 102.
    out.metadata['claimed_accepted'] = True
    assert not gate(out, clean, mask, names, mean, std, target_std=target_std).accepted[0]


def test_batch_order_determinism_and_no_full_domain_scratch(monkeypatch):
    from attacks import _physical_linf_finalizer as module
    clean, mask, names, mean, std = fixture(16, per_position=True)
    q = encode_normalized32(clean, names, mean, std) + np.float32(.01)
    observed = []; original = module.encode_normalized32
    def bounded(values, *args):
        observed.append(values.size)
        assert values.size <= clean.size
        return original(values, *args)
    monkeypatch.setattr(module, 'encode_normalized32', bounded)
    out = project(clean, mask, names, mean, std, q)
    order = np.arange(16)[::-1]
    reverse = project(clean[order], mask[order], names, mean, std, q[order])
    assert reverse.authoritative_physical.tobytes() == out.authoritative_physical[order].tobytes()
    assert observed


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_nonfinite_proposal_raises_without_repair(bad):
    clean, mask, names, mean, std = fixture()
    q = encode_normalized32(clean, names, mean, std); q[0, 0, 0] = bad
    with pytest.raises(ValueError):
        project(clean, mask, names, mean, std, q)


def test_mean_plateau_is_encoded_noop_and_not_global_infeasibility():
    clean, mask, names, mean, std = fixture()
    mean[0] = np.float32(1e16); std[0] = 1.
    q = encode_normalized32(clean, names, mean, std)
    q[0, 0, 0] = np.nextafter(q[0, 0, 0], np.float32(np.inf))
    out = project(clean, mask, names, mean, std, q)
    assert out.authoritative_physical.tobytes() == clean.tobytes()
    assert out.metadata['physical_projection']['reasons'] == ['source_encoded_noop']


@pytest.mark.parametrize('change', [dict(clip_min=np.nan), dict(clip_min=1., clip_max=-1.),
                                  dict(clip_min=[0., 1., 2.])])
def test_malformed_normalized_bounds_rejected_before_forward(change):
    clean, mask, names, mean, std = fixture()
    model = PyTorchModelWrapper(nn.Sequential(nn.Flatten(), nn.Linear(120, 2)))
    with ModelQueryMeter(model) as meter, pytest.raises(ValueError):
        attack(**change).bind_model(model).generate(
            encode_normalized32(clean, names, mean, std), np.ones(1, np.int64),
            valid_mask=mask, normalization_mean=mean, normalization_std=std,
            _source_applicable=synthetic_applicability(mask),
            _clean_authoritative_physical=clean)
    assert meter.counts.gradient_forward_records == meter.counts.inference_records == 0


def test_policy_changed_after_construction_is_rejected_before_forward():
    clean, mask, names, mean, std = fixture()
    model = PyTorchModelWrapper(nn.Sequential(nn.Flatten(), nn.Linear(120, 2)))
    a = attack().bind_model(model)
    a.physical_finalizer = 'legacy_round_v1'
    with ModelQueryMeter(model) as meter, pytest.raises(ValueError, match='physical_finalizer'):
        a.generate(encode_normalized32(clean, names, mean, std), np.ones(1, np.int64),
            valid_mask=mask, normalization_mean=mean, normalization_std=std,
            _source_applicable=synthetic_applicability(mask),
            _clean_authoritative_physical=clean)
    assert meter.counts.gradient_forward_records == meter.counts.inference_records == 0


@pytest.mark.parametrize('field', ['PL', 'IAT'])
@pytest.mark.parametrize('sign', [-1, 1])
def test_normalized_boxes_are_enforced_by_forward_predicate(field, sign):
    clean, mask, names, mean, std = fixture(); j = names.index(field)
    z = encode_normalized32(clean, names, mean, std)
    lower = np.full(6, -np.inf, np.float32); upper = np.full(6, np.inf, np.float32)
    if sign > 0: upper[j] = z[0, 0, j] + np.float32(.005)
    else: lower[j] = z[0, 0, j] - np.float32(.005)
    q = z.copy(); q[0, 0, j] += np.float32(sign*.01)
    out = project(clean, mask, names, mean, std, q, clip_min=lower, clip_max=upper)
    encoded = encode_normalized32(out.authoritative_physical, names, mean, std)
    assert lower[j] <= encoded[0, 0, j] <= upper[j]
    assert gate(out, clean, mask, names, mean, std).accepted[0]


def test_subnormal_iat_and_max_finite_statistics():
    clean, mask, names, mean, std = fixture()
    clean[0, 0, 1] = np.nextafter(np.float64(0.), np.float64(1.))
    # Positive subnormal sigma is legal for a direct canonical source request;
    # checkpoint routes separately reject stats that their loader would floor.
    std = std.astype(np.float64); std[1] = np.finfo(np.float64).tiny
    q = encode_normalized32(clean, names, mean, std)
    # Avoid overflowing victim IAT normalization; it is signed zero in fixture.
    q[0, 0, 1] += np.float32(.01)
    out = project(clean, mask, names, mean, std, q)
    assert check_final_budget(out.authoritative_physical, clean, names, FinalAttackBudget('linf', .01), mean, std)[0]
    std[1] = np.finfo(np.float64).max
    q = encode_normalized32(clean, names, mean, std); q[0, 0, 1] = np.float32(.01)
    out = project(clean, mask, names, mean, std, q)
    assert out.authoritative_physical.tobytes() == clean.tobytes()
    assert out.metadata['physical_projection']['reasons'] == ['source_encoded_noop']


def test_non_linf_or_other_algorithm_fails_before_forward(monkeypatch):
    monkeypatch.setattr(FGSMAttack, 'hard_budget_norm', 'l2')
    clean, mask, names, mean, std = fixture()
    with pytest.raises(ValueError):
        project(clean, mask, names, mean, std, encode_normalized32(clean, names, mean, std))


def test_canonical_immutable_dir_and_flag_required():
    clean, mask, names, mean, std = fixture()
    with pytest.raises(ValueError, match='DIR/FLG'):
        project(clean, mask, names, mean, std, encode_normalized32(clean, names, mean, std),
                immutable_features=('DIR',))


def test_zero_epsilon_returns_pristine_even_for_nonzero_raw_request():
    clean, mask, names, mean, std = fixture()
    q = encode_normalized32(clean, names, mean, std) + np.float32(.01)
    out = project(clean, mask, names, mean, std, q, epsilon=0.)
    assert out.authoritative_physical.tobytes() == clean.tobytes()


@pytest.mark.parametrize('mean_dir,std_dir', [(1e16, 1.), (1e16, 1e30)])
def test_incompatible_direction_encoding_refused_before_model_access(mean_dir, std_dir):
    clean, mask, names, mean, std = fixture(); mean[2] = mean_dir; std[2] = std_dir
    z = encode_normalized32(clean, names, mean, std)
    model = PyTorchModelWrapper(nn.Sequential(nn.Flatten(), nn.Linear(120, 2)))
    with ModelQueryMeter(model) as meter, pytest.raises(ValueError, match='DIR-based protection'):
        attack().bind_model(model).generate(z, np.ones(1, np.int64), valid_mask=mask,
            normalization_mean=mean, normalization_std=std,
            _source_applicable=synthetic_applicability(mask),
            _clean_authoritative_physical=clean)
    assert meter.counts.gradient_forward_records == meter.counts.inference_records == 0


@pytest.mark.parametrize('mean_dir,std_dir', [(1e16, 1.), (1e16, 1e30)])
def test_direction_normalization_alias_fails_model_free_preflight(mean_dir, std_dir):
    """Retain the DIR-protection encoding guard without constructing a classifier."""
    from attacks._physical_linf_finalizer import prepare
    clean, mask, names, mean, std = fixture()
    mean[2] = mean_dir
    std[2] = std_dir
    z = encode_normalized32(clean, names, mean, std)
    with pytest.raises(ValueError, match='DIR-based protection'):
        prepare(attack(), z, clean,
                dict(valid_mask=mask, normalization_mean=mean, normalization_std=std,
                     _source_applicable=synthetic_applicability(mask)))


def test_physical_finalizer_keeps_original_proposal_telemetry_model_free():
    """Do not erase pre-finalizer surrogate cost and proposal provenance."""
    from attacks._physical_linf_finalizer import prepare, finalize
    clean, mask, names, mean, std = fixture()
    z = encode_normalized32(clean, names, mean, std)
    q = z.copy()
    q[0, 0, 0] += np.float32(.01)
    original_query_counts = np.array([3], dtype=np.int64)
    source_result = AttackResult(adversarial=q.copy(), feature_names=names,
                                 queries=original_query_counts,
                                 metadata={'original_method': 'fgsm', 'surrogate_cost': 3})
    ctx = prepare(attack(), z, clean, dict(valid_mask=mask, normalization_mean=mean,
                          normalization_std=std,
                          _source_applicable=synthetic_applicability(mask)))
    finalized = finalize(attack(), source_result, ctx)
    assert finalized.queries is original_query_counts
    assert finalized.metadata['surrogate_cost'] == 3
    assert finalized.metadata['original_method'] == 'fgsm'
    assert finalized.metadata['physical_projection']['counts']['source_effective'] == 1
    assert finalized.authoritative_physical[0, 0, 0] == 101.
    assert check_final_budget(finalized.authoritative_physical, clean, names,
                              FinalAttackBudget('linf', .01), mean, std)[0]
