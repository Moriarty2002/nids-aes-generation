"""Method-local numeric controls only; no model, gradients or generator execution."""

import numpy as np
import pytest
import torch

from attacks.base import FeatureSpaceAttack
from attacks._linf_utils import immutable_feature_mask
from attacks.feature_space._optimization_utils import project_box_delta, resolve_bounds
from attacks.feature_space.cw import (_normalized_wire_bounds, _inverse_tanh_box,
                                       _tanh_box_candidate)
from attacks.feature_space.jsma import _broadcast_bound, _jsma_pair_budget
from attacks.feature_space.nids_constrained_pointwise import NIDSConstrainedPointwiseAttack
from attacks.feature_space.a2pm import A2PMAttack
from attacks.feature_space.tdtce import (_expanded_valid_mask,
                                          _restore_masked_decoding,
                                          _validate_immutable_features)
from core.packet_schema import CICIOMT2024_FIELDS, CICIOMT2024_PAD_VALUES

NAMES = CICIOMT2024_FIELDS


def clean():
    pad = np.asarray([CICIOMT2024_PAD_VALUES[n] for n in NAMES], dtype=np.float64)
    x = np.broadcast_to(pad, (1, 20, 6)).copy()
    x[0, 0] = [100., 0., 0., -1., -1., 64.]
    x[0, 1] = [100., 0., 1., 0., 0., 64.]
    valid = np.zeros((1, 20), dtype=np.bool_)
    valid[:, :2] = True
    app = np.zeros((1, 20, 6), dtype=np.bool_)
    app[0, 0, :3] = True
    app[0, 0, 5] = True
    app[0, 1] = True
    return x, valid, app


@pytest.mark.parametrize('flat', [False, True])
def test_cw_tanh_bounds_leave_sentinel_and_protected_packet_untouched(flat):
    x, valid, app = clean()
    input_tensor = torch.as_tensor(x, dtype=torch.float32)
    mask = FeatureSpaceAttack.victim_packet_perturbation_mask(
        input_tensor, NAMES, valid_mask=valid, source_applicable=app)
    mask *= immutable_feature_mask(input_tensor, NAMES, ('DIR', 'FLG'))
    if flat:
        input_tensor, mask = input_tensor.reshape(1, 120), mask.reshape(1, 120)
    bounds = _normalized_wire_bounds(input_tensor, NAMES,
            {'PL': (0., 1500.), 'IAT': (0., 1e6), 'WIN': (0., 65535.), 'TTL': (0., 255.)},
            np.zeros(6), np.ones(6), mask.bool())
    assert bounds is not None
    low, high = bounds
    raw = _inverse_tanh_box(input_tensor, low, high)
    candidate = input_tensor + (_tanh_box_candidate(raw + 0.1, low, high) - input_tensor) * mask
    view = candidate.reshape(1, 20, 6)
    assert view[0, 0, 3].item() == -1.
    assert view[0, 0, 4].item() == -1.
    assert torch.equal(view[0, 1], torch.as_tensor(x[0, 1], dtype=torch.float32))
    assert torch.equal(view[0, 2:], torch.as_tensor(x[0, 2:], dtype=torch.float32))


def test_jsma_local_pair_budget_and_mask_capacity_are_distinct():
    x, valid, app = clean()
    mask = FeatureSpaceAttack.victim_packet_perturbation_mask(
        torch.tensor(x, dtype=torch.float32), NAMES, valid_mask=valid,
        source_applicable=app).bool().flatten()
    assert mask.sum().item() == 3  # PL, IAT, TTL; not a TCP WIN/FLG edit
    assert _jsma_pair_budget(120, None, .1) == 12
    assert _jsma_pair_budget(120, 1, .1) == 1
    assert _jsma_pair_budget(120, 0, .1) == 0
    assert _jsma_pair_budget(120, None, 0.) == 0
    # One applicable coordinate still cannot form a two-feature JSMA pair.
    one = mask.clone()
    one[one.nonzero().flatten()[1:]] = False
    assert int(one.sum()) == 1 and _jsma_pair_budget(120, 2, .1) >= 1
    expanded = _broadcast_bound(torch.tensor([-2., 2., 0., -1., -1., 0.]), torch.tensor(x, dtype=torch.float32))
    assert expanded.shape == (1, 20, 6)


@pytest.mark.parametrize('flat', [False, True])
def test_deepfool_cw_box_projection_respects_mask_without_repairing_source(flat):
    x, valid, app = clean()
    pristine = torch.tensor(x, dtype=torch.float32)
    mask = FeatureSpaceAttack.victim_packet_perturbation_mask(pristine, NAMES,
                valid_mask=valid, source_applicable=app)
    mask *= immutable_feature_mask(pristine, NAMES, ('DIR', 'FLG'))
    if flat:
        pristine, mask = pristine.reshape(1,120), mask.reshape(1,120)
    lower, upper = resolve_bounds(pristine, NAMES, -0.5, 120.)
    result = pristine + project_box_delta(pristine, torch.ones_like(pristine) * 2,
                                           mask, lower, upper)
    before = pristine.reshape(1,20,6)
    after = result.reshape(1,20,6)
    assert torch.equal(after[0, 1:], before[0, 1:])
    assert after[0, 0, 3].item() == before[0, 0, 3].item() == -1.
    assert after[0, 0, 4].item() == -1.


def test_pointwise_source_applicability_and_empty_set():
    x, valid, app = clean()
    method = NIDSConstrainedPointwiseAttack(feature_names=NAMES, immutable_features=('DIR','FLG'))
    allowed = method._eligible_coordinates(x, valid, app).reshape(1,20,6)
    assert allowed[0,0].tolist() == [True, True, False, False, False, True]
    assert not allowed[0,1:].any()
    method = NIDSConstrainedPointwiseAttack(feature_names=NAMES,
                    immutable_features=NAMES)
    assert not method._eligible_coordinates(x, valid, app).any()
    with pytest.raises(ValueError, match='Boolean'):
        method._eligible_coordinates(x, valid, app.astype(np.int8))


def test_a2pm_pattern_schema_only_without_pattern_fit_or_generation():
    patterns = A2PMAttack._validated_patterns([
        dict(type='interval', features=[1], probability=.8, ratio=.2,
             integer_features=[]),
        dict(type='combination', features=[0, 2, 3, 4, 5],
             locked_features=[2, 4], probability=.2),
    ])
    method = A2PMAttack(feature_names=NAMES, immutable_features=('DIR', 'FLG'), patterns=patterns)
    method._validate_schema(NAMES)
    with pytest.raises(ValueError, match='Integer treatment'):
        A2PMAttack(feature_names=NAMES, patterns=[
            dict(type='interval', features=[4], integer_features=[4])])


@pytest.mark.parametrize('flat', [False, True])
def test_tdtce_pure_restore_preserves_bits_and_padding(flat):
    x, valid, app = clean()
    pristine = torch.tensor(x, dtype=torch.float32)
    decoded = pristine + 7.
    permitted = FeatureSpaceAttack.victim_packet_perturbation_mask(pristine, NAMES,
                     valid_mask=valid, source_applicable=app).bool()
    permitted[..., NAMES.index('FLG')] = False
    permitted[..., NAMES.index('DIR')] = False
    if flat:
        pristine, decoded, permitted = (v.reshape(1,120) for v in
                                        (pristine, decoded, permitted))
    after = _restore_masked_decoding(decoded, pristine, permitted)
    assert torch.equal(after[~permitted].contiguous().view(torch.int32),
                       pristine[~permitted].contiguous().view(torch.int32))
    out = after.reshape(1,20,6)
    assert out[0,0,3].item() == -1. and out[0,0,4].item() == -1.
    assert torch.equal(out[0,1:], torch.tensor(x[0,1:], dtype=torch.float32))
    assert _validate_immutable_features(NAMES, ('DIR','FLG')) == ('DIR','FLG')
    with pytest.raises(ValueError, match='immutable'):
        _validate_immutable_features(NAMES, ('UNKNOWN',))
    assert _expanded_valid_mask(torch.tensor(valid), torch.tensor(x,dtype=torch.float32)).shape == (1,20,6)


@pytest.mark.parametrize('method_class', [
    'fgsm', 'bim', 'pgd', 'cw', 'deepfool', 'jsma', 'trades',
])
@pytest.mark.parametrize('flat', [False, True])
def test_registered_gradient_methods_retain_shared_source_edit_permissions(method_class, flat):
    from core.registry import discover_all, ATTACKS
    discover_all()
    attack_class = ATTACKS.get(method_class)
    method = attack_class(feature_names=NAMES, immutable_features=('DIR', 'FLG'))
    x, valid, applicable = clean()
    original = torch.tensor(x, dtype=torch.float32)
    if flat:
        original = original.reshape(1, 120)
    mask = method.victim_packet_perturbation_mask(
        original, method.feature_names, valid_mask=valid,
        source_applicable=applicable)
    mask *= immutable_feature_mask(original, method.feature_names,
                                   method.immutable_features)
    allowed = mask.reshape(1, 20, 6).bool()
    assert allowed[0, 0].tolist() == [True, True, False, False, False, True]
    assert not allowed[0, 1:].any()


def test_tdtce_masked_decoding_rejects_dtype_mismatch_before_restoration():
    pristine = torch.tensor([[-1., 0.]], dtype=torch.float32)
    decoded = pristine.to(torch.float64)
    allowed = torch.tensor([[False, True]], dtype=torch.bool)
    with pytest.raises(ValueError, match='dtype'):
        _restore_masked_decoding(decoded, pristine, allowed)


@pytest.mark.parametrize('flat', [False, True])
def test_pgd_native_random_start_projection_masks_non_tcp_and_padding(flat):
    """Exercise the actual PGD projector, not its prohibited model loop."""
    from attacks.feature_space.pgd import PGDAttack

    x, valid, applicable = clean()
    pristine = torch.tensor(x, dtype=torch.float32)
    if flat:
        pristine = pristine.reshape(1, 120)
    method = PGDAttack(feature_names=NAMES, immutable_features=('DIR', 'FLG'),
                       epsilon=0.25, alpha=0.05, steps=3)
    permitted = method.victim_packet_perturbation_mask(
        pristine, NAMES, valid_mask=valid, source_applicable=applicable)
    permitted *= immutable_feature_mask(pristine, NAMES, method.immutable_features)
    rng = torch.Generator().manual_seed(7)
    sampled = torch.empty_like(pristine).uniform_(-method.epsilon, method.epsilon,
                                                   generator=rng)
    delta = method._projection(pristine, sampled, permitted)
    baseline = pristine.reshape(1, 20, 6)
    projected = (pristine + delta).reshape(1, 20, 6)
    untouched = ~permitted.reshape(1, 20, 6).bool()
    assert torch.equal(projected[untouched], baseline[untouched])
    assert projected[0, 0, 3].item() == -1.
    assert projected[0, 0, 4].item() == -1.
    assert projected[0, 1, 3].item() == 0.
    assert torch.all(delta.abs() <= 0.25 + 1e-7)


def test_deepfool_internal_competing_boundary_requires_usable_mask():
    """No editable normal means no finite competing boundary to select."""
    from attacks.feature_space.deepfool import _eligible_competing_boundary

    active = torch.tensor([True, True, False])
    original_classes = torch.tensor([0, 0, 0])
    normal = torch.tensor([[0., 0., 0.], [0., 0.5, 0.], [1., 1., 1.]])
    norms, eligible = _eligible_competing_boundary(active, original_classes, 1,
                                                    normal, 1e-12)
    assert norms.tolist()[0] == 0.
    assert eligible.tolist() == [False, True, False]
    _, self_class = _eligible_competing_boundary(active, original_classes, 0,
                                                 normal, 1e-12)
    assert not self_class.any()


def test_jsma_internal_pair_availability_respects_single_editable_coordinate():
    from attacks.feature_space.jsma import _jsma_available_pairs

    triangle = torch.triu(torch.ones((4, 4), dtype=torch.bool), diagonal=1)
    eligible = torch.tensor([True, True])
    allowed = torch.tensor([[True, False, False, False],
                            [True, True, False, False]])
    candidates = _jsma_available_pairs(allowed, eligible, triangle)
    assert candidates.shape == (2, 4, 4)
    assert not candidates[0].any()
    assert candidates[1].sum().item() == 1
    assert candidates[1, 0, 1].item()


def test_pointwise_internal_canonical_prefilter_is_not_generic_tcp_box():
    from attacks.feature_space.nids_constrained_pointwise import _pointwise_source_candidate_valid
    from constraints.rules import RuleSet, DirectionalImmutabilityRule

    x, valid, app = clean()
    source_rules = RuleSet((DirectionalImmutabilityRule(),))
    candidate = x[0:1].copy()
    assert _pointwise_source_candidate_valid(candidate, x[0:1], valid[0:1], app[0:1],
                                             NAMES, source_rules)
    sentinel_repair = candidate.copy()
    sentinel_repair[0, 0, 3] = 0.
    assert not _pointwise_source_candidate_valid(sentinel_repair, x[0:1], valid[0:1],
                                                 app[0:1], NAMES, source_rules)
    victim_edit = candidate.copy()
    victim_edit[0, 1, 0] += 1.
    assert not _pointwise_source_candidate_valid(victim_edit, x[0:1], valid[0:1],
                                                 app[0:1], NAMES, source_rules)
    allowed_edit = candidate.copy()
    allowed_edit[0, 0, 0] += 1.
    assert _pointwise_source_candidate_valid(allowed_edit, x[0:1], valid[0:1],
                                             app[0:1], NAMES, source_rules)
