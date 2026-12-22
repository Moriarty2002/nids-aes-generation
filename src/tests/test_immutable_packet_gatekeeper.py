"""Independent final admission owns occupied FLG bytes, not the producer."""
import numpy as np
from fixtures.ciciomt2024.numerical_source import tcp_applicability
import pytest
import torch
from torch import nn

from attacks.base import AttackResult, FeatureSpaceAttack
from constraints.gatekeeper import UniversalConstraintGatekeeper
from constraints.rules import RuleSet
from core.dual_representation import encode_normalized32
from evaluator.engine import EvaluationEngine
from core.normalization import FeatureNormalization
from models.wrapper import PyTorchModelWrapper
from test_registered_model_and_source_contracts import NAMES, _physical
from fixtures.ciciomt2024.numerical_source import tcp_source_view


def case(flat=False, per_position=False):
    clean = np.concatenate([_physical(length) for length in (1, 2, 3)])
    clean[:, 0, 1] = 4.
    clean[1:, 1, 2] = 1.
    mask = np.arange(20)[None, :] < np.array([1, 2, 3])[:, None]
    mean = np.array([50., .25, .3, 1000., 1., 32.])
    std = np.array([100., 2., .5, 5000., 2., 64.])
    if per_position:
        mean, std = np.tile(mean, 20), np.tile(std, 20)
    return clean.reshape(3, -1) if flat else clean, mask, mean, std


def validate(candidate, clean, mask, mean, std):
    return UniversalConstraintGatekeeper(normalization_mean=mean, normalization_std=std).validate(
        encode_normalized32(candidate, NAMES, mean, std), NAMES,
        authoritative_physical=candidate, original_physical=clean, valid_mask=mask,
        source_applicable=tcp_applicability(mask), attack_budget=None)


@pytest.mark.parametrize('flat', [False, True])
@pytest.mark.parametrize('per_position', [False, True])
def test_occupied_attacker_flg_change_is_physical_reject(flat, per_position):
    clean, mask, mean, std = case(flat, per_position)
    candidate = clean.copy()
    candidate.reshape(3, 20, 6)[0, 0, 4] = 3.
    result = validate(candidate, clean, mask, mean, std)
    assert result.accepted.tolist() == [False, True, True]
    assert any(v.rule == 'directional_immutability' and 'FLG' in v.message
               and v.indices.tolist() == [0] for v in result.violations)


@pytest.mark.parametrize('flat', [False, True])
def test_flg_signed_zero_is_a_byte_mutation(flat):
    clean, mask, mean, std = case(flat)
    clean.reshape(3, 20, 6)[0, 0, 4] = 0.
    candidate = clean.copy()
    candidate.reshape(3, 20, 6)[0, 0, 4] = -0.
    assert validate(candidate, clean, mask, mean, std).accepted.tolist() == [False, True, True]


@pytest.mark.parametrize('field', range(6))
def test_every_victim_field_is_immutable(field):
    clean, mask, mean, std = case()
    candidate = clean.copy()
    candidate[1, 1, field] += -1. if field == 2 else 1.
    assert validate(candidate, clean, mask, mean, std).accepted.tolist() == [True, False, True]


@pytest.mark.parametrize('mutation', ['direction', 'padding', 'fractional_flg', 'out_of_range_flg'])
def test_other_independent_physical_rejections_remain(mutation):
    clean, mask, mean, std = case()
    candidate = clean.copy()
    if mutation == 'direction': candidate[0, 0, 2] = 1.
    if mutation == 'padding': candidate[0, 19, 4] = 0.
    if mutation == 'fractional_flg': candidate[0, 0, 4] = 2.5
    if mutation == 'out_of_range_flg': candidate[0, 0, 4] = 256.
    assert validate(candidate, clean, mask, mean, std).accepted.tolist() == [False, True, True]


@pytest.mark.parametrize('flat', [False, True])
@pytest.mark.parametrize('per_position', [False, True])
def test_unchanged_flg_and_legal_unbudgeted_pl_edit_are_admitted(flat, per_position):
    clean, mask, mean, std = case(flat, per_position)
    assert validate(clean, clean, mask, mean, std).accepted.all()
    candidate = clean.copy()
    candidate.reshape(3, 20, 6)[0, 0, 0] += 1.
    assert validate(candidate, clean, mask, mean, std).accepted.all()
    assert np.array_equal(candidate.reshape(3, 20, 6)[..., 4].view('u8'),
                          clean.reshape(3, 20, 6)[..., 4].view('u8'))


def test_clean_admission_does_not_require_a_pre_attack_reference():
    clean, mask, _, _ = case()
    accepted, violations = RuleSet.default().evaluate(clean, NAMES, valid_mask=mask, original=None)
    assert accepted.all() and not violations


@pytest.mark.parametrize('flat', [False, True])
def test_feature_space_original_reference_and_forward_encoding_fail_closed(flat):
    clean, mask, mean, std = case(flat)
    gate = UniversalConstraintGatekeeper(normalization_mean=mean, normalization_std=std)
    encoded = encode_normalized32(clean, NAMES, mean, std)
    with pytest.raises(ValueError, match='original_physical'):
        gate.validate(encoded, NAMES, authoritative_physical=clean, valid_mask=mask)
    encoded.reshape(3, 20, 6)[0, 0, 4] += 1.
    with pytest.raises(RuntimeError, match='encoding mismatch'):
        gate.validate(encoded, NAMES, authoritative_physical=clean,
                      original_physical=clean, valid_mask=mask)


class _FlagHead(nn.Module):
    def __init__(self, coefficient):
        super().__init__()
        self.coefficient = nn.Parameter(torch.tensor(coefficient))

    def forward(self, x):
        score = self.coefficient * (x.reshape(len(x), 20, 6)[:, 0, 4] - 2.5)
        return torch.stack((score, -score), dim=1)


class _FlagProposal(FeatureSpaceAttack):
    """Deliberately lying diagnostic producer bypasses attack-side restoration."""
    attack_name = 'diagnostic_flg_mutation'
    requires_gradients = True

    def generate(self, x, y, **kwargs):
        variable = torch.as_tensor(x).clone().requires_grad_(True)
        logits = self.model.forward_differentiable(variable)
        torch.autograd.grad(logits[:, 0].sum(), variable)
        self.model.predict(x)
        candidate = kwargs['_clean_authoritative_physical'].copy()
        candidate[:, 0, 4] = 3.
        return AttackResult(encode_normalized32(candidate, NAMES, np.zeros(6), np.ones(6)),
            authoritative_physical=candidate, queries=np.ones(len(x), np.int64),
            intrinsic_feasible_mask=np.ones(len(x), bool), metadata=dict(claimed_accepted=True))


def test_mutated_flg_keeps_attempt_denominator_and_source_work(monkeypatch):
    clean, mask, _, _ = case()
    norm = FeatureNormalization(np.zeros(6), np.ones(6), NAMES)
    target, source = PyTorchModelWrapper(_FlagHead(2.)), PyTorchModelWrapper(_FlagHead(1.))
    assert target.predict(norm.normalize(clean)).tolist() == [1, 1, 1]
    attack = _FlagProposal(feature_names=NAMES)
    # Test independent admission of a malicious producer rather than the
    # shared finalizer restoring its FLG edit before the gate sees it.
    monkeypatch.setattr(attack, 'generate', attack.generate.__wrapped__.__get__(attack))
    out = EvaluationEngine(target, attack, UniversalConstraintGatekeeper(),
        attack_model=source, target_normalization=norm, attack_normalization=norm,
        batch_size=2, strict_constraints=True, target_label=0, class_labels=[0, 1]).run(
            norm.normalize(clean), np.ones(3, np.int64), feature_names=NAMES,
            clean_physical=clean, source_view=tcp_source_view(clean, mask), valid_mask=mask)
    assert out.accepted_mask.tolist() == [False, False, False]
    assert out.metrics['attack_eligible_sample_count'] == 3
    assert out.metrics['asr'] == 0.
    assert out.metrics['surrogate_generation_inference_records'] == 3
    assert out.metrics['surrogate_generation_gradient_forward_records'] == 3
    assert out.metrics['target_adversarial_scored_inference_records'] == 0
    assert out.attack_result.queries.tolist() == [1, 1, 1]
    # Ungated diagnostic only after generation; never supplies attack feedback.
    hypothetical = clean.copy(); hypothetical[:, 0, 4] = 3.
    assert target.predict(norm.normalize(hypothetical)).tolist() == [0, 0, 0]
