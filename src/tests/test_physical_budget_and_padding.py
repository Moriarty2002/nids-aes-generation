"""Post-analysis scientific invariants: independent, post-finalization admission."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from attacks.base import AttackResult, FeatureSpaceAttack
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.dual_representation import encode_normalized32
from evaluator.engine import EvaluationEngine
from core.normalization import FeatureNormalization
from runtime.checkpoints import _save_json
from fixtures.ciciomt2024.numerical_source import tcp_applicability, tcp_source_view

FIELDS = ("PL", "IAT", "DIR", "WIN", "FLG", "TTL")
PAD = np.array([0., 0., -1., -1., -1., 0.], dtype=np.float64)
REAL = np.array([100., 1e-220, 0., 2048., 2., 64.], dtype=np.float64)


def source(length=1, *, flat=False):
    values = np.tile(PAD, (1, 20, 1))
    values[0, :length] = REAL
    mask = np.zeros((1, 20), dtype=np.bool_)
    mask[:, :length] = True
    return (values.reshape(1, -1) if flat else values), mask


class EpsilonLinfCandidate(FeatureSpaceAttack):
    hard_budget_norm = "linf"
    epsilon = .6

    def generate(self, x, y, **kwargs):
        out = np.array(x, copy=True, dtype=np.float32)
        out.reshape(len(x), -1, 6)[..., 0] += np.float32(.6)
        return AttackResult(adversarial=out, queries=np.zeros(len(x), dtype=np.int64))


class CountingTarget:
    def __init__(self):
        self.calls = []

    def predict(self, values):
        self.calls.append(len(values))
        return np.ones(len(values), dtype=np.int64)


def test_post_lattice_epsilon_rejected_before_target_scoring():
    clean, valid = source(1)
    stats = FeatureNormalization(np.zeros(6, dtype=np.float32), np.ones(6, dtype=np.float32), FIELDS)
    attack = EpsilonLinfCandidate(feature_names=FIELDS, physical_finalizer='lattice')
    target = CountingTarget()
    report = EvaluationEngine(
        target, attack, UniversalConstraintGatekeeper(strict=True),
        target_normalization=stats, attack_normalization=stats,
        strict_constraints=True,
    ).run(stats.normalize(clean), np.array([1]), feature_names=FIELDS, clean_physical=clean, source_view=tcp_source_view(clean, valid), valid_mask=valid)
    assert report.accepted_mask.tolist() == [False]
    assert target.calls == [1]  # clean only; invalid adversarial record never scored
    assert report.metrics['asr'] == 0
    assert report.metrics['violation_attack_budget_linf_normalized_float32'] == 1


@pytest.mark.parametrize('flat', [False, True])
def test_masked_padding_must_be_canonical_even_when_physically_finite(flat):
    clean, valid = source(1, flat=flat)
    gate = UniversalConstraintGatekeeper(strict=True)
    def check(values, occupancy=valid):
        return gate.validate(encode_normalized32(values,FIELDS,None,None), FIELDS,
                             authoritative_physical=values, original_physical=clean,
                             valid_mask=occupancy, source_applicable=tcp_applicability(occupancy))
    assert check(clean).accepted.tolist() == [True]
    invalid = clean.copy().reshape(1,20,6)
    invalid[0,2] = [9000., -100., 99., -5., -1., 9000.]
    result = check(invalid.reshape(clean.shape))
    assert not result.accepted[0]
    assert 'noncanonical_padding' in [v.rule for v in result.violations]
    zero_sign = clean.copy().reshape(1,20,6)
    zero_sign[0,3,0] = -0.0
    assert not check(zero_sign.reshape(clean.shape)).accepted[0]


def test_nonprefix_occupancy_fails_before_sequence_target():
    physical, valid = source(3)
    valid[0, 1] = False
    gate = UniversalConstraintGatekeeper(strict=True)
    with pytest.raises(ValueError, match='CANONICAL_INVALID.*NONPREFIX_OCCUPANCY'):
        gate.validate(encode_normalized32(physical, FIELDS, None, None), FIELDS,
                      authoritative_physical=physical, original_physical=physical,
                      valid_mask=valid, source_applicable=tcp_applicability(valid))


def test_metric_json_is_strict_with_nested_nonfinite_values(tmp_path: Path):
    filename = tmp_path / 'run.json'
    _save_json(filename, {'asr': np.float64('nan'), 'rate': [1., float('inf'), -float('inf')],
                          'counts': np.array([0, 1], dtype=np.int64),
                          'nested': {'x': np.array([np.nan, 2.], dtype=np.float32)}})
    contents = filename.read_text()
    assert 'NaN' not in contents and 'Infinity' not in contents
    data = json.loads(contents, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    assert data == {'asr': None, 'rate': [1., None, None], 'counts': [0, 1], 'nested': {'x': [None, 2.]}}


def test_final_budget_uses_attack_normalization_not_target_normalization():
    from constraints.budget import FinalAttackBudget
    clean = np.array([[100., 1., 0., 2048., 2., 64.]], dtype=np.float64)
    from fixtures.ciciomt2024.numerical_source import single_tcp_rows
    clean, occupied = single_tcp_rows(clean)
    modified = clean.copy()
    modified[0,1] += 1.0
    # A physical IAT delta of 1 means 0.1 surrogate-normalized units,
    # but 1.0 target-normalized units. Only the authorized SURROGATE norm counts.
    target_mean = np.zeros(6, dtype=np.float32)
    target_std = np.ones(6, dtype=np.float32)
    surrogate_std = np.ones(6, dtype=np.float32)
    surrogate_std[1] = 10.0
    gate = UniversalConstraintGatekeeper(normalization_mean=target_mean, normalization_std=target_std)
    inputs = encode_normalized32(modified, FIELDS, target_mean, target_std)
    common = dict(authoritative_physical=modified, original_physical=clean,
                  valid_mask=occupied, source_applicable=tcp_applicability(occupied),
                  attack_budget=FinalAttackBudget('linf', 0.2))
    assert gate.validate(inputs, FIELDS, budget_normalization_mean=target_mean,
                         budget_normalization_std=surrogate_std, **common).accepted.tolist() == [True]
    fail = gate.validate(inputs, FIELDS, budget_normalization_mean=target_mean,
                         budget_normalization_std=target_std, **common)
    assert fail.accepted.tolist() == [False]
    assert fail.violations[-1].rule == 'attack_budget_linf_normalized_float32'
    with pytest.raises(ValueError, match='authorized normalization'):
        gate.validate(inputs, FIELDS, **common)


def test_final_budget_true_l2_not_component_linf():
    from constraints.budget import FinalAttackBudget
    # Second candidate changes two *continuous* dimensions for L2 > epsilon.
    # Use a generic physical schema to avoid falsely treating FLG as continuous.
    names = ('a', 'b')
    source = np.zeros((2,2), dtype=np.float64)
    candidate = np.array([[0.4,0.4],[0.5,0.5]], dtype=np.float64)
    gate = UniversalConstraintGatekeeper()
    normalized = encode_normalized32(candidate,names,np.zeros(2,np.float32),np.ones(2,np.float32))
    common = dict(authoritative_physical=candidate, original_physical=source,
                  budget_normalization_mean=np.zeros(2,np.float32),
                  budget_normalization_std=np.ones(2,np.float32))
    l2 = gate.validate(normalized, names, attack_budget=FinalAttackBudget('l2',0.6), **common)
    linf = gate.validate(normalized, names, attack_budget=FinalAttackBudget('linf',0.6), **common)
    assert l2.accepted.tolist() == [True, False]
    assert linf.accepted.tolist() == [True, True]


def test_explicit_custom_padding_schema_and_unknown_schema_fail_closed():
    names = ('field_a',)
    physical = np.array([[[5.], [-9.]]], dtype=np.float64)
    valid = np.array([[True,False]],dtype=np.bool_)
    normalized = encode_normalized32(physical,names,None,None)
    with pytest.raises(ValueError, match='canonical padding_values'):
        UniversalConstraintGatekeeper().validate(normalized,names,
            authoritative_physical=physical,valid_mask=valid)
    accepted = UniversalConstraintGatekeeper(padding_values={'field_a':-9.}).validate(
        normalized,names,authoritative_physical=physical,valid_mask=valid)
    assert accepted.accepted.tolist() == [True]
    rejected = UniversalConstraintGatekeeper(padding_values={'field_a':0.}).validate(
        normalized,names,authoritative_physical=physical,valid_mask=valid)
    assert rejected.accepted.tolist() == [False]


def test_zero_real_packet_record_fails_canonical_source_admission():
    clean, mask = source(0, flat=True)
    with pytest.raises(ValueError, match='CANONICAL_INVALID.*NONPREFIX_OCCUPANCY'):
        UniversalConstraintGatekeeper().validate(
            encode_normalized32(clean, FIELDS, None, None), FIELDS,
            authoritative_physical=clean, valid_mask=mask, original_physical=clean,
            source_applicable=tcp_applicability(mask))


@pytest.mark.held_workstream
def test_amdgans_training_fraction_is_not_silently_ignored():
    from attacks.feature_space.amd_gan import AMDGANFeatureAttack
    common=dict(continuous_idx=[1],categorical_idx=[0,2,3,4,5],feature_names=FIELDS)
    with pytest.raises(ValueError, match='training_fraction'):
        AMDGANFeatureAttack(training_fraction=0.8, **common)
    instance=AMDGANFeatureAttack(**common)
    assert instance.final_budget_contract() is None


def test_supported_optimizer_epsilon_contracts_are_explicit():
    from attacks.feature_space.pgd import PGDAttack
    from attacks.feature_space.bim import BIMAttack
    from attacks.feature_space.fgsm import FGSMAttack
    from attacks.feature_space.nids_constrained_pointwise import NIDSConstrainedPointwiseAttack
    from attacks.feature_space.trades import TRADESAttack
    from attacks.feature_space.nids_gan import NIDSGANAttack
    from attacks.feature_space.tdtce import TDTCEAttack
    for cls in (PGDAttack, BIMAttack, FGSMAttack, NIDSConstrainedPointwiseAttack, TRADESAttack, TDTCEAttack):
        assert cls.hard_budget_norm == 'linf'
    assert NIDSGANAttack.hard_budget_norm == 'l2'
    from constraints.budget import FinalAttackBudget
    with pytest.raises(ValueError):
        FinalAttackBudget('l2',-1.)
    with pytest.raises(ValueError):
        FinalAttackBudget('linf',float('inf'))
    with pytest.raises(ValueError):
        FinalAttackBudget('linf',1e60)


def test_clean_mask_preflight_prevents_sequence_inference():
    clean, valid = source(3)
    bad = valid.copy()
    bad[0,1] = False
    stats = FeatureNormalization(np.zeros(6,np.float32),np.ones(6,np.float32),FIELDS)
    target = CountingTarget()
    with pytest.raises(ValueError,match='contiguous real-packet prefix'):
        EvaluationEngine(target, EpsilonLinfCandidate(feature_names=FIELDS),
                         UniversalConstraintGatekeeper(),
                         target_normalization=stats,attack_normalization=stats).run(
            stats.normalize(clean),np.array([1]),feature_names=FIELDS,
            clean_physical=clean,valid_mask=bad)
    assert target.calls == []


def test_paired_report_with_no_eligible_produces_strict_json(monkeypatch, tmp_path, capsys):
    from scripts.paired_compare import main
    import sys
    from fixtures.ciciomt2024.comparison_registry import comparison_directories, commit_comparison_fixtures
    roots = comparison_directories(tmp_path, ('left', 'right'))
    from scripts.paired_compare import _COMMON_PROTOCOL_KEYS
    protocol={key:'same' for key in _COMMON_PROTOCOL_KEYS}
    protocol.update({'target_label':0,'strict_constraints':True,'comparable_budget_id':'same_verified_budget', 'final_hard_budget':None})
    for root in roots:
        directory=root/'per_seed'
        directory.mkdir(parents=True)
        (directory/'evaluate_seed_1.json').write_text(json.dumps({'protocol':protocol}))
        np.savez_compressed(directory/'matched_outcomes_seed1.npz',
            sample_ids=np.array(['a'],dtype=str),true_labels=np.array([0],dtype=np.int64),
            clean_predictions=np.array([0],dtype=np.int64),
            constraint_gated_defended_predictions=np.array([0],dtype=np.int64),
            accepted_mask=np.ones(1,dtype=bool),scored_mask=np.ones(1,dtype=bool),
            group_ids=np.array([],dtype=str))
    commit_comparison_fixtures(*roots)
    output=tmp_path/'paired.json'
    monkeypatch.setattr(sys,'argv',['paired_compare.py',str(roots[0]),str(roots[1]),
                                  '--out',str(output),'--replicates','10'])
    main()
    captured=capsys.readouterr().out
    assert 'NaN' not in captured and 'Infinity' not in captured
    report=json.loads(output.read_text(),parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    assert report['per_seed'][0]['eligible']==0
    assert report['per_seed'][0]['asr_left'] is None
    assert report['across_seed_delta']['delta_asr_mean'] is None


def test_cpu_pgd_optimizer_gatekeeper_budget_and_target_isolation():
    """Run a real transfer optimizer; reject post-projection excess before target calls."""
    import torch
    from torch import nn
    from attacks.feature_space.pgd import PGDAttack
    from models.wrapper import PyTorchModelWrapper

    torch.manual_seed(17)
    surrogate = PyTorchModelWrapper(nn.Sequential(
        nn.Linear(120, 8), nn.ReLU(), nn.Linear(8, 2)
    ))
    target = CountingTarget()
    physical, mask = source(2, flat=True)
    physical = np.repeat(physical, 3, axis=0)
    mask = np.repeat(mask, 3, axis=0)
    labels = np.ones(3, dtype=np.int64)
    stats = FeatureNormalization(np.zeros(6,np.float32), np.ones(6,np.float32), FIELDS)
    attack = PGDAttack(epsilon=0.6, alpha=0.2, steps=2,
                       feature_names=FIELDS, physical_finalizer='lattice')
    result = EvaluationEngine(
        target, attack, UniversalConstraintGatekeeper(strict=True),
        attack_model=surrogate, target_normalization=stats,
        attack_normalization=stats, batch_size=2,
    ).run(stats.normalize(physical), labels, feature_names=FIELDS,
          clean_physical=physical, source_view=tcp_source_view(physical, mask), valid_mask=mask, attack_kwargs={'seed':17})
    assert result.accepted_mask.shape == (3,)
    assert result.scored_mask.tolist() == result.accepted_mask.tolist()
    assert sum(target.calls) == 3 + int(result.accepted_mask.sum())
    assert result.metrics['final_hard_budget_checked'] == 1.0
    assert result.metrics['final_hard_budget_epsilon'] == 0.6
    assert result.attack_result.metadata['final_budget']['norm'] == 'linf'
    assert result.attack_result.authoritative_physical is None  # bounded batch lifetime
    assert surrogate._active_valid_mask is None


def test_per_position_normalization_in_flat_fixed20_budget():
    """Independent hard budget uses exact per-coordinate surrogate std, not target std."""
    from constraints.budget import FinalAttackBudget
    clean, mask = source(2, flat=True)
    adv = clean.copy()
    adv[0, 1] += 1.0   # position 0 IAT
    adv[0, 7] += 1.0   # position 1 IAT
    mean = np.zeros((120,), np.float32)
    std = np.ones((120,), np.float32)
    std[1] = 10.0
    std[7] = 1.0
    encoded = encode_normalized32(adv, FIELDS, np.zeros(120,np.float32), np.ones(120,np.float32))
    gate = UniversalConstraintGatekeeper(
        normalization_mean=np.zeros(120,np.float32),
        normalization_std=np.ones(120,np.float32),
    )
    report = gate.validate(encoded, FIELDS, authoritative_physical=adv,
                           original_physical=clean, source_applicable=tcp_applicability(mask), valid_mask=mask,
                           attack_budget=FinalAttackBudget('linf', 0.2),
                           budget_normalization_mean=mean,
                           budget_normalization_std=std)
    assert report.accepted.tolist() == [False]
    assert report.violations[-1].rule == 'attack_budget_linf_normalized_float32'
    adv[0, 7] -= 1.0
    encoded = encode_normalized32(adv,FIELDS,np.zeros(120,np.float32),np.ones(120,np.float32))
    report = gate.validate(encoded, FIELDS, authoritative_physical=adv,
                           original_physical=clean, source_applicable=tcp_applicability(mask), valid_mask=mask,
                           attack_budget=FinalAttackBudget('linf',0.2),
                           budget_normalization_mean=mean, budget_normalization_std=std)
    assert report.accepted.tolist() == [True]


def test_optional_padding_indicator_matches_occupancy_on_real_packets():
    """An appended mask feature cannot contradict the independent boolean mask."""
    clean, mask = source(1)
    indicator = (~mask).astype(np.float64)[...,None]
    physical = np.concatenate([clean, indicator], axis=2)
    names = (*FIELDS, 'FEAT_PAD_MASK')
    gate = UniversalConstraintGatekeeper()
    assert gate.validate(encode_normalized32(physical,names,None,None),names,
                         authoritative_physical=physical, original_physical=physical,
                         valid_mask=mask).accepted.tolist() == [True]
    forged = physical.copy()
    forged[0,0,-1] = 1.0  # real row cannot claim it is padding
    result = gate.validate(encode_normalized32(forged,names,None,None),names,
                           authoritative_physical=forged, original_physical=physical,
                           valid_mask=mask)
    assert result.accepted.tolist() == [False]
    assert any(v.rule == 'padding_indicator_occupancy' for v in result.violations)


def test_custom_named_padding_indicator_can_be_checked_explicitly():
    clean, mask = source(1)
    names = (*FIELDS, 'MY_PAD_INDICATOR')
    source_indicator = (~mask).astype(np.float64)[...,None]
    physical = np.concatenate([clean,source_indicator],axis=-1)
    gate = UniversalConstraintGatekeeper(
        padding_values={**{name: float(v) for name,v in zip(FIELDS,PAD)}, 'MY_PAD_INDICATOR':1.0},
        padding_indicator_name='MY_PAD_INDICATOR')
    assert gate.validate(encode_normalized32(physical,names,None,None),names,
                         authoritative_physical=physical,original_physical=physical,
                         valid_mask=mask).accepted.tolist()==[True]
    forged = physical.copy()
    forged[0,0,-1] = -0.0  # numeric zero is NOT authoritative canonical +0.0
    result = gate.validate(encode_normalized32(forged,names,None,None),names,
                           authoritative_physical=forged,original_physical=physical,
                           valid_mask=mask)
    assert result.accepted.tolist()==[False]


def test_default_padding_indicator_is_restored_by_feature_finalizer():
    physical, mask = source(1)
    physical = np.concatenate([physical,(~mask).astype(np.float64)[...,None]],axis=-1)
    names = (*FIELDS,'FEAT_PAD_MASK')
    class ChangeIndicator(FeatureSpaceAttack):
        def generate(self,x,y,**kwargs):
            edited = np.asarray(x,dtype=np.float32).copy()
            edited[0,0,-1] = 1.0
            return AttackResult(adversarial=edited)
    mean = np.zeros(7,np.float32)
    std = np.ones(7,np.float32)
    attack = ChangeIndicator(feature_names=names)
    result = attack.generate(encode_normalized32(physical,names,mean,std),np.array([1]),
        normalization_mean=mean,normalization_std=std,
        valid_mask=mask,_clean_authoritative_physical=physical)
    assert result.authoritative_physical[0,0,-1] == 0.0
    assert result.adversarial[0,0,-1] == 0.0


def test_configured_custom_padding_indicator_is_immutable_for_feature_attacks():
    from runtime.factory import _instantiate_attack
    import attacks.feature_space.pgd  # registry side effect for the real plugin
    names = (*FIELDS, 'MY_PAD_INDICATOR')
    cfg = {
        'dataset': {'params': {'include_padding_indicator': True,
                               'padding_indicator_name': 'MY_PAD_INDICATOR'}},
        'attack': {'name': 'pgd', 'immutable_features': ['DIR','FLG']},
    }
    attack_cls, parameters = _instantiate_attack(cfg, names)
    assert 'MY_PAD_INDICATOR' in parameters['immutable_features']
    assert attack_cls(**parameters).immutable_features[-1] == 'MY_PAD_INDICATOR'
    cfg['dataset']['params']['padding_indicator_name'] = 'ABSENT_INDICATOR'
    from core.exceptions import ConfigurationError
    with pytest.raises(ConfigurationError, match='padding indicator'):
        _instantiate_attack(cfg, names)
