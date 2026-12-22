import numpy as np
import pytest

from attacks.feature_space.fgsm import FGSMAttack
from attacks.feature_space.bim import BIMAttack
from attacks.feature_space.pgd import PGDAttack
from attacks.base import AttackResult
from attacks.budget_mode import validate_configuration
from constraints.budget import FinalAttackBudget, check_final_budget
from core.dual_representation import encode_normalized32
from test_fgsm_physical_projection import fixture, NAMES, RANGES
from attacks.base import FeatureSpaceAttack
from fixtures.ciciomt2024.numerical_source import tcp_source_view


@pytest.mark.parametrize('cls,mode,effective', [
    (FGSMAttack,'native','hard_linf_budget_aware'), (FGSMAttack,'unbounded','lattice'),
    (BIMAttack,'native','continuous'), (PGDAttack,'native','continuous')])
def test_auto_preserves_direct_defaults(cls, mode, effective):
    from attacks.budget_mode import finalizer_receipt
    receipt = finalizer_receipt(cls(budget_mode=mode))
    assert receipt['requested'] == 'auto'
    assert receipt['effective'] == effective


@pytest.mark.parametrize('key,value', [('discrete_projection',True),
    ('physical_projection_policy','hard_linf_budget_aware_v1')])
def test_obsolete_controls_refused(key, value):
    with pytest.raises(ValueError, match='obsolete'):
        validate_configuration(dict(name='fgsm', **{key:value}))
    with pytest.raises(TypeError):
        FGSMAttack(**{key:value})


@pytest.mark.parametrize('value', [None, True, 'LATTICE', 'unknown', 1])
def test_selector_domain(value):
    with pytest.raises(ValueError, match='physical_finalizer'):
        validate_configuration(dict(name='bim',physical_finalizer=value))


@pytest.mark.parametrize('name', ['cw','deepfool','jsma','a2pm','nids_gan','amd_gan',
    'trades','transformer_gan','deepred','mirage','tantra','problem_space_dummy'])
def test_unsupported_hard_option(name):
    with pytest.raises(ValueError, match='hard_linf'):
        validate_configuration(dict(name=name, physical_finalizer='hard_linf_budget_aware'))


def test_unbounded_hard_option_refused():
    with pytest.raises(ValueError, match='native'):
        validate_configuration(dict(name='fgsm',budget_mode='unbounded',
                                    physical_finalizer='hard_linf_budget_aware'))


@pytest.mark.parametrize('cls', [FGSMAttack, BIMAttack, PGDAttack])
@pytest.mark.parametrize('flat', [False,True])
@pytest.mark.parametrize('per_position', [False,True])
def test_shared_numerical_kernel(cls, flat, per_position):
    from attacks._physical_linf_finalizer import prepare, finalize
    clean, mask, names, mean, std = fixture(flat=flat,per_position=per_position)
    a = cls(epsilon=.01,feature_names=names,immutable_features=('DIR','FLG'),
            clip_ranges=RANGES,physical_finalizer='hard_linf_budget_aware')
    z = encode_normalized32(clean,names,mean,std)
    q = z.copy();q.reshape(1,20,6)[0,0,0] += np.float32(.01)
    context = prepare(a,z,clean,dict(valid_mask=mask,normalization_mean=mean,normalization_std=std,
        _source_applicable=np.broadcast_to(mask[..., None], (len(mask), 20, 6)).copy()))
    out = finalize(a,AttackResult(adversarial=q,feature_names=names),context)
    assert out.authoritative_physical.reshape(1,20,6)[0,0,0] == 101.
    assert check_final_budget(out.authoritative_physical,clean,names,a.final_budget_contract(),mean,std).all()


def test_bim_uses_authoritative_wire_support_without_clip_ranges():
    from attacks._physical_linf_finalizer import prepare, finalize
    clean,mask,names,mean,std=fixture()
    a=BIMAttack(epsilon=.01,feature_names=names,immutable_features=('DIR','FLG'),
                physical_finalizer='hard_linf_budget_aware')
    z=encode_normalized32(clean,names,mean,std)
    q=z.copy();q[0,0,0]+=np.float32(.01)
    context=prepare(a,z,clean,dict(valid_mask=mask,normalization_mean=mean,normalization_std=std,
        _source_applicable=np.broadcast_to(mask[..., None], (len(mask), 20, 6)).copy()))
    out=finalize(a,AttackResult(adversarial=q),context)
    assert out.authoritative_physical[0,0,0] == 101.


@pytest.mark.parametrize('norm', ['linf','l2'])
def test_optimizer_predicate_exactly_matches_independent_comparator(norm):
    from attacks.budget_mode import encoded_budget_failures
    rng=np.random.default_rng(9)
    clean=rng.normal(size=(8,20,6)).astype(np.float64)
    candidate=clean+rng.normal(size=clean.shape)*.01
    mean=rng.normal(size=120);std=rng.uniform(.1,3.,120)
    budget=FinalAttackBudget(norm,.01)
    actual=encoded_budget_failures(encode_normalized32(candidate,NAMES,mean,std),
                                 encode_normalized32(clean,NAMES,mean,std),budget)
    np.testing.assert_array_equal(actual,~check_final_budget(candidate,clean,NAMES,budget,mean,std))


@pytest.mark.parametrize('policy,step,conversion_loss', [
    ('lattice',.01,False), ('continuous',.01,False), ('lattice',.03,False),
    ('hard_linf_budget_aware',.03,False), ('continuous',.01,True),
    ('hard_linf_budget_aware',.01,True)])
@pytest.mark.parametrize('target_scale',[1.,4.])
def test_exact_attribution_at_actual_gate_boundary(policy, step, conversion_loss, target_scale, tmp_path):
    import json
    import os
    from pathlib import Path
    from evaluator.engine import EvaluationEngine
    from core.normalization import FeatureNormalization
    from constraints.gatekeeper import UniversalConstraintGatekeeper
    from attacks.budget_mode import budget_stage_counts, encoded_budget_failures
    from core.dual_representation import decode_physical64
    # This deterministic proposal fixture tests the common boundary, independently
    # of published attack equations (which have separate golden regressions).
    class Proposal(FeatureSpaceAttack):
        attack_name='bim'
        hard_budget_norm='linf'
        epsilon=.01
        clip_min=clip_max=None
        def generate(self,x,y,**kwargs):
            q=np.array(x,copy=True);q.reshape(len(x),20,6)[:,0,1 if conversion_loss else 0]+=np.float32(step)
            self.proposals.append(q.copy())
            return AttackResult(adversarial=q,feature_names=NAMES)
    class Target:
        def predict(self,x):return np.ones(len(x),np.int64)
    class Gate(UniversalConstraintGatekeeper):
        def validate(self,x,names,**kwargs):
            if kwargs.get('attack_budget') is not None:
                self.inputs.append(kwargs['authoritative_physical'].copy())
            return super().validate(x,names,**kwargs)
    clean,mask,names,mean,std=fixture(5)
    std[0]=64.
    if conversion_loss:
        mean[1]=np.float32(2**46);std[1]=1.
        clean.reshape(5,20,6)[mask,1]=float(mean[1])
    stats=FeatureNormalization(mean,std,names)
    target_stats=FeatureNormalization(mean,std*target_scale,names)
    a=Proposal(feature_names=names,immutable_features=('DIR','FLG'),physical_finalizer=policy)
    a.proposals=[]
    gate=Gate(strict=True,normalization_mean=mean,normalization_std=target_stats.std);gate.inputs=[]
    output=EvaluationEngine(Target(),a,gate,target_normalization=target_stats,attack_normalization=stats,
        batch_size=2).run(target_stats.normalize(clean),np.ones(5,np.int64),feature_names=names,
                         clean_physical=clean,source_view=tcp_source_view(clean, mask), valid_mask=mask,attack_input_is_target_normalized=True)
    raw=np.concatenate(a.proposals);final=np.concatenate(gate.inputs)
    O=encoded_budget_failures(raw,stats.normalize(clean),a.final_budget_contract())
    C=~check_final_budget(decode_physical64(raw,names,mean,std),clean,names,a.final_budget_contract(),mean,std)
    F=~check_final_budget(final,clean,names,a.final_budget_contract(),mean,std)
    receipt=output.attack_result.metadata['budget_stage_diagnostics']
    expected=budget_stage_counts(O,C,F)
    assert {k:receipt[k] for k in expected}==expected
    assert receipt['attempted_count']==5
    assert output.metrics['final_hard_budget_failure_count']==int(F.sum())
    assert output.metrics['surrogate_generation_inference_records']==0
    assert output.metrics['surrogate_generation_gradient_forward_records']==0
    assert output.metrics['attack_eligible_sample_count']==5
    if conversion_loss:
        assert not O.any()
        np.testing.assert_array_equal(C,mask[:,0])
    elif step==.01:
        assert not O.any() and not C.any()
        assert F.any() == (policy=='lattice')
    else:
        assert O.all() and C.all()
    if policy=='hard_linf_budget_aware':assert not F.any()
    audit=dict(policy=policy,step=step,conversion_loss=conversion_loss,target_scale=target_scale,
               optimizer=O.tolist(),conversion=C.tolist(),final=F.tolist(),
               accepted=output.accepted_mask.tolist(),diagnostics=receipt)
    destination = tmp_path
    destination.mkdir(parents=True,exist_ok=True)
    (destination/f'attribution-{policy}-{step}-{conversion_loss}-{target_scale}.json').write_text(json.dumps(audit,indent=2)+'\n')


@pytest.mark.parametrize('name',['nids_constrained_pointwise','tdtce'])
def test_optional_native_capability(name):
    receipt=validate_configuration(dict(name=name,physical_finalizer='hard_linf_budget_aware'))
    assert receipt['physical_finalizer']['effective']=='hard_linf_budget_aware'


@pytest.mark.parametrize('mode,name,norm',[('unbounded','bim','linf'),('native','cw',None)])
def test_no_final_radius_has_no_fabricated_zero_counts(mode,name,norm):
    from evaluator.engine import EvaluationEngine
    from core.normalization import FeatureNormalization
    from constraints.gatekeeper import UniversalConstraintGatekeeper
    class Proposal(FeatureSpaceAttack):
        attack_name=name
        hard_budget_norm=norm
        clip_min=clip_max=None
        def generate(self,x,y,**kwargs):return AttackResult(adversarial=np.array(x,copy=True))
    if norm is not None:Proposal.epsilon=.01
    class Target:
        def predict(self,x):return np.ones(len(x),np.int64)
    clean,mask,names,mean,std=fixture()
    stats=FeatureNormalization(mean,std,names)
    output=EvaluationEngine(Target(),Proposal(feature_names=names,budget_mode=mode),
        UniversalConstraintGatekeeper(normalization_mean=mean,normalization_std=std),
        target_normalization=stats,attack_normalization=stats).run(stats.normalize(clean),np.ones(1,np.int64),
            feature_names=names,clean_physical=clean,source_view=tcp_source_view(clean, mask), valid_mask=mask)
    receipt=output.attack_result.metadata['budget_stage_diagnostics']
    assert receipt==dict(applicable=False,attempted_count=1,reason='no_registered_final_hard_budget')


def test_bad_hard_configuration_fails_before_clean_target_inference():
    import torch
    from evaluator.engine import EvaluationEngine
    from core.normalization import FeatureNormalization
    from constraints.gatekeeper import UniversalConstraintGatekeeper
    from models.wrapper import PyTorchModelWrapper
    from core.query_meter import ModelQueryMeter
    class Target:
        def predict(self,x):raise AssertionError('target accessed before invalid physics was refused')
    clean,mask,names,mean,std=fixture()
    stats=FeatureNormalization(mean,std,names)
    source=PyTorchModelWrapper(torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(120,2)))
    attack=PGDAttack(feature_names=names,immutable_features=('DIR','FLG'),
        clip_ranges={'PL':(-1.,1500.)},physical_finalizer='hard_linf_budget_aware')
    engine=EvaluationEngine(Target(),attack,UniversalConstraintGatekeeper(),attack_model=source,
        target_normalization=stats,attack_normalization=stats)
    with ModelQueryMeter(source) as meter,pytest.raises(ValueError,match='physical bounds'):
        engine.run(stats.normalize(clean),np.ones(1,np.int64),feature_names=names,
                   clean_physical=clean,source_view=tcp_source_view(clean, mask), valid_mask=mask)
    assert meter.counts.inference_records==meter.counts.gradient_forward_records==0
