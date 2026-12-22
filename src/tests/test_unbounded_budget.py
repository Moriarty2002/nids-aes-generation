"""Native and unbounded budget policies using controlled physical64 fixtures."""
from __future__ import annotations

import copy
import numpy as np
import pytest
import torch
from torch import nn

from attacks.feature_space.fgsm import FGSMAttack
from attacks.feature_space.bim import BIMAttack
from attacks.feature_space.pgd import PGDAttack
from constraints.budget import FinalAttackBudget, check_final_budget
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.dual_representation import encode_normalized32
from core.query_meter import ModelQueryMeter
from models.wrapper import PyTorchModelWrapper
from test_fgsm_physical_projection import NAMES, RANGES, fixture
from fixtures.ciciomt2024.numerical_source import tcp_applicability, tcp_source_view


class PLHead(nn.Module):
    def __init__(self, coefficient=.1):
        super().__init__()
        self.coefficient = nn.Parameter(torch.tensor(coefficient))

    def forward(self, x):
        score = x.reshape(len(x), 20, 6)[:, 0, 0] * self.coefficient
        return torch.stack((score, -score), dim=1)


def configured(cls=FGSMAttack, mode='native', **overrides):
    args = dict(feature_names=NAMES, immutable_features=('DIR', 'FLG'),
                clip_ranges=RANGES, physical_finalizer='auto' if cls is FGSMAttack else 'lattice', target_label=0,
                budget_mode=mode, epsilon=.01)
    if cls in (BIMAttack, PGDAttack): args.update(alpha=.01, steps=3)
    args.update(overrides)
    return cls(**args).bind_model(PyTorchModelWrapper(PLHead()))


def run(a, flat=False, raw=False, seed=17):
    clean, mask, names, mean, std = fixture(flat=flat)
    clean.reshape(1, 20, 6)[0, 0, 1] = 1e-230
    z = encode_normalized32(clean, names, mean, std)
    kwargs = dict(valid_mask=mask, normalization_mean=mean, normalization_std=std, seed=seed,
                  _source_applicable=tcp_applicability(mask))
    result = (a.generate.__wrapped__(a, z, np.ones(1, np.int64), **kwargs) if raw else
              a.generate(z, np.ones(1, np.int64), _clean_authoritative_physical=clean, **kwargs))
    return result, clean, mask, mean, std


@pytest.mark.parametrize('mode', [None, True, False, 0, 1, '', 'Native', 'unbound', [], {}])
def test_invalid_mode_refuses_before_inference(mode):
    model = PyTorchModelWrapper(PLHead())
    with ModelQueryMeter(model) as meter, pytest.raises((ValueError, TypeError)):
        a = configured(mode=mode).bind_model(model)
        run(a)
    assert meter.counts.inference_records == meter.counts.gradient_forward_records == 0


@pytest.mark.parametrize('mode', ['native', 'unbounded'])
@pytest.mark.parametrize('eps', [None, True, '0.01', float('inf'), float('nan'), -1.])
def test_bad_epsilon_refuses_before_inference(mode, eps):
    model = PyTorchModelWrapper(PLHead())
    with ModelQueryMeter(model) as meter, pytest.raises((ValueError, TypeError)):
        run(configured(mode=mode, epsilon=eps).bind_model(model))
    assert meter.counts.inference_records == meter.counts.gradient_forward_records == 0


@pytest.mark.parametrize('flat', [False, True])
@pytest.mark.parametrize('cls', [FGSMAttack, BIMAttack, PGDAttack])
def test_native_default_and_explicit_are_identical(cls, flat):
    a = configured(cls)
    del a.budget_mode
    first, *_ = run(a, flat)
    second, *_ = run(configured(cls), flat)
    assert np.asarray(first.authoritative_physical).tobytes() == np.asarray(second.authoritative_physical).tobytes()
    torch.testing.assert_close(first.adversarial, second.adversarial, rtol=0, atol=0)


@pytest.mark.parametrize('flat', [False, True])
def test_fgsm_same_finite_raw_step_distinct_physical_ablation(flat):
    raw_n, *_ = run(configured(), flat, raw=True)
    raw_u, *_ = run(configured(mode='unbounded'), flat, raw=True)
    torch.testing.assert_close(raw_n.adversarial, raw_u.adversarial, rtol=0, atol=0)
    native, clean, mask, mean, std = run(configured(), flat)
    free, *_ = run(configured(mode='unbounded'), flat)
    assert native.authoritative_physical.reshape(1, 20, 6)[0, 0, 0] == 101.
    assert free.authoritative_physical.reshape(1, 20, 6)[0, 0, 0] == 102.
    assert free.metadata['budget_contract']['variant'] == 'fgsm_no_hard_radius_adaptation'
    assert free.metadata['budget_contract']['final_hard_budget'] is None
    assert native.metadata['physical_projection']['policy'] == 'hard_linf_budget_aware_v1'
    assert not check_final_budget(np.asarray(free.authoritative_physical), clean, NAMES,
                                 FinalAttackBudget('linf', .01), mean, std)[0]
    assert configured(mode='unbounded').final_budget_contract() is None
    g=UniversalConstraintGatekeeper(normalization_mean=mean,normalization_std=std)
    p=np.asarray(free.authoritative_physical)
    assert g.validate(encode_normalized32(p,NAMES,mean,std),NAMES,authoritative_physical=p,
        original_physical=clean,source_applicable=tcp_applicability(mask), valid_mask=mask,attack_budget=None).accepted[0]


@pytest.mark.parametrize('cls', [BIMAttack, PGDAttack])
@pytest.mark.parametrize('flat', [False, True])
@pytest.mark.parametrize('targeted', [True, False])
def test_unprojected_signed_updates_and_costs(cls, flat, targeted):
    a = configured(cls, 'unbounded', target_label=0 if targeted else None)
    with ModelQueryMeter(a.model) as meter:
        raw, clean, mask, mean, std = run(a, flat, raw=True)
    z = encode_normalized32(clean, NAMES, mean, std)
    delta = raw.adversarial.detach().numpy() - z
    assert delta.reshape(1, 20, 6)[0, 0, 0] == pytest.approx(.03, abs=1e-7)
    assert np.count_nonzero(delta) == 1
    assert meter.counts.gradient_forward_records == 3
    assert meter.counts.inference_records == (2 if cls is PGDAttack else 1)
    again, *_ = run(a, flat, raw=True, seed=99)
    torch.testing.assert_close(raw.adversarial, again.adversarial, rtol=0, atol=0)
    final, *_ = run(a, flat)
    p = np.asarray(final.authoritative_physical).reshape(1, 20, 6)
    assert p[0, 0, 0] == 105.
    assert p[0, 0, 1] == 1e-230
    assert np.array_equal(p.view('u8')[0, 1:], clean.reshape(p.shape).view('u8')[0, 1:])


@pytest.mark.parametrize('cls', [FGSMAttack, BIMAttack, PGDAttack])
def test_native_zero_epsilon_is_a_zero_radius(cls):
    out, clean, *_ = run(configured(cls, epsilon=0.))
    assert np.asarray(out.authoritative_physical).tobytes() == clean.tobytes()
    assert configured(cls, epsilon=0.).final_budget_contract().epsilon == 0.


def test_unbounded_fgsm_zero_step_is_still_noop():
    out, clean, *_ = run(configured(mode='unbounded', epsilon=0.))
    assert np.asarray(out.authoritative_physical).tobytes() == clean.tobytes()


@pytest.mark.parametrize('method', ['trades', 'amd_gan', 'deepred', 'mirage', 'tantra', 'problem_space_dummy'])
def test_unsupported_role_fails_in_factory(method):
    from core.registry import discover_all
    from runtime.factory import _instantiate_attack
    discover_all()
    with pytest.raises(ValueError, match='unbounded'):
        _instantiate_attack({'attack': dict(name=method, budget_mode='unbounded')}, NAMES)


@pytest.mark.parametrize('field,value', [('PL',1501.), ('PL',100.25), ('WIN',65536.),
    ('WIN',2048.5), ('TTL',256.), ('TTL',64.5), ('IAT',-1e-230), ('DIR',1.), ('FLG',3.)])
def test_unbounded_gate_still_rejects_illegal_wire_edits(field, value):
    clean, mask, _, mean, std = fixture()
    physical = clean.copy(); physical[0, 0, NAMES.index(field)] = value
    encoded = encode_normalized32(physical, NAMES, mean, std)
    gate = UniversalConstraintGatekeeper(normalization_mean=mean, normalization_std=std)
    assert not gate.validate(encoded, NAMES, authoritative_physical=physical,
        original_physical=clean, source_applicable=tcp_applicability(mask), valid_mask=mask,
        method_ranges=RANGES, attack_budget=configured(mode='unbounded').final_budget_contract()).accepted[0]


def test_method_contract_no_hard_norm_and_training_projection():
    from attacks.budget_mode import contract, training_configuration
    for name in ('cw','deepfool','jsma','a2pm'):
        for mode in ('native','unbounded'):
            assert contract(name, mode)['budget_mode_effective'] == 'native_no_hard_lp_norm'
    for name in ('nids_gan','tdtce','a2pm'):
        a = dict(name=name, budget_mode='native', epsilon=.1, variant='same', params={'epochs':1})
        b = copy.deepcopy(a); b['budget_mode']='unbounded'
        assert training_configuration(a) == training_configuration(b)
        b['params']['epochs']=2
        assert training_configuration(a) != training_configuration(b)


def test_mode_cannot_be_hidden_in_params():
    from runtime.factory import _instantiate_attack
    with pytest.raises(ValueError, match='budget_mode'):
        _instantiate_attack({'attack':dict(name='pgd',budget_mode='native',params={'budget_mode':'unbounded'})},NAMES)


@pytest.mark.parametrize('cls', [BIMAttack, PGDAttack])
def test_unbounded_optional_box_retained(cls):
    a = configured(cls, 'unbounded', clip_max=[.64, 1e6, 1., 1e6, 255., 255.])
    out, *_ = run(a, raw=True)
    assert out.adversarial.reshape(1,20,6)[0,0,0] == np.float32(.64)


@pytest.mark.parametrize('method', ['nids_gan','tdtce','a2pm'])
def test_unbounded_training_refuses_before_artifact_or_model_access(method):
    from workflow.train import train_attack_seed
    with pytest.raises(ValueError, match='evaluation-only'):
        train_attack_seed(config={'dataset': {'name': 'ciciomt2024'}, 'attack':dict(name=method,budget_mode='unbounded')}, seed=3, gpu='cpu')


def test_unbounded_pointwise_initializer_and_cap():
    from attacks.feature_space.nids_constrained_pointwise import NIDSConstrainedPointwiseAttack
    class Threshold:
        def __init__(self): self.values=[]
        def predict(self,x):
            values=np.asarray(x).reshape(len(x),20,6)[:,0,0]
            self.values.extend(values.tolist())
            return np.where(values>110.,0,1)
    clean,mask,_,mean,std=fixture();mean[:]=0.;std[:]=1.
    # Make PL the only editable coordinate. All other packets are victim-owned.
    source=Threshold()
    a=NIDSConstrainedPointwiseAttack(budget_mode='unbounded',feature_names=NAMES,
        immutable_features=('DIR','FLG','IAT','WIN','TTL'),clip_ranges=RANGES,
        max_queries=20,init_queries=10,binary_steps=3,epsilon=.01).bind_model(source)
    out=a.generate(clean,np.ones(1,np.int64),_source_applicable=tcp_applicability(mask), valid_mask=mask,seed=7,
        normalization_mean=mean,normalization_std=std,_clean_authoritative_physical=clean)
    assert max(source.values)>100.+a.epsilon
    assert len(source.values)==out.queries[0]<=20
    assert out.authoritative_physical[0,0,0]>110.
    assert out.metadata['initialization_distribution']=='uniform_declared_legal_physical_support_then_round'
    a.max_queries=1;source.values=[]
    out=a.generate(clean,np.ones(1,np.int64),_source_applicable=tcp_applicability(mask), valid_mask=mask,seed=7,
        normalization_mean=mean,normalization_std=std,_clean_authoritative_physical=clean)
    assert out.queries.tolist()==[1] and np.array_equal(out.authoritative_physical,clean)


@pytest.mark.parametrize('ranges', [{},dict(RANGES,IAT=(0.,np.inf)),dict(RANGES,PL=(.2,.3))])
def test_pointwise_missing_legal_support_is_zero_work(ranges):
    from attacks.feature_space.nids_constrained_pointwise import NIDSConstrainedPointwiseAttack
    a=NIDSConstrainedPointwiseAttack(budget_mode='unbounded',feature_names=NAMES,
        immutable_features=('DIR','FLG'),clip_ranges=ranges)
    with pytest.raises(ValueError,match='support'):
        a.final_budget_contract()


@pytest.mark.parametrize('cls', [FGSMAttack,BIMAttack,PGDAttack])
def test_nonfinite_gradient_cannot_be_silently_signed_to_zero(cls):
    class NanGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x): return x.clone()
        @staticmethod
        def backward(ctx,grad): return grad*float('nan')
    class BadHead(PLHead):
        def forward(self,x): return super().forward(NanGradient.apply(x))
    a=configured(cls,'unbounded').bind_model(PyTorchModelWrapper(BadHead()))
    with pytest.raises(ValueError,match='Nonfinite'):
        run(a)


def test_actual_norms_use_forward_physical_truth_and_noop_populations():
    from evaluator.metrics import normalized_perturbations,perturbation_summary
    clean,mask,_,mean,std=fixture(4)
    final=clean.copy();final[0,0,0]+=2.;final[2,0,1]=1e-230
    stats=normalized_perturbations(final,clean,NAMES,mean,std)
    z=encode_normalized32(final,NAMES,mean,std).astype(np.float64)-encode_normalized32(clean,NAMES,mean,std).astype(np.float64)
    assert stats['linf'][0]==np.max(np.abs(z[0]))
    assert not stats['physical_noop'][2] and not stats['source_encoded_noop'][2]
    # A tiny physical edit can also be invisible to the float32 model.
    final[2,0,1]=np.nextafter(clean[2,0,1],np.inf)
    stats=normalized_perturbations(final,clean,NAMES,mean,std)
    assert not stats['physical_noop'][2] and stats['source_encoded_noop'][2]
    summary=perturbation_summary(stats,np.array([True,True,False,True]))
    assert summary['populations']['attempted']['count']==4
    assert summary['populations']['rejected']['count']==1


@pytest.mark.parametrize('mode', ['native','unbounded'])
@pytest.mark.parametrize('cls', [BIMAttack,PGDAttack])
def test_bad_box_refuses_before_any_forward(mode,cls):
    from evaluator.engine import EvaluationEngine
    from core.normalization import FeatureNormalization
    a=configured(cls,mode,clip_min=2.,clip_max=1.)
    target=PyTorchModelWrapper(PLHead(.2))
    clean,mask,_,mean,std=fixture()
    normalization=FeatureNormalization(mean,std,NAMES)
    with ModelQueryMeter(target) as target_meter,ModelQueryMeter(a.model) as source_meter:
        with pytest.raises(ValueError,match='box'):
            EvaluationEngine(target,a,UniversalConstraintGatekeeper(normalization_mean=mean,normalization_std=std),
                attack_model=a.model,attack_normalization=normalization,target_normalization=normalization).run(
                encode_normalized32(clean,NAMES,mean,std),np.ones(1,np.int64),feature_names=NAMES,
                clean_physical=clean,source_view=tcp_source_view(clean, mask), valid_mask=mask)
    assert target_meter.counts.inference_records==source_meter.counts.inference_records==0


@pytest.mark.parametrize('change', ['source','mask','padding','encoding'])
def test_unbounded_source_preflight_is_zero_inference(change):
    from evaluator.engine import EvaluationEngine
    from core.normalization import FeatureNormalization
    clean,mask,_,mean,std=fixture()
    if change=='source':clean[0,0,3]=-1.
    if change=='mask':mask[0,0]=False
    if change=='padding':clean[0,19,0]=1.
    encoded=encode_normalized32(clean,NAMES,mean,std)
    if change=='encoding':encoded[0,0,0]+=1.
    source=PyTorchModelWrapper(PLHead());target=PyTorchModelWrapper(PLHead(.2))
    normalization=FeatureNormalization(mean,std,NAMES)
    with ModelQueryMeter(target) as meter,pytest.raises((ValueError,RuntimeError)):
        EvaluationEngine(target,configured(PGDAttack,'unbounded'),
            UniversalConstraintGatekeeper(normalization_mean=mean,normalization_std=std),
            attack_model=source,attack_normalization=normalization,target_normalization=normalization).run(
            encoded,np.ones(1,np.int64),feature_names=NAMES,clean_physical=clean,valid_mask=mask)
    assert meter.counts.inference_records==0


def test_unbounded_target_feedback_is_forbidden():
    from attacks.base import AttackResult
    from evaluator.engine import EvaluationEngine
    from core.normalization import FeatureNormalization
    class BadPGD(PGDAttack):
        def generate(self,x,y,**kwargs):
            target.predict(x)
            return AttackResult(adversarial=np.asarray(x,np.float32))
    clean,mask,_,mean,std=fixture()
    target=PyTorchModelWrapper(PLHead(.2));source=PyTorchModelWrapper(PLHead())
    norm=FeatureNormalization(mean,std,NAMES)
    with pytest.raises(RuntimeError,match='Frozen evaluation target'):
        EvaluationEngine(target,BadPGD(budget_mode='unbounded',feature_names=NAMES),
            UniversalConstraintGatekeeper(normalization_mean=mean,normalization_std=std),
            attack_model=source,attack_normalization=norm,target_normalization=norm).run(
            encode_normalized32(clean,NAMES,mean,std),np.ones(1,np.int64),
            feature_names=NAMES,clean_physical=clean,source_view=tcp_source_view(clean, mask), valid_mask=mask)


def test_native_report_rejects_unbounded_treatment(tmp_path):
    import json
    from scripts.native_recipe_report import summarize_native_runs
    from test_native_recipe_reporting import _fixture, _refresh_registered_outputs

    root, runs = _fixture(tmp_path, n_seeds=1)
    path = runs['pgd'] / 'resolved_config.json'
    config = json.loads(path.read_text())
    config['attack']['budget_mode'] = 'unbounded'
    path.write_text(json.dumps(config))
    _refresh_registered_outputs(root)
    with pytest.raises(ValueError, match='Unbounded'):
        summarize_native_runs(runs, experiment_dir=root, expected_seeds=(1,))


def test_cross_mode_comparison_refuses_even_a_shared_comparable_budget_id(tmp_path):
    import json
    from scripts.paired_compare import compare_run_dirs
    from test_registered_comparison_reporting import _paired_fixture

    store, (left, right) = _paired_fixture(tmp_path)
    for directory, mode in ((left, 'native'), (right, 'unbounded')):
        path = directory / 'per_seed/evaluate_seed_1.json'
        report = json.loads(path.read_text())
        report['protocol'].update(budget_mode_requested=mode, budget_mode_effective=mode,
                                  comparable_budget_id='same_user_string')
        path.write_text(json.dumps(report))
        store.finish_execution(directory.name, success=True)
    with pytest.raises(ValueError, match='different threat models'):
        compare_run_dirs(left, right)


@pytest.mark.parametrize('mode',['native','unbounded'])
def test_illegal_within_epsilon_is_rejected_in_both_modes(mode):
    clean,mask,_,mean,std=fixture()
    illegal=clean.copy();illegal[0,0,0]+=.25
    assert check_final_budget(illegal,clean,NAMES,FinalAttackBudget('linf',.01),mean,std)[0]
    gate=UniversalConstraintGatekeeper(normalization_mean=mean,normalization_std=std)
    assert not gate.validate(encode_normalized32(illegal,NAMES,mean,std),NAMES,
        authoritative_physical=illegal,original_physical=clean,source_applicable=tcp_applicability(mask), valid_mask=mask,
        attack_budget=configured(mode=mode).final_budget_contract(),
        budget_normalization_mean=mean,budget_normalization_std=std).accepted[0]
