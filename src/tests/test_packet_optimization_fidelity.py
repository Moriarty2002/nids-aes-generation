"""Packet optimization source equations and failure-first packet-domain acceptance.

Primary contracts: Goodfellow §4; Kurakin §2.2; Madry §2/Fig1;
Carlini-Wagner VI-A and author l2_attack.py compare/attack_batch;
Papernot IV-A/B Algorithms 2-3; DeepFool Algorithm 2;
Brockmann LCN2025 IV-C/E/F; TRADES Algorithm 1/author trades.py.
Raw operator probes intentionally precede physical finalization. Separate tests
exercise the actual finalizer, metering and registered evaluator.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from attacks.feature_space.fgsm import FGSMAttack
from attacks.feature_space.bim import BIMAttack
from attacks.feature_space.pgd import PGDAttack
from attacks.feature_space.cw import CWL2Attack, _normalized_wire_bounds
from attacks.feature_space.deepfool import DeepFoolAttack
from attacks.feature_space.jsma import JSMAAttack
from attacks.feature_space.trades import TRADESAttack
from attacks.feature_space.nids_constrained_pointwise import NIDSConstrainedPointwiseAttack
from attacks._linf_utils import project_linf_delta
from core.dual_representation import encode_normalized32
from core.query_meter import ModelQueryMeter
from models.wrapper import PyTorchModelWrapper
from fixtures.ciciomt2024.numerical_source import tcp_applicability

NAMES = ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')


def packets(lengths):
    source = np.tile(np.array([0., 0., -1., -1., -1., 0.]), (len(lengths), 20, 1))
    valid = np.arange(20)[None, :] < np.asarray(lengths)[:, None]
    source[valid] = [100., 1e-230, 0., 2048., 2., 64.]
    for row, count in enumerate(lengths):
        if count > 1:
            source[row, 1, 2] = 1.  # victim packet inside the real prefix
    return source, valid


def raw(attack, x, y, **kwargs):
    return attack.generate.__wrapped__(attack, x, y, **kwargs)


class PacketLogits(nn.Module):
    def __init__(self, classes=3):
        super().__init__()
        self.classes = classes
        self.seen = []

    def forward(self, x, valid_mask=None):
        assert valid_mask is not None
        self.seen.append(valid_mask.detach().cpu().numpy().copy())
        score = ((x[..., 0] + x[..., 3]) * valid_mask).sum(1)
        scores = torch.stack((score, 5.-score, -1.-score/2), dim=1)
        return scores[:, :self.classes]


def small_attack(name, **extra):
    params = dict(feature_names=NAMES, immutable_features=('DIR', 'FLG', 'IAT'))
    params.update(extra)
    if name == 'fgsm':
        return FGSMAttack(epsilon=.04, physical_finalizer='auto',
            clip_ranges=dict(PL=(0,1500), IAT=(0,1e6), WIN=(0,65535), TTL=(0,255)), **params)
    if name == 'bim': return BIMAttack(epsilon=.04, alpha=.01, steps=2, **params)
    if name == 'pgd': return PGDAttack(epsilon=.04, alpha=.01, steps=2, **params)
    if name == 'cw': return CWL2Attack(target_label=0, max_steps=2, binary_search_steps=1, **params)
    if name == 'deepfool': return DeepFoolAttack(max_steps=2, **params)
    if name == 'jsma': return JSMAAttack(target_label=0, max_perturbed_features=4,
                                        jacobian_batch_size=2, max_iterations=2, **params)
    return TRADESAttack(epsilon=.04, alpha=.01, steps=2, physical_finalizer='continuous', **params)


@pytest.mark.parametrize('name', ['fgsm','bim','pgd','cw','deepfool','jsma','trades'])
@pytest.mark.parametrize('classes', [2, 3])
def test_exact_mixed_packet_masks_and_protected_physical_truth(name, classes):
    source, valid = packets([1, 1, 3, 19, 20])
    mean, std = np.zeros(6), np.array([100., 1., 1., 1000., 1., 64.])
    x = encode_normalized32(source, NAMES, mean, std)
    network = PacketLogits(classes)
    wrapper = PyTorchModelWrapper(network)
    target = PyTorchModelWrapper(PacketLogits(classes))
    attack = small_attack(name).bind_model(wrapper)
    with ModelQueryMeter(target, forbidden=True) as blocked, ModelQueryMeter(wrapper) as meter:
        out = attack.generate(x, np.ones(5, dtype=int), _source_applicable=tcp_applicability(valid), valid_mask=valid, seed=9,
                              normalization_mean=mean, normalization_std=std,
                              _clean_authoritative_physical=source)
    assert blocked.counts.inference_records == blocked.counts.gradient_forward_records == 0
    assert meter.counts.gradient_forward_records > 0
    for observed in network.seen:
        assert any(np.array_equal(observed, candidate) for candidate in
                   [valid, valid[:1], valid[:2], valid[2:4], valid[4:]])
    actual = np.asarray(out.authoritative_physical)
    frozen = np.broadcast_to(~valid[...,None], source.shape).copy()
    frozen |= source[...,2:3] == 1.
    frozen[..., [1,2,4]] = True
    np.testing.assert_array_equal(actual.view('u8')[frozen], source.view('u8')[frozen])
    np.testing.assert_array_equal(out.adversarial, encode_normalized32(actual,NAMES,mean,std))


@pytest.mark.parametrize('budget', [0, 1, 4])
def test_jsma_pair_only_reuses_unsaturated_coordinates(budget):
    class Pair(nn.Module):
        def forward(self, x):
            score = x[:,0] + x[:,1]
            return torch.stack((score,10.-score,-score), dim=1)
    x = torch.zeros((1,4))
    attack = JSMAAttack(theta=.25, max_perturbed_features=budget, direction='increase',
                        target_label=0).bind_model(PyTorchModelWrapper(Pair()))
    result = raw(attack,x,np.array([1]))
    expected = torch.tensor([[.5,.5,0.,0.]]) if budget == 4 else x
    torch.testing.assert_close(result.adversarial,expected)
    assert result.metadata['iterations_executed'] == (2 if budget == 4 else 0)


@pytest.mark.parametrize('direction,sign', [('increase',1.),('decrease',-1.)])
def test_jsma_multiclass_pair_ties_saturation_and_exhaustion(direction,sign):
    class Scores(nn.Module):
        def forward(self,x):
            # Equal pair scores: first upper-triangle pair wins, then saturates.
            s = sign*x.sum(1)
            return torch.stack((s,10.-s,-2*s),dim=1)
    x=torch.zeros((1,4))
    attack=JSMAAttack(theta=.25,target_label=0,direction=direction,
                      clip_min=-.25,clip_max=.25,max_perturbed_features=4).bind_model(PyTorchModelWrapper(Scores()))
    out=raw(attack,x,np.array([1]))
    torch.testing.assert_close(out.adversarial,torch.full_like(x,sign*.25))
    assert out.metadata['iterations_executed']==2


@pytest.mark.parametrize('targeted', [False,True])
def test_cw_confidence_best_l2_and_per_record_constant_search(monkeypatch,targeted):
    class Scores(nn.Module):
        def forward(self,x):
            s=x[:,0]-x[:,1]
            return torch.stack((s,torch.zeros_like(s)),dim=1)
    starts=[]
    class ScriptedAdam:
        def __init__(self,parameters,lr):
            self.variable=list(parameters)[0]; self.step_index=0
        def zero_grad(self,set_to_none=True): self.variable.grad=None
        def step(self):
            if self.step_index==0: starts.append(-self.variable.grad[:,0].detach().clone())
            with torch.no_grad(): self.variable[:,0]=[.1,1.3,1.1,1.4][self.step_index]
            self.step_index+=1
    monkeypatch.setattr(torch.optim,'Adam',ScriptedAdam)
    x=torch.tensor([[0.,.05],[0.,2.]])
    attack=CWL2Attack(targeted=targeted,target_label=0 if targeted else None,
        confidence=1.,initial_const=1.,max_steps=4,binary_search_steps=2,abort_early=False,
        feature_names=('IAT','TTL'),immutable_features=('TTL',)).bind_model(PyTorchModelWrapper(Scores()))
    with ModelQueryMeter(attack.model) as meter:
        out=raw(attack,x,np.array([1,1]))
    assert out.success_mask.tolist()==[True,False]
    assert float(out.adversarial[0,0])==pytest.approx(1.1)
    torch.testing.assert_close(starts[0],torch.ones(2))
    torch.testing.assert_close(starts[1],torch.tensor([.5,10.]))
    assert meter.counts.gradient_forward_records == 2 * 4 * 2
    assert meter.counts.inference_records == 2 * (2 + 1)


def test_cw_final_upper_constant_retry_and_abort(monkeypatch):
    seen=[]
    class Scores(nn.Module):
        def forward(self,x): return torch.cat((x,1.-x),dim=1)
    class NoMoveAdam:
        def __init__(self,parameters,lr): self.variable=list(parameters)[0]
        def zero_grad(self,set_to_none=True): self.variable.grad=None
        def step(self): seen.append(-float(self.variable.grad[0,0])/2)
    monkeypatch.setattr(torch.optim,'Adam',NoMoveAdam)
    attack=CWL2Attack(target_label=0,initial_const=.01,max_steps=1,binary_search_steps=10,
                      abort_early=False).bind_model(PyTorchModelWrapper(Scores()))
    raw(attack,torch.zeros((1,1)),np.array([1]))
    assert seen[-1]==pytest.approx(1e10)
    seen.clear()
    attack.binary_search_steps=1;attack.max_steps=20;attack.abort_early=True;attack.abort_check_every=1
    out=raw(attack,torch.zeros((1,1)),np.array([1]))
    assert out.metadata['total_optimizer_steps']==2


@pytest.mark.parametrize('targeted', [False,True])
@pytest.mark.parametrize('classes', [1,2,3])
@pytest.mark.parametrize('name', ['fgsm','bim','pgd'])
def test_sign_equations_projection_seed_and_exact_cost(name,classes,targeted):
    weight=torch.tensor([[1.,-2.,0.],[-1.,.5,0.],[.2,1.,0.]])[:classes]
    bias=torch.tensor([.2,.8,-.5])[:classes]
    class Linear(nn.Module):
        def __init__(self): super().__init__(); self.inputs=[]
        def forward(self,x): self.inputs.append(x.detach().clone()); return x@weight.T+bias
    net=Linear();wrapper=PyTorchModelWrapper(net)
    params=dict(epsilon=.2,clip_min=-.1,clip_max=.3,targeted=targeted,target_label=0 if targeted else None)
    attack=(FGSMAttack(**params) if name=='fgsm' else
            BIMAttack(alpha=.15,steps=2,**params) if name=='bim' else PGDAttack(alpha=.15,steps=2,**params)).bind_model(wrapper)
    x=torch.tensor([[.1,.1,0.],[.05,.2,0.]])
    labels=torch.ones(2,dtype=torch.long)
    seed=13
    delta=torch.zeros_like(x)
    if name=='pgd':
        delta.uniform_(-.2,.2,generator=torch.Generator().manual_seed(seed))
        delta=(x+delta).clamp(-.1,.3)-x
    iterations=1 if name=='fgsm' else 2
    expected_inputs=[]
    for _ in range(iterations):
        leaf=(x+delta).detach().requires_grad_(True);expected_inputs.append(leaf.detach())
        scores=leaf@weight.T+bias
        chosen=torch.zeros_like(labels) if targeted else labels
        loss=(nn.functional.binary_cross_entropy_with_logits(scores.flatten(),chosen.float()) if classes==1
              else nn.functional.cross_entropy(scores,chosen))
        grad=torch.autograd.grad(loss,leaf)[0]
        delta=(delta+(-1 if targeted else 1)*(.2 if name=='fgsm' else .15)*grad.sign()).clamp(-.2,.2)
        delta=(x+delta).clamp(-.1,.3)-x
    with ModelQueryMeter(wrapper) as meter: out=raw(attack,x,labels,seed=seed)
    torch.testing.assert_close(out.adversarial,x+delta)
    offset=1 if name=='pgd' else 0
    for observed,expected in zip(net.inputs[offset:-1],expected_inputs): torch.testing.assert_close(observed,expected)
    assert meter.counts.gradient_forward_records==2*iterations
    assert meter.counts.inference_records==2+(1 if name=='pgd' else 0)


@pytest.mark.parametrize('lower,upper', [(1.,-1.),(float('nan'),1.),([0.,0.],[1.,1.])])
def test_invalid_linf_bounds_fail_closed(lower,upper):
    with pytest.raises(ValueError):
        project_linf_delta(torch.zeros((1,3)),torch.zeros((1,3)),torch.ones((1,3)),epsilon=.1,
                           clip_min=lower,clip_max=upper,feature_names=())


@pytest.mark.parametrize('field,value', [('epsilon',float('nan')),('alpha',float('inf')),('steps',1.5)])
def test_pgd_invalid_parameters(field,value):
    with pytest.raises(ValueError): PGDAttack(**{field:value})


@pytest.mark.parametrize('bounds', [(1.,0.),(float('nan'),1.)])
def test_cw_invalid_physical_bounds_are_not_an_unbounded_relaxation(bounds):
    with pytest.raises(ValueError):
        _normalized_wire_bounds(torch.zeros((1,1)),('IAT',),{'IAT':bounds},
                                np.zeros(1),np.ones(1),torch.ones((1,1),dtype=torch.bool))


@pytest.mark.parametrize('classes', [1,2,3])
def test_trades_kl_equation_gaussian_start_and_exact_meter(classes):
    class Scores(nn.Module):
        def __init__(self): super().__init__();self.inputs=[]
        def forward(self,x):
            self.inputs.append(x.detach().clone());s=x[:,0]-2*x[:,1]
            return s[:,None] if classes==1 else torch.stack((s,-s,.5*s),dim=1)[:,:classes]
    x=torch.tensor([[.2,-.1],[.4,.2]])
    seed=31;alpha=.01;epsilon=.04
    noise=.001*torch.randn(x.shape,generator=torch.Generator().manual_seed(seed))
    def logits(z):
        s=z[:,0]-2*z[:,1]
        return torch.stack((torch.zeros_like(s),s),dim=1) if classes==1 else torch.stack((s,-s,.5*s),dim=1)[:,:classes]
    clean=torch.softmax(logits(x),dim=1).detach()
    delta=noise.clamp(-epsilon,epsilon)
    for _ in range(2):
        leaf=(x+delta).detach().requires_grad_(True)
        loss=nn.functional.kl_div(torch.log_softmax(logits(leaf),dim=1),clean,reduction='batchmean')
        grad=torch.autograd.grad(loss,leaf)[0]
        delta=(delta+alpha*grad.sign()).clamp(-epsilon,epsilon)
    net=Scores();wrapper=PyTorchModelWrapper(net)
    attack=TRADESAttack(epsilon=epsilon,alpha=alpha,steps=2).bind_model(wrapper)
    torch.manual_seed(seed)
    with ModelQueryMeter(wrapper) as meter: out=raw(attack,x,np.ones(2),seed=seed)
    torch.testing.assert_close(net.inputs[1],x+noise)
    torch.testing.assert_close(torch.as_tensor(out.adversarial),x+delta)
    assert meter.counts.inference_records==2
    assert meter.counts.gradient_forward_records==4
    assert float(delta.abs().max())>.01


def test_training_trades_inner_gaussian_start_only():
    from defenses.robust_optimization import trades_loss
    class Scores(nn.Module):
        def __init__(self): super().__init__();self.inputs=[]
        def forward(self,x): self.inputs.append(x.detach().clone());return torch.cat((x,-x),dim=1)
    net=Scores();wrapper=PyTorchModelWrapper(net);x=torch.tensor([[.2],[.3]])
    torch.manual_seed(31);expected=.001*torch.randn_like(x)
    torch.manual_seed(31)
    trades_loss(wrapper,x,torch.ones(2,dtype=torch.long),steps=1)
    torch.testing.assert_close(net.inputs[1],x+expected)


def test_pointwise_sequence_oracle_receives_record_mask_and_exact_query_cost():
    source,valid=packets([1,1,3,19,20]);mean=np.zeros(6);std=np.ones(6)*100
    net=PacketLogits(2);wrapper=PyTorchModelWrapper(net)
    attack=NIDSConstrainedPointwiseAttack(feature_names=NAMES,epsilon=.2,init_queries=2,
        max_queries=3,immutable_features=('DIR','FLG')).bind_model(wrapper)
    with wrapper.attack_mask_context(valid),ModelQueryMeter(wrapper) as meter:
        out=attack.generate(source,np.ones(5,dtype=int),_source_applicable=tcp_applicability(valid), valid_mask=valid,seed=12,
            normalization_mean=mean,normalization_std=std,_clean_authoritative_physical=source)
    assert sum(out.queries)==meter.counts.inference_records
    assert meter.counts.gradient_forward_records==0
    assert all(1<=cost<=3 for cost in out.queries)
    assert all(any(np.array_equal(m,valid[i:i+1]) for i in range(5)) for m in net.seen)


def test_deepfool_linear_distance_zero_gradient_and_exact_cost():
    layer=nn.Linear(2,3)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.,0.],[0.,0.],[2.,0.]]))
        layer.bias.copy_(torch.tensor([-2.,.2,.1]))
    wrapper=PyTorchModelWrapper(layer)
    attack=DeepFoolAttack(max_steps=1,overshoot=.02).bind_model(wrapper)
    with ModelQueryMeter(wrapper) as meter: out=raw(attack,torch.zeros((2,2)),np.ones(2,dtype=int))
    torch.testing.assert_close(out.adversarial[:,0],torch.full((2,),(.1+1e-5)/2*1.02))
    assert out.success_mask.tolist()==[True,True]
    assert meter.counts.gradient_forward_records==2 and meter.counts.inference_records==2
    with torch.no_grad(): layer.weight.zero_()
    out=raw(attack,torch.zeros((2,2)),np.ones(2,dtype=int))
    assert torch.equal(out.adversarial,torch.zeros((2,2)))


def test_tantra_is_explicitly_unverified_and_never_paper_admitted():
    from scripts.native_recipe_report import _method_publication_evidence,_paper_admitted
    evidence=_method_publication_evidence('tantra')
    assert evidence['source_fidelity_status']=='source_fidelity_unverified'
    assert not _paper_admitted(evidence)


@pytest.mark.parametrize('name',['fgsm','bim','jsma','cw','trades'])
def test_zero_gradients_do_not_create_updates(name):
    class Plateau(nn.Module):
        def forward(self,x):
            z=x.sum(1)*0
            return torch.stack((z,z+1,z-1),dim=1)
    x=torch.zeros((1,4));wrapper=PyTorchModelWrapper(Plateau())
    attack=small_attack(name)
    attack.feature_names=();attack.immutable_features=()
    attack.bind_model(wrapper)
    out=raw(attack,x,np.array([1]),seed=2)
    actual=torch.as_tensor(out.adversarial)
    if name=='trades':
        noise=.001*torch.randn(x.shape,generator=torch.Generator().manual_seed(2))
        torch.testing.assert_close(actual,noise)
    else: torch.testing.assert_close(actual,x)


def test_jsma_no_valid_pair_and_untargeted_target_selection():
    class Scores(nn.Module):
        def forward(self,x):
            s=x[:,0]+x[:,1]
            return torch.stack((s,1.-s,-3.-s),dim=1)
    wrapper=PyTorchModelWrapper(Scores())
    x=torch.zeros((1,4))
    attack=JSMAAttack(theta=1.,max_perturbed_features=2,targeted=False).bind_model(wrapper)
    out=raw(attack,x,np.array([1]))
    assert out.success_mask.tolist()==[True]
    torch.testing.assert_close(out.adversarial,torch.tensor([[1.,1.,0.,0.]]))
    attack.clip_min=0.;attack.clip_max=torch.tensor([1.,0.,0.,0.])
    out=raw(attack,x,np.array([1]))
    torch.testing.assert_close(out.adversarial,x)


@pytest.mark.parametrize('classes',[2,3])
@pytest.mark.parametrize('targeted',[False,True])
def test_cw_hinge_and_confidence_boundary_author_ties(classes,targeted):
    scores=torch.tensor([[1.,0.,-1.],[.5,0.,-1.]])[:,:classes]
    labels=torch.ones(2,dtype=torch.long)
    attack=CWL2Attack(confidence=1.)
    margin=attack._margin_loss(scores,labels,targeted=targeted,target_label=0 if targeted else None,confidence=1.)
    torch.testing.assert_close(margin,torch.tensor([0.,.5]))
    success=attack._successful(scores,labels,targeted=targeted,target_label=0 if targeted else None)
    # At equality argmax chooses class 0 for either adjusted-score comparison.
    assert success.tolist()==[True,False]


def test_jsma_zero_budget_forward_still_receives_exact_mask():
    source,valid=packets([1,1,3,19,20])
    net=PacketLogits();wrapper=PyTorchModelWrapper(net)
    attack=JSMAAttack(feature_names=NAMES,max_perturbed_features=0,target_label=0).bind_model(wrapper)
    out=raw(attack,torch.as_tensor(source,dtype=torch.float32),np.ones(5,dtype=int),
            valid_mask=valid,normalization_mean=np.zeros(6),normalization_std=np.ones(6))
    assert len(net.seen)==1
    np.testing.assert_array_equal(net.seen[0],valid)
    assert not out.success_mask.any()


def test_trades_single_logit_seed_is_independent_of_global_rng():
    class Binary(nn.Module):
        def forward(self,x): return x.sum(1,keepdim=True)
    attack=TRADESAttack(steps=1).bind_model(PyTorchModelWrapper(Binary()))
    x=torch.zeros((2,3))
    torch.manual_seed(1);first=raw(attack,x,np.ones(2),seed=31)
    torch.manual_seed(999);again=raw(attack,x,np.ones(2),seed=31)
    np.testing.assert_array_equal(first.adversarial,again.adversarial)
    # KL ascent must move away from the initial .001 noise, even for one logit.
    noise=.001*torch.randn(x.shape,generator=torch.Generator().manual_seed(31))
    assert np.all(np.abs(first.adversarial-noise.numpy())>.009)


def test_jsma_chunked_jacobian_cost_counts_forwards_not_classes():
    class Scores(nn.Module):
        def forward(self, x):
            score = x[:, 0] + x[:, 1]
            return torch.stack((score, 1.-score, -score), dim=1)

    wrapper = PyTorchModelWrapper(Scores())
    attack = JSMAAttack(theta=.25, max_perturbed_features=2, target_label=0,
                        jacobian_batch_size=2).bind_model(wrapper)
    with ModelQueryMeter(wrapper) as meter:
        raw(attack, torch.zeros((3, 4)), np.ones(3, dtype=int))
    # Three Jacobian rows share one differentiable forward per chunk.
    assert meter.counts.gradient_forward_calls == 2
    assert meter.counts.gradient_forward_records == 3
    assert meter.counts.inference_calls == 2
    assert meter.counts.inference_records == 6


def test_cw_large_protected_coordinates_do_not_disable_finite_tanh_box():
    # Constant-field normalization can map immutable/padded fields to 1e12.
    # Their dummy interval must stay nondegenerate in float32; the edit mask
    # (rather than those irrelevant bounds) restores the exact protected truth.
    x=torch.tensor([[.2,-3e12]])
    mask=torch.tensor([[True,False]])
    bounds=_normalized_wire_bounds(x,('IAT','FLG'),{'IAT':(0.,1.)},
                                  np.zeros(2),np.ones(2),mask)
    assert bounds is not None, 'Protected dummy-box collapse forced an unbounded relaxation'
    lower,upper=bounds
    assert torch.isfinite(lower).all() and torch.isfinite(upper).all()
    assert torch.all(upper>lower)
