"""Independent ICC/WOOT equations; synthetic memory only, no traffic codec."""
import copy
import inspect
import math
import random
from collections import deque

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from attacks.problem_space import mirage as m, deepred as d


def block(times=(0., 1., 3.), sizes=(3, 3, 3), seq=100):
    packets=[]
    cursor=seq
    for i,(time,size) in enumerate(zip(times,sizes)):
        packets.append(dict(direction=0,timestamp=time,payload=bytes([65+i])*size,
                            seq=cursor,ack=0,flags='PA',DIR=0,FLG=24))
        cursor=(cursor+size)%2**32
    packets.append(dict(direction=1,timestamp=times[-1]+1.,payload=b'',seq=444,
                        ack=cursor,flags='A',DIR=1,FLG=16))
    return packets


class Policy(nn.Module):
    def __init__(self,actions=(1,0),width=2):
        super().__init__(); self.actions=iter(actions); self.width=width
    def forward(self,x,lengths):
        out=torch.zeros((len(x),self.width));out[:,next(self.actions)]=1.
        return out


def reconstruct(flow,policy=None,**kw):
    options=dict(length_actions=(4,),time_factors=(.5,2.),min_payload=1,
                 max_payload=8,max_history=8,time_scale=1.)
    options.update(kw)
    return m._reconstruct_flow(flow,m._parse_blocks(flow,1,8),policy or Policy(),**options)


def test_f3_mirage_state_transition_reflects_chosen_action():
    flow=block();changed,trace=reconstruct(flow)
    assert [len(p['payload']) for p in changed[:3]]==[3,4,2]
    np.testing.assert_allclose([p['timestamp'] for p in changed[:3]],[0.,1.5,3.])
    assert trace[0][0][-1,2]==pytest.approx(6/8)
    for i,(_,action,future,done) in enumerate(trace,1):
        assert future[-1,0]==pytest.approx(len(changed[i]['payload'])/8)
        assert math.expm1(float(future[-1,1])*math.log(2))==pytest.approx(
            changed[i]['timestamp']-changed[i-1]['timestamp'],rel=1e-6)
        assert done==(i==2)


def test_f3_mirage_in_memory_block_invariants():
    flow=block(seq=2**32-4); original=copy.deepcopy(flow)
    changed,trace=reconstruct(flow)
    assert flow==original and changed[-1] is flow[-1]
    assert m._topology_verified(flow,changed,[(0,1,2)],1,8)
    assert b''.join(p['payload'] for p in flow)==b''.join(p['payload'] for p in changed)
    assert [p['seq'] for p in changed[:3]]==[2**32-4,2**32-1,3]
    for a,b in zip(flow,changed):
        assert all(a[k]==b[k] for k in a.keys()-{'seq','payload','timestamp'})


@pytest.mark.parametrize('times',[(0.,0.,1e-13),(0.,1e-13,2e-13),(0.,0.,0.)])
def test_f3_mirage_zero_and_tiny_intervals(times):
    flow=block(times=times);changed,trace=reconstruct(flow)
    assert changed[0]['timestamp']==times[0] and changed[2]['timestamp']==times[-1]
    gaps=np.diff([p['timestamp'] for p in changed[:3]])
    assert (gaps>=0).all()
    if times[1]==times[0]: assert gaps[0]==0.
    if times[-1]>0: assert gaps[-1]>0
    assert m._statistics(flow).dtype==np.float64


def test_f3_mirage_two_packet_structural_limit():
    flow=block(times=(0.,1.),sizes=(3,3))
    changed,trace=reconstruct(flow,Policy((1,)))
    assert changed==flow and len(trace)==1 and trace[0][3]


@pytest.mark.parametrize('scale',[1e-210,1e-300])
def test_f3_mirage_causal_timing_preserves_float64_tiny_intervals(scale):
    flow=block(times=(0.,scale,3*scale))
    changed,_=reconstruct(flow)
    # Compute the dimensionless ratio first; multiplying R*w first underflows.
    assert changed[1]['timestamp']>0.
    assert changed[1]['timestamp']/scale==pytest.approx(1.5)
    assert changed[2]['timestamp']==3*scale
    assert flow[1]['timestamp']==scale


@pytest.mark.parametrize('valid_length',[0,1,3,19,20])
def test_f3_mirage_horizon_and_mask(valid_length):
    flow=block();mask=np.arange(20)<valid_length
    changed,trace=reconstruct(flow,valid_mask=mask)
    if valid_length<3: assert changed==flow and trace==[]
    else: assert len(trace)==2
    long=block(times=tuple(float(i) for i in range(21)),sizes=(3,)*21)
    untouched,tr=reconstruct(long)
    assert untouched==long and tr==[]


@pytest.mark.parametrize('histories',[[],[np.empty((0,3))],[np.ones((2,2))],
                                     [np.array([[1.,np.nan,0.]])]])
def test_f3_mirage_invalid_histories_fail_closed(histories):
    with pytest.raises(ValueError): m._to_batch(histories,torch.device('cpu'))


def test_f3_mirage_bilstm_packed_histories():
    torch.manual_seed(3);net=m._BiLSTMQ(6,hidden=4).eval()
    histories=[np.ones((n,3),dtype=np.float32)*n for n in (3,1,5)]
    x,lens=m._to_batch(histories,torch.device('cpu'))
    actual=net(x,lens)
    expected=torch.cat([net(*m._to_batch([h],torch.device('cpu'))) for h in histories])
    torch.testing.assert_close(actual,expected)
    x[1,1:]=9999
    torch.testing.assert_close(net(x,lens),expected)
    assert net.lstm.num_layers==2 and net.lstm.bidirectional


@pytest.mark.parametrize('p',[0.,.5,1.])
def test_f3_mirage_reward_source_equation(p):
    assert m._confidence_reward(p)==pytest.approx(2/(1+math.exp(1-p))-1,abs=1e-15)


def test_f3_mirage_surrogate_only_reward():
    class Simulator(nn.Module):
        def forward(self,x): return torch.tensor([[0.,math.log(3.),math.log(6.)]])
    selected=np.arange(20);mean=np.zeros(20);scale=np.ones(20)
    reward=m._reward(Simulator(),block(),2,selected,mean,scale)
    assert reward==pytest.approx(2/(1+math.exp(.4))-1,abs=1e-7)


def test_f3_mirage_prefix_rewards_and_block_terminals():
    flow=block();second=block(times=(5.,6.,8.),seq=109)
    flow.extend(second)
    changed,trace=reconstruct(flow,Policy((1,0,1,0)))
    seen=[]
    def reward(prefix): seen.append(len(prefix));return len(prefix)/10
    replay=m._rewarded_transitions(changed,[(0,1,2),(4,5,6)],trace,reward)
    assert seen==[2,3,6,7]
    assert [row[2] for row in replay]==[.2,.3,.6,.7]
    assert [row[4] for row in replay]==[False,True,False,True]


def test_f3_mirage_bellman_terminal_nonterminal():
    class Q(nn.Module):
        def __init__(self,values): super().__init__();self.values=nn.Parameter(torch.tensor(values))
        def forward(self,x,lengths): return self.values.expand(len(x),-1)
    online=Q([.1,.2]);target=Q([.3,.4]);optim=torch.optim.SGD(online.parameters(),lr=.1)
    s=np.ones((1,3),dtype=np.float32)
    replay=deque([(s,0,.5,s,False),(s,1,-.2,s,True)])
    # RHS = [.5+.9*.4, -.2]; Huber quadratic region for both residuals.
    expected=((.1-.86)**2+(.2+.2)**2)/4
    loss=m._dqn_update(online,target,optim,replay,random.Random(1),2,.9)
    assert loss==pytest.approx(expected)
    torch.testing.assert_close(online.values,torch.tensor([.138,.18]))
    assert target.values.grad is None
    torch.testing.assert_close(target.values,torch.tensor([.3,.4]))


def test_f3_mirage_source_vs_local_action_schema_disclosed():
    assert m._FORMAT_VERSION==2
    assert 'discret' in m.__doc__.lower() and 'privacy' in m.__doc__.lower()


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),-1.])
def test_f3_mirage_statistical_transform_rejects_invalid(bad):
    values=np.ones(len(m._STAT_NAMES),dtype=np.float64);values[0]=bad
    with pytest.raises(ValueError):
        m._transform_statistics(values,np.arange(20),np.zeros(20),np.ones(20))


def test_f3_mirage_empty_statistics_are_finite():
    values=m._statistics([])
    assert values.dtype==np.float64 and values.shape==(len(m._STAT_NAMES),)
    assert np.array_equal(values,np.zeros_like(values))


def test_f3_mirage_selected_feature_transform_fit_and_frozen_missing_class():
    x=np.arange(2*len(m._STAT_NAMES),dtype=np.float64).reshape(2,-1)*1e-12
    selected=np.arange(20)
    net,mean,std,_=m._fit_simulator(x,np.array([2,2]),selected,[0,2,5],
        epochs=1,batch_size=2,lr=.001,seed=7)
    expected=np.log1p(x[:,selected])
    np.testing.assert_allclose(mean,expected.mean(0),rtol=1e-15)
    np.testing.assert_allclose(std,np.maximum(expected.std(0),1e-6),rtol=1e-15)
    np.testing.assert_array_equal(m._transform_statistics(x[0],selected,mean,std),
        ((expected[0]-mean)/std).astype(np.float32))
    assert net(torch.zeros(1,20)).shape==(1,3)
    assert not any(p.requires_grad for p in net.parameters())


def test_f3_deepred_source_generator_input_output_and_shape():
    assert list(inspect.signature(d._Generator.forward).parameters)==['self','noise']
    net=d._Generator(4,2).eval()
    assert [(l.in_features,l.out_features) for l in net.layers if isinstance(l,nn.Linear)]==[(4,64),(64,128),(128,256),(256,2)]
    assert sum(isinstance(l,nn.BatchNorm1d) for l in net.layers)==3
    z=torch.tensor([[1.,2.,3.,4.],[-1.,-2.,-3.,-4.]])
    assert torch.all(net(z)>0)
    torch.testing.assert_close(net(z),net(z))
    assert [l.out_features for l in d._Discriminator(2).layers if isinstance(l,nn.Linear)]==[128,64,32,1]


def test_f3_deepred_replace_not_unverified_additive_semantics():
    x=torch.tensor([[10.,20.,30.]],requires_grad=True)
    replacement=torch.tensor([[3.,7.]],requires_grad=True)
    out=d._create_candidate(x,replacement,(2,0))
    torch.testing.assert_close(out,torch.tensor([[7.,20.,3.]]))
    out.sum().backward()
    torch.testing.assert_close(x.grad,torch.tensor([[0.,1.,0.]]))
    torch.testing.assert_close(replacement.grad,torch.ones_like(replacement))


def test_f3_deepred_primary_secondary_consistency():
    x=torch.tensor([[10.,20.,999.]],requires_grad=True)
    result=d._post_modify(x,('src2dst_bytes','dst2src_bytes','bidirectional_bytes'))
    torch.testing.assert_close(result,torch.tensor([[10.,20.,30.]]))
    result[0,2].backward();torch.testing.assert_close(x.grad,torch.tensor([[1.,1.,0.]]))
    with pytest.raises(ValueError): d._post_modify(x,('src2dst_bytes','stddev_bytes','bidirectional_bytes'))


def test_f3_deepred_discriminator_three_populations():
    net=nn.Linear(2,1,bias=False);net.weight.data[:]=torch.tensor([[.2,-.1]])
    class Flat(nn.Module):
        def __init__(self): super().__init__();self.net=net
        def forward(self,x): return self.net(x).flatten()
    model=Flat();opt=torch.optim.SGD(model.parameters(),lr=.1)
    good=torch.tensor([[1.,2.]]);bad=torch.tensor([[3.,1.]]);crafted=torch.tensor([[2.,4.]],requires_grad=True)
    loss=d._discriminator_step(model,opt,good,bad,crafted)
    expected=(F.softplus(torch.tensor(0.))+F.softplus(torch.tensor(-.5))+F.softplus(torch.tensor(0.)))/3
    assert loss==pytest.approx(expected.item()) and crafted.grad is None
    probability=1/(1+math.exp(-.5))
    gradient=torch.tensor([[(.5+3*(probability-1)-1)/3,(1+(probability-1)-2)/3]])
    torch.testing.assert_close(net.weight.grad,gradient)
    torch.testing.assert_close(net.weight,torch.tensor([[.2,-.1]])-.1*gradient)


def test_f3_deepred_optimizer_isolation_and_gradients():
    torch.manual_seed(5);g=d._Generator(4,1);disc=d._Discriminator(2)
    go=torch.optim.Adam(g.parameters(),lr=.001);do=torch.optim.Adam(disc.parameters(),lr=.001)
    bad=torch.tensor([[3.,5.],[4.,6.]])
    good=bad/2;mean=torch.zeros(2);std=torch.ones(2)
    before={k:v.clone() for k,v in g.state_dict().items()}
    g.eval()
    with torch.no_grad(): crafted=d._create_candidate(bad,g(torch.randn(2,4)),(0,))
    d._discriminator_step(disc,do,good,bad,crafted)
    for k,v in g.state_dict().items(): torch.testing.assert_close(v,before[k])
    frozen={k:v.clone() for k,v in disc.state_dict().items()}
    g.train()
    loss=d._generator_step(g,disc,go,bad,torch.randn(2,4),(0,),mean,std)
    assert math.isfinite(loss)
    for k,v in disc.state_dict().items(): torch.testing.assert_close(v,frozen[k])
    assert any(not torch.equal(v,before[k]) for k,v in g.state_dict().items())
    assert all(p.grad is None for p in disc.parameters())


def test_f3_deepred_generator_loss_independent_gradient_golden():
    class G(nn.Module):
        def __init__(self): super().__init__();self.value=nn.Parameter(torch.tensor(2.))
        def forward(self,noise): return self.value.expand(len(noise),1)
    class D(nn.Module):
        def forward(self,x): return 2*x[:,0]+.5*x[:,1]
    g=G();disc=D();optimizer=torch.optim.SGD(g.parameters(),lr=.1)
    loss=d._generator_step(g,disc,optimizer,torch.tensor([[10.,1.]]),
        torch.zeros(1,1),(0,),torch.zeros(2),torch.ones(2))
    assert loss==pytest.approx(math.log1p(math.exp(4.5)))
    assert g.value.item()==pytest.approx(2.-.2/(1+math.exp(-4.5)))


def test_f3_deepred_eight_coordinate_math_is_not_packet_mapping():
    original=torch.arange(1.,9.).reshape(1,8)
    replacement=torch.tensor([[100.,200.]])
    expected=original.clone();expected[0,0]=100.;expected[0,7]=200.
    torch.testing.assert_close(d._create_candidate(original,replacement,(0,7)),expected)
    with pytest.raises(ValueError): d.DeepRed(attack_features=['src2dst_packets'])


def test_f3_deepred_source_populations_do_not_swap_true_class_roles():
    # Known benign and known malicious source pools must remain distinct even
    # when the authorized surrogate makes a mistake. No target oracle exists.
    truth=np.array([0,1,0,1,2,0])
    oracle=np.array([0,1,1,0,2,0])
    np.testing.assert_array_equal(d._gan_population_mask(truth,oracle),
                                  [True,True,False,False,True,True])


def test_f3_deepred_fractional_baseline_measurement_fails_closed():
    class Constant(nn.Module):
        def forward(self,noise): return torch.tensor([[40.]])
    attack=d.DeepRed(latent_dim=4);attack._generator=Constant()
    attack._mean=torch.zeros(2);attack._std=torch.ones(2)
    with pytest.raises(ValueError): attack._delta(np.array([10.1,5.],dtype=np.float64),7)


@pytest.mark.parametrize('indices',[(0,0),(),(-1,),(2,)])
def test_f3_deepred_invalid_reassembly_subset(indices):
    with pytest.raises(ValueError):
        d._create_candidate(torch.ones(2,2),torch.ones(2,len(indices)),indices)


@pytest.mark.parametrize('features',[('src2dst_bytes',),('src2dst_max_ps',),('src2dst_bytes','src2dst_max_ps')])
def test_f3_deepred_single_pair_subset_policy(features):
    attack=d.DeepRed(attack_features=features)
    assert attack.attack_features==features


@pytest.mark.parametrize('features',[(),('src2dst_bytes',)*2,('dst2src_bytes',),('src2dst_packets',),('src2dst_min_ps',)])
def test_f3_deepred_unavailable_flow_protocol_features_fail_closed(features):
    with pytest.raises(ValueError): d.DeepRed(attack_features=features)


@pytest.mark.parametrize('target',[9.,float('nan'),700.])
def test_f3_deepred_replacement_action_rejects_invalid(target):
    class Constant(nn.Module):
        def forward(self,noise): return torch.tensor([[target]])
    attack=d.DeepRed(latent_dim=4);attack._generator=Constant()
    attack._mean=torch.zeros(2);attack._std=torch.ones(2)
    with pytest.raises(ValueError): attack._delta(np.array([10.,5.],dtype=np.float64),7)


def test_f3_deepred_replacement_action_uses_physical_truth():
    class Constant(nn.Module):
        def forward(self,noise): return torch.tensor([[40.2]])
    attack=d.DeepRed(latent_dim=4);attack._generator=Constant()
    attack._mean=torch.zeros(2);attack._std=torch.ones(2)
    truth=np.array([10.,5.],dtype=np.float64)
    np.testing.assert_array_equal(attack._delta(truth,7),[31.,0.])
    np.testing.assert_array_equal(truth,[10.,5.])


def test_f3_adapted_roles_do_not_imply_original_evasion_admission():
    from scripts.native_recipe_report import _method_publication_evidence, _paper_admitted
    for name in ('mirage','deepred'):
        evidence=_method_publication_evidence(name)
        assert evidence['source_fidelity_status']=='source_supported_nids_adaptation'
        assert evidence['publication_role']=='adapted_evasion'
        assert not _paper_admitted(evidence)
