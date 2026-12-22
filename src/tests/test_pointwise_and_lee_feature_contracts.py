"""Failure-first source-method and hidden-feature topology checks."""
import numpy as np
import pytest
import torch
from models.wrapper import PyTorchModelWrapper
from models.architectures.cnn import CNN1DNIDS
from models.architectures.transformer import TransformerNIDS
from models.architectures.lstm import BiLSTMNIDS
from attacks.feature_space.nids_constrained_pointwise import NIDSConstrainedPointwiseAttack
from fixtures.ciciomt2024.numerical_source import tcp_applicability

NAMES=('PL','IAT','DIR','WIN','FLG','TTL')

def test_pointwise_uniform_feasible_iat_interval_not_only_epsilon_endpoints():
    source=np.tile(np.array([0.,0.,-1.,-1.,-1.,0.],dtype=np.float64),(1,20,1))
    source[0,0]=[200.,0.,0.,4000.,2.,64.]
    mask=np.zeros((1,20),dtype=bool); mask[0,0]=True
    class Decision:
        def __init__(self): self.seen=[]
        def predict(self,x):
            self.seen.extend(x.reshape(-1,20,6)[:,0,1].tolist())
            return np.ones(len(x),dtype=np.int64)
    oracle=Decision()
    attack=NIDSConstrainedPointwiseAttack(feature_names=NAMES,
        immutable_features=('PL','DIR','WIN','FLG','TTL'), epsilon=.4,
        init_queries=24,max_queries=30,target_label=0)
    attack.bind_model(oracle)
    result=attack.generate(source,np.ones(1,dtype=np.int64),seed=123,
        _source_applicable=tcp_applicability(mask), valid_mask=mask,normalization_mean=np.zeros(6,dtype=np.float32),
        normalization_std=np.ones(6,dtype=np.float32),_clean_authoritative_physical=source)
    assert len(oracle.seen)==int(result.queries[0])
    assert any(0.001 < v < .399 for v in oracle.seen), oracle.seen
    assert all(0 <= v <= .400001 for v in oracle.seen)
    assert np.array_equal(result.authoritative_physical.view('u8'), source.view('u8'))

@pytest.mark.held_workstream
@pytest.mark.parametrize('length',[0,1,20])
@pytest.mark.parametrize('family',['cnn','transformer','lstm'])
def test_lee_hidden_endpoints_are_executed_and_masked(family,length):
    torch.manual_seed(7)
    if family=='cnn': model=CNN1DNIDS(input_dim=120,num_classes=3,sequence_features=6,channels=(8,12),dropout=0.)
    elif family=='transformer': model=TransformerNIDS(input_dim=120,num_classes=3,sequence_features=6,d_model=16,heads=2,layers=2,dropout=0.)
    else: model=BiLSTMNIDS(input_dim=6,num_classes=3,hidden_dim=8,layers=2,dropout=0.)
    wrapper=PyTorchModelWrapper(model)
    valid=torch.zeros((2,20),dtype=torch.bool); valid[:,:length]=True
    x=torch.randn((2,20,6)); x[:,length:,:]=torch.randn_like(x[:,length:,:])*100
    a=wrapper.extract_intermediate_features(x,valid_mask=valid)
    assert len(a)>=2
    assert len(set(a))==len(a)
    assert all(t.shape[0]==2 and t.ndim==2 and t.isfinite().all() for t in a.values())
    x2=x.clone(); x2[:,length:,:]=torch.randn_like(x2[:,length:,:])*1000
    b=wrapper.extract_intermediate_features(x2,valid_mask=valid)
    assert tuple(a)==tuple(b)
    for key in a:
        torch.testing.assert_close(a[key],b[key],atol=1e-5,rtol=1e-5)

@pytest.mark.held_workstream
def test_lee_rejects_different_weights_even_with_same_architecture():
    from defenses.multilayer_mahalanobis import LeeMultilayerMahalanobis
    from torch import nn
    torch.manual_seed(30)
    trained=PyTorchModelWrapper(nn.Sequential(nn.Linear(3,8),nn.ReLU(),nn.Linear(8,5),nn.ReLU(),nn.Linear(5,2)))
    x=torch.randn(16,3)
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x,torch.arange(16)%2),batch_size=4)
    detector=LeeMultilayerMahalanobis().fit(loader,trained)
    torch.manual_seed(31)
    other=PyTorchModelWrapper(nn.Sequential(nn.Linear(3,8),nn.ReLU(),nn.Linear(8,5),nn.ReLU(),nn.Linear(5,2)))
    with pytest.raises(ValueError,match='target.*state|checkpoint|fingerprint'):
        detector.raw_layer_scores(x[:2],other)


@pytest.mark.held_workstream
def test_lee_rejects_caller_claimed_validation_membership_without_actual_ids():
    from defenses.multilayer_mahalanobis import LeeMultilayerMahalanobis
    from torch import nn
    torch.manual_seed(50)
    wrapped=PyTorchModelWrapper(nn.Sequential(nn.Linear(3,8),nn.ReLU(),nn.Linear(8,5),nn.ReLU(),nn.Linear(5,2)))
    x=torch.randn(20,3)
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x,torch.arange(20)%2),batch_size=5)
    d=LeeMultilayerMahalanobis().fit(loader,wrapped)
    adv=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x+2.,torch.arange(20)%2),batch_size=5)
    with pytest.raises((ValueError,RuntimeError),match='validat|registered|identity|membership|provenance receipt'):
        d.calibrate(loader,adv,wrapped,partition='validation',membership_sha256='0'*64)

def test_pointwise_permuted_names_integer_lattice_and_victim_packet():
    from core.dual_representation import encode_normalized32
    names=('TTL','DIR','WIN','FLG','PL','IAT')
    padding=np.array([0.,-1.,-1.,-1.,0.,0.],dtype=np.float64)
    source=np.tile(padding,(1,20,1))
    source[0,0]=[64.,0.,4000.,2.,200.,1e-210]
    source[0,1]=[64.,1.,4000.,2.,250.,2e-210]
    valid=np.zeros((1,20),dtype=bool); valid[0,:2]=True
    original=encode_normalized32(source,names,np.zeros(6,dtype=np.float32),
                                  np.ones(6,dtype=np.float32)*100.)
    class Spy:
        def __init__(self): self.queries=[]
        def predict(self,x):
            self.queries.extend(x.copy())
            return np.ones(len(x),dtype=np.int64)
    spy=Spy()
    attack=NIDSConstrainedPointwiseAttack(feature_names=names,
        immutable_features=('DIR','FLG','TTL'),epsilon=.3,init_queries=24,max_queries=25,
        target_label=0,clip_ranges={'PL':(0.,65535.),'IAT':(0.,1e12),'WIN':(0.,65535.)})
    attack.bind_model(spy)
    result=attack.generate(source,np.ones(1,dtype=int),seed=77,_source_applicable=tcp_applicability(valid), valid_mask=valid,
                           normalization_mean=np.zeros(6,dtype=np.float32),
                           normalization_std=np.ones(6,dtype=np.float32)*100.,
                           _clean_authoritative_physical=source)
    assert result.queries.tolist()==[len(spy.queries)]
    assert len(spy.queries)<=25
    for q in spy.queries:
        row=q.reshape(20,6)
        assert np.array_equal(row[1:].view('u4'),original[0,1:].view('u4'))
        assert abs(row[0,4]*100 - round(float(row[0,4]*100))) < 2e-5
        assert row[0,5]>=0
    assert np.array_equal(result.authoritative_physical.view('u8'),source.view('u8'))


@pytest.mark.held_workstream
def test_lee_endpoint_values_equal_independent_executed_forward_hooks():
    from torch.nn import functional as F
    torch.manual_seed(102)
    valid=torch.zeros((2,20),dtype=torch.bool); valid[0,:9]=True; valid[1,:1]=True
    x=torch.randn(2,20,6)
    cases=[
        ('cnn',CNN1DNIDS(input_dim=120,num_classes=3,sequence_features=6,channels=(8,12),dropout=0.)),
        ('transformer',TransformerNIDS(input_dim=120,num_classes=3,sequence_features=6,d_model=16,heads=2,layers=2,dropout=0.)),
        ('lstm',BiLSTMNIDS(input_dim=6,num_classes=3,hidden_dim=8,layers=2,dropout=0.))]
    for family,model in cases:
        wrapper=PyTorchModelWrapper(model)
        captured={}
        if family=='cnn':
            modules=[(f'blocks.{i}.2',block[2]) for i,block in enumerate(model.blocks)]
        elif family=='transformer':
            modules=[('projection',model.projection)]+[(f'transformer.layers.{i}',layer)
                 for i,layer in enumerate(model.transformer.layers)]
        else:
            modules=[('lstm',model.lstm)]
        handles=[]
        for name,module in modules:
            handles.append(module.register_forward_hook(
                lambda _mod,_inp,out,key=name: captured.__setitem__(key,out)))
        with torch.no_grad(): wrapper._forward(x,valid_mask=valid)
        for h in handles: h.remove()
        actual=wrapper.extract_intermediate_features(x,valid_mask=valid)
        if family=='lstm':
            hidden=captured['lstm'][1][0]
            for i in range(2):
                expected=torch.cat([hidden[i*2],hidden[i*2+1]],dim=-1)
                torch.testing.assert_close(actual[f'lstm.layer_{i}'],expected)
        else:
            for i,(name,module) in enumerate(modules):
                output=captured[name]
                if family=='cnn':
                    stage_mask=valid.clone()
                    for _ in range(i):
                        stage_mask=F.max_pool1d(stage_mask[:,None].float(),2).squeeze(1)>0
                    expected=(output*stage_mask[:,None]).sum(-1)/stage_mask.sum(1).clamp_min(1).unsqueeze(-1)
                else:
                    expected=(output*valid[:,:,None]).sum(1)/valid.sum(1).clamp_min(1).unsqueeze(-1)
                torch.testing.assert_close(actual[name],expected)
