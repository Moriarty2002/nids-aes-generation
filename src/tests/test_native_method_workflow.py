"""Registered synthetic TRAIN fit/reload; measurement seams do not certify raw IO."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from attacks.problem_space import mirage as m, deepred as d
from core.exceptions import ConfigurationError
from attacks.provenance import authorized_attack_training_indices
from core.registry import discover_all
from data.ciciomt2024 import SequenceParquetDataset
from models.wrapper import PyTorchModelWrapper
from runtime.experiment import ExperimentStore
from workflow.train import train_nids_seed, train_attack_seed
from test_native_method_fidelity import block

pytestmark = pytest.mark.held_workstream

NAMES=('PL','IAT','DIR','WIN','FLG','TTL')


@pytest.fixture
def registered_pair(tmp_path,monkeypatch):
    discover_all();torch.set_num_threads(1)
    rows={'Index':[],'LABEL':[],'FEAT_PAD':[],**{name:[] for name in NAMES}}
    for i in range(48):
        label=i%2
        rows['Index'].append(str(i));rows['LABEL'].append('benign' if label==0 else 'attack')
        rows['FEAT_PAD'].append(0)
        for name in NAMES:
            rows[name].append([dict(PL=100.+700*label+t,IAT=(t+1)*1e-210,
                DIR=float(t==19),WIN=2048.,FLG=2.,TTL=64.)[name] for t in range(20)])
    frame=pd.DataFrame(rows);path=tmp_path/'controlled.parquet'
    path.write_bytes(b'F3 controlled canonical fixture; no corpus')
    monkeypatch.setattr(pd,'read_parquet',lambda path:frame.copy())
    experiment=tmp_path/'experiment'
    def model(name,role,epochs):
        return dict(name=name,requires_flatten=True,params=dict(hidden_dims=[12,8],dropout=0.),
            checkpoint=str(experiment/'checkpoints'/role/name/'none'/'seed{seed}'/'nids.pt'),
            training=dict(strategy='pytorch',defense_mode='none',epochs=epochs,batch_size=8,
                          lr=.01,early_stopping_patience=0))
    cfg=dict(dataset=dict(name='ciciomt2024',params=dict(path=str(path),fields=list(NAMES),
        label_column='LABEL',id_column='Index',benign_string='benign',max_length=20,strict_feat_pad=True,flatten=True)),
        model=model('mlp','targets',1),data_split=dict(test_fraction=.2,validation_fraction=.25),
        seed_roles=dict(split=5,target=7,surrogate=11,attack=13),experiment_dir=str(experiment),
        output_dir=str(tmp_path/'target_fit'),detector=dict(enabled=False),budget=dict(name='smoke'))
    source=copy.deepcopy(cfg);source['model']=model('jmila_surrogate','surrogates',15)
    source['output_dir']=str(tmp_path/'source_fit')
    train_nids_seed(config=source,seed=11,gpu='cpu');train_nids_seed(config=cfg,seed=7,gpu='cpu')
    cfg['surrogate_model']={**source['model'],'enabled':True}
    return cfg,tmp_path


@pytest.mark.parametrize('method',['mirage','deepred'])
def test_registered_provenance_surrogate_isolation_reload(registered_pair,monkeypatch,method):
    cfg,directory=registered_pair
    original_init=SequenceParquetDataset.__init__
    measurements={}
    def with_memory(self,*args,flatten=False,**kw):
        original_init(self,*args,flatten=flatten,**kw)
        if method=='mirage':
            self.raw_traffic=[block(times=tuple(float(t) for t in range(19)),
                                   sizes=(3+(int(i)%2),)*19) for i in self.sample_ids]
        else:
            # Inert typed tokens and supplied vectors exercise the existing
            # measurement boundary. They contain no PCAP bytes or real flows.
            self.raw_traffic=[d.PcapFlow(b'',()) for i in self.sample_ids]
            for token,i in zip(self.raw_traffic,self.sample_ids):
                measurements[id(token)]=np.array([100.+int(i),40.+int(i)%2],dtype=np.float64)
    monkeypatch.setattr(SequenceParquetDataset,'__init__',with_memory)
    def measurement(token,attacker): return measurements[id(token)],None,[]
    monkeypatch.setattr(d,'_measure',measurement)
    def forbidden(*args,**kw): raise AssertionError('Raw IO is outside F3 acceptance')
    for name in ('_read_pcap','_write_pcap','_mutate'): monkeypatch.setattr(d,name,forbidden)
    import runtime.checkpoints as io
    load=io._load_checkpoint;loaded=[]
    def observed_load(wrapper,path,**kw):
        assert '/surrogates/' in str(path)
        loaded.append(str(path));return load(wrapper,path,**kw)
    monkeypatch.setattr(io,'_load_checkpoint',observed_load)
    predict=PyTorchModelWrapper.predict;calls=[]
    def observed_predict(self,x,valid_mask=None):
        assert x.dtype==np.float32 and valid_mask is not None and valid_mask.shape==(len(x),20)
        calls.append(len(x));return predict(self,x,valid_mask=valid_mask)
    monkeypatch.setattr(PyTorchModelWrapper,'predict',observed_predict)
    reward_calls=[]
    original_reward=m._reward
    def observed_reward(simulator,*args,**kw):
        assert not any(p.requires_grad for p in simulator.parameters())
        reward_calls.append(1)
        return original_reward(simulator,*args,**kw)
    monkeypatch.setattr(m,'_reward',observed_reward)
    checkpoint=directory/'experiment'/'checkpoints'/'generators'/method/'controlled'/'seed{seed}.pt'
    if method=='mirage':
        cfg['attack']=dict(name=method,variant='controlled',params=dict(checkpoint=str(checkpoint),
            min_payload=1,max_payload=8,length_actions=[4],time_factors=[.5,2.],max_history=4,time_scale=1.),
            training=dict(max_train_flows=48,simulator_epochs=1,batch_size=8,episodes_per_class=2,
                          replay_capacity=16,dqn_batch_size=2,target_sync_episodes=1))
    else:
        cfg['attack']=dict(name=method,variant='controlled',checkpoint=str(checkpoint),
            attacker_ip='10.0.0.1',latent_dim=4,batch_size=4,gan_epochs=1,
            attack_features=['src2dst_bytes'],max_delta_bytes=120)
    cfg['output_dir']=str(directory/(method+'_fit'))
    metrics=train_attack_seed(config=cfg,seed=13,gpu='cpu')
    store=ExperimentStore(cfg['experiment_dir'],dataset='ciciomt2024')
    path=store.generator_path(method,'controlled',13)
    store.require('generator',path,seed=13,configuration=cfg['attack'])
    payload=torch.load(path,map_location='cpu',weights_only=True)
    provenance=payload['artifact_provenance']
    assert provenance['source_role']=='surrogate_model' and provenance['seed']==13
    assert provenance['authorized_source_state_sha256'] and provenance['authorized_source_checkpoint_sha256']
    assert payload['seed_roles']==cfg['seed_roles']
    dataset=SequenceParquetDataset(**cfg['dataset']['params'])
    indices=authorized_attack_training_indices(dataset,dataset.raw_arrays()[1],cfg,13,role='surrogate_model')
    expected_ids={str(dataset.sample_ids[i]) for i in indices}
    assert set(payload['training_sample_ids'])==expected_ids
    assert len(set(payload['training_sample_ids']))==len(expected_ids)
    assert sum(calls)==sum(payload['surrogate_inference_costs'])==metrics['surrogate_training_inference_records']
    assert metrics['surrogate_training_gradient_forward_records']==sum(payload['surrogate_gradient_forward_costs'])==0
    assert loaded and all('/surrogates/' in p for p in loaded)
    assert payload['format_version']==(2 if method=='mirage' else 3)
    params=dict(cfg['attack'].get('params',cfg['attack']))
    for key in ('name','variant'): params.pop(key,None)
    attack=(m.MirageProblemSpaceAttack if method=='mirage' else d.DeepRed)(**params)
    attack.expected_provenance=provenance
    attack._load(13)
    if method=='mirage':
        assert sum(payload['simulator_reward_inference_costs'])==len(reward_calls)==72
        assert metrics['mirage_simulator_reward_inference_records']==72
        assert payload['simulator_labels']==[0,1] and set(attack._networks)=={0,1}
        assert any(not torch.equal(payload['q_networks']['0'][key],payload['q_networks']['1'][key])
                   for key in payload['q_networks']['0'])
        # Generation reads only the pinned class Q policy, never a classifier.
        result=attack.generate_raw([block()],np.array([1]),seed=13,valid_mask=np.arange(20)[None,:]<4)
        assert result.queries.tolist()==[0] and result.intrinsic_feasible_mask.tolist()==[True]
        before=attack._loaded_path;attack._load(999);assert attack._loaded_path==before
    else:
        assert payload['proposal_semantics']=='noise_only_positive_replacement_v3'
        assert 'surrogate' not in payload
        assert set(payload['gan_training_sample_ids']).issubset(expected_ids)
        assert len(payload['gan_training_sample_ids'])==metrics['deepred_gan_training_samples']
        attack._load(999);assert attack._loaded_seed==13
    changes=[('seed',99),('surrogate_inference_costs',[0]*len(expected_ids))]
    if method=='mirage':
        changes += [('simulator_labels',[0]),('q_networks',{'0':payload['q_networks']['0']})]
    else:
        changes += [('proposal_semantics','additive'),('std',[float('nan'),1.])]
    for key,value in changes:
        altered=copy.deepcopy(payload);altered[key]=value;torch.save(altered,path)
        fresh=(m.MirageProblemSpaceAttack if method=='mirage' else d.DeepRed)(**params)
        fresh.expected_provenance=provenance
        with pytest.raises(ValueError): fresh._load(13)
    corrupt=copy.deepcopy(payload)
    corrupt['artifact_provenance']['training_ids_sha256']='0'*64
    torch.save(corrupt,path)
    other=(m.MirageProblemSpaceAttack if method=='mirage' else d.DeepRed)(**params)
    other.expected_provenance=provenance
    with pytest.raises(ConfigurationError): other._load(13)
    # Source schema changes also require retraining, never compatibility loading.
    corrupt=copy.deepcopy(payload);corrupt['format_version']=0;torch.save(corrupt,path)
    with pytest.raises(ValueError): other._load(13)
