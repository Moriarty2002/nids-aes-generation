"""Registered synthetic mode pairs and immutable generator reuse, never G2 efficacy."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from core.provenance import _file_sha256, source_revision_sha256
from core.registry import discover_all
from core.exceptions import ConfigurationError
from workflow.evaluate import evaluate_attack_seed
from workflow.train import train_attack_seed
from runtime.experiment import ExperimentStore
from workflow.preflight import preflight_action
from test_post_audit import trained_active_pair
from test_packet_optimization_workflow import native
from test_learned_feature_method_workflow import native_pair, native_attack
from test_fgsm_physical_projection import NAMES, RANGES
from test_lee_matched_v3 import registered_pairs, run_calibration


def export(name, value):
    destination=os.environ.get('G2_U1_RECEIPTS_DIR')
    if destination:
        path=Path(destination);path.mkdir(parents=True,exist_ok=True)
        (path/f'{name}.json').write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def evaluated(cfg, directory, name, modes=('native','unbounded')):
    records={};outcomes={};physical={}
    # A measurement seam retains actual final physical bytes without replacing
    # optimizer, gate, source/target fitting or checkpoint identity.
    import workflow.evaluate as workflow
    engine=workflow.EvaluationEngine
    class Observed(engine):
        def run(self,x,y,**kwargs):
            sink=np.empty(tuple(x.shape),np.float64)
            kwargs['authoritative_physical_output']=sink
            clean=kwargs['clean_physical']
            batches=[]
            for start in range(0,len(x),self.batch_size):
                stop=min(start+self.batch_size,len(x))
                batches.append(np.asarray(clean(start,stop) if callable(clean) else clean[start:stop]).copy())
            result=super().run(x,y,**kwargs)
            reference=np.concatenate(batches)
            physical[cfg['attack']['budget_mode']]=dict(
                clean_physical_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
                final_physical_sha256=hashlib.sha256(sink.tobytes()).hexdigest(),
                mask_sha256=hashlib.sha256(np.asarray(kwargs['valid_mask']).tobytes()).hexdigest(),
                physical_dtype=str(reference.dtype), shape=list(reference.shape),
                source_normalization=dict(mean=self.attack_normalization.mean.tolist(),std=self.attack_normalization.std.tolist()),
                target_normalization=dict(mean=self.target_normalization.mean.tolist(),std=self.target_normalization.std.tolist()))
            return result
    workflow.EvaluationEngine=Observed
    try:
        for mode in modes:
            cfg['attack']['budget_mode']=mode
            cfg['output_dir']=str(directory/f'{name}_{mode}')
            evaluate_attack_seed(config=cfg,seed=13 if 'seed_roles' in cfg else 4,gpu='cpu')
            seed=13 if 'seed_roles' in cfg else 4
            records[mode]=json.loads((Path(cfg['output_dir'])/f'per_seed/evaluate_seed_{seed}.json').read_text())
            with np.load(Path(cfg['output_dir'])/f'per_seed/matched_outcomes_seed{seed}.npz') as values:
                outcomes[mode]={k:values[k].copy() for k in values.files}
            result=records[mode]['metrics'];values=outcomes[mode]
            eligible=(values['true_labels']!=0)&(values['clean_predictions']==values['true_labels'])
            success=eligible&values['accepted_mask']&(values['constraint_gated_defended_predictions']==0)
            assert result['attack_eligible_sample_count']==int(eligible.sum())
            assert np.all(values['scored_mask']<=values['accepted_mask'])
            if eligible.any():assert result['asr']==pytest.approx(success.sum()/eligible.sum())
            assert records[mode]['protocol']['budget_mode_requested']==mode
            for key in ('l0','l1','l2','linf','physical_noop','source_encoded_noop'):
                assert len(values['normalized_perturbation_'+key])==len(values['true_labels'])
            assert records[mode]['normalized_perturbation_summary']['populations']['attempted']['count']==len(values['true_labels'])
    finally:
        workflow.EvaluationEngine=engine
    for key in ('sample_ids','true_labels','clean_predictions'):
        np.testing.assert_array_equal(outcomes['native'][key],outcomes['unbounded'][key])
    assert physical['native']['clean_physical_sha256']==physical['unbounded']['clean_physical_sha256']
    assert records['native']['protocol']['target_checkpoint_sha256']!=records['native']['protocol']['surrogate_checkpoint_sha256']
    export(name,dict(source_revision_sha256=source_revision_sha256(),config=cfg,
        physical=physical,reports=records,outcomes={m:{k:v.tolist() for k,v in values.items()} for m,values in outcomes.items()}))
    return records,outcomes,physical


@pytest.mark.parametrize('name',['fgsm','bim','pgd','cw','deepfool','jsma','nids_constrained_pointwise'])
def test_registered_synthetic_mode_pair(trained_active_pair,name):
    cfg,_,directory=trained_active_pair
    cfg=copy.deepcopy(cfg);cfg['dataset'].update(immutable_features=['DIR','FLG'],clip_ranges=RANGES)
    cfg['attack']=native(name)
    for key,value in dict(steps=2,max_steps=3,binary_search_steps=2,max_iterations=2,
                          init_queries=2,max_queries=6,binary_steps=2).items():
        if key in cfg['attack']:cfg['attack'][key]=value
    records,outcomes,physical=evaluated(cfg,directory,name)
    if name in ('cw','deepfool','jsma'):
        assert physical['native']['final_physical_sha256']==physical['unbounded']['final_physical_sha256']
        assert records['unbounded']['protocol']['budget_mode_effective']=='native_no_hard_lp_norm'
    else:
        assert records['native']['protocol']['final_hard_budget'] is not None
        assert records['unbounded']['protocol']['final_hard_budget'] is None


@pytest.mark.parametrize('name',['nids_gan','tdtce','a2pm'])
def test_registered_generator_native_fit_shared_bytes_and_strict_reload(native_pair,name):
    cfg,directory=native_pair
    cfg=copy.deepcopy(cfg);cfg['attack']=native_attack(cfg,name)
    cfg['attack']['budget_mode']='native'
    fit=train_attack_seed(config=cfg,seed=13,gpu='cpu')
    store=ExperimentStore(cfg['experiment_dir'],dataset='ciciomt2024')
    path=store.generator_path(name,cfg['attack']['variant'],13)
    before=_file_sha256(path)
    payload=torch.load(path,map_location='cpu',weights_only=False)
    records,outcomes,physical=evaluated(cfg,directory,name)
    assert before==_file_sha256(path)
    if name=='a2pm':
        assert physical['native']['final_physical_sha256']==physical['unbounded']['final_physical_sha256']
    elif name=='nids_gan':
        assert records['unbounded']['protocol']['budget_contract']['epsilon_role']=='retained_soft_l2_hinge'
        assert physical['native']['final_physical_sha256']==physical['unbounded']['final_physical_sha256']
        assert np.any(~outcomes['native']['accepted_mask'] & outcomes['unbounded']['accepted_mask'])
        assert records['native']['metrics']['final_hard_budget_failure_count']>0
        assert np.any(outcomes['unbounded']['normalized_perturbation_l2']>cfg['attack']['params']['epsilon'])
    else:
        assert physical['native']['final_physical_sha256']!=physical['unbounded']['final_physical_sha256']
        assert np.any(outcomes['unbounded']['accepted_mask'] &
                      (outcomes['unbounded']['normalized_perturbation_linf']>cfg['attack']['epsilon']))
    # Same actual registered artifact passes both evaluation views, but altered
    # scientific TRAIN settings do not. No migration or model refit occurs.
    preflight_action(store,cfg,'evaluate_attack',[13])
    wrong=copy.deepcopy(cfg)
    params=wrong['attack'].get('params',wrong['attack'])
    params['epsilon' if name!='a2pm' else 'max_iterations']=.123 if name!='a2pm' else 4
    with pytest.raises(ConfigurationError,match='configuration differs'):
        preflight_action(store,wrong,'evaluate_attack',[13])
    export(name+'-checkpoint',dict(source_revision_sha256=source_revision_sha256(),fit=fit,
        checkpoint_sha256=before,artifact_provenance=payload['artifact_provenance'],
        byte_identity_preserved=True,training_config=cfg['attack']))


def test_validation_before_dataset_or_model_entry(monkeypatch):
    import workflow.evaluate as workflow
    def forbidden(*args,**kwargs):raise AssertionError('dataset/model accessed')
    monkeypatch.setattr(workflow,'_instantiate_dataset',forbidden)
    monkeypatch.setattr(workflow,'_build_model',forbidden)
    for name in ('trades','deepred','mirage','tantra','problem_space_dummy','amd_gan','transformer_gan'):
        with pytest.raises(ValueError,match='unbounded'):
            evaluate_attack_seed(config={'attack':dict(name=name,budget_mode='unbounded')},seed=1,gpu='cpu')


@pytest.mark.parametrize('cnn_source',[False,True])
def test_registered_cnn_mlp_mode_pair_preserves_topology_and_costs(trained_active_pair,cnn_source):
    from workflow.train import train_nids_seed
    cfg,_,directory=trained_active_pair
    cfg=copy.deepcopy(cfg)
    cnn=copy.deepcopy(cfg)
    role='surrogates' if cnn_source else 'targets'
    cnn['model']=dict(name='cnn',requires_flatten=False,params={},
        artifact_role=role,
        checkpoint=str(directory/'experiment/checkpoints'/role/'cnn/none/seed{seed}/nids.pt'),
        training=dict(strategy='pytorch',defense_mode='none',epochs=1,batch_size=8,lr=.001,
                      early_stopping_patience=0))
    cnn['output_dir']=str(directory/'cnn_fit')
    train_nids_seed(config=cnn,seed=4,gpu='cpu')
    if cnn_source:cfg['surrogate_model']=dict(enabled=True,**cnn['model'])
    else:cfg['model']=cnn['model']
    cfg['dataset'].update(immutable_features=['DIR','FLG'],clip_ranges=RANGES)
    cfg['attack']=dict(native('pgd'),steps=2)
    records,_,_=evaluated(cfg,directory,'cnn_source' if cnn_source else 'cnn_target')
    for record in records.values():
        assert record['metrics']['surrogate_generation_gradient_forward_records']==16
        assert record['metrics']['surrogate_generation_inference_records']==9


def test_lee_private_producer_remains_native_with_unbounded_evaluation_config(registered_pairs,monkeypatch):
    from attacks.feature_space.fgsm import FGSMAttack
    cfg,_,_,_,directory=registered_pairs
    cfg['attack']=dict(name='pgd',budget_mode='unbounded',epsilon=.9,target_label=1)
    original=FGSMAttack.generate;observed=[]
    def generate(self,*args,**kwargs):
        observed.append((self.budget_mode,self.epsilon,'hard_linf_budget_aware_v1' if self.physical_finalizer == 'hard_linf_budget_aware' else None))
        return original(self,*args,**kwargs)
    monkeypatch.setattr(FGSMAttack,'generate',generate)
    run_calibration(registered_pairs)
    assert observed and set(observed)=={('native',.01,'hard_linf_budget_aware_v1')}
    receipt=json.loads((directory/'calibration/lee_calibration_receipt.json').read_text())
    export('lee-native-control',receipt)
