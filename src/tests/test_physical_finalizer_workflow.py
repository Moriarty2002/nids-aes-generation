"""Registered synthetic finalizer ablations; no genuine efficacy claims."""
import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from core.provenance import _file_sha256, frozen_model_state_sha256, source_revision_sha256
from constraints.budget import check_final_budget
from models.wrapper import PyTorchModelWrapper
from runtime.experiment import ExperimentStore
from workflow.preflight import preflight_action
from workflow.train import train_attack_seed, train_nids_seed
from workflow.evaluate import evaluate_attack_seed
from test_learned_feature_method_workflow import native_pair, native_attack
from test_packet_optimization_workflow import native
from test_post_audit import trained_active_pair


@pytest.mark.parametrize('name',['fgsm','bim','pgd','nids_constrained_pointwise','tdtce'])
@pytest.mark.parametrize('cnn',[False,True])
def test_registered_finalizer_ablation_preserves_optimizer_and_costs(native_pair,monkeypatch,name,cnn):
    import workflow.evaluate as workflow
    cfg,directory=native_pair
    cfg=copy.deepcopy(cfg)
    if cnn:
        for role,seed in [('surrogates',11),('targets',7)]:
            fit=copy.deepcopy(cfg)
            fit['model']=dict(name='cnn',artifact_role=role,requires_flatten=False,params={},
                checkpoint=str(Path(cfg['experiment_dir'])/'checkpoints'/role/'cnn/none/seed{seed}/nids.pt'),
                training=dict(strategy='pytorch',defense_mode='none',epochs=1,batch_size=16,lr=.001,
                              early_stopping_patience=0))
            fit['output_dir']=str(directory/f'fit-cnn-{role}')
            train_nids_seed(config=fit,seed=seed,gpu='cpu')
            cfg['surrogate_model' if role=='surrogates' else 'model']=fit['model']
        cfg['surrogate_model']['enabled']=True
    cfg['attack']=native_attack(cfg,name)
    for key,value in dict(steps=3,init_queries=3,max_queries=15,binary_steps=3).items():
        if key in cfg['attack']:cfg['attack'][key]=value
    standard='auto' if name=='fgsm' else 'continuous' if name in ('bim','nids_constrained_pointwise') else 'lattice'
    cfg['attack']['physical_finalizer']=standard
    store=ExperimentStore(cfg['experiment_dir'],dataset='ciciomt2024')
    generator=None
    if name=='tdtce':
        cfg['output_dir']=str(directory/'generator-fit')
        train_attack_seed(config=cfg,seed=13,gpu='cpu')
        generator=store.generator_path(name,cfg['attack']['variant'],13)
    source_path=Path(cfg['surrogate_model']['checkpoint'].format(seed=11))
    target_path=Path(cfg['model']['checkpoint'].format(seed=7))
    source=torch.load(source_path,map_location='cpu',weights_only=False)
    source_state=source['model_state_sha256']
    before={str(p):_file_sha256(p) for p in (source_path,target_path,*([generator] if generator else []))}
    traces=[];trace=[]
    forward=PyTorchModelWrapper._forward
    def observe(self,x,valid_mask=None):
        if frozen_model_state_sha256(self)==source_state:
            array=x.detach().cpu().numpy() if isinstance(x,torch.Tensor) else np.asarray(x)
            mask=self._active_valid_mask if valid_mask is None else valid_mask
            mask=mask.detach().cpu().numpy() if isinstance(mask,torch.Tensor) else np.asarray(mask)
            trace.append(dict(input_sha256=hashlib.sha256(array.tobytes()).hexdigest(),
                              mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                              gradient=bool(torch.is_grad_enabled() and getattr(x,'requires_grad',False))))
        return forward(self,x,valid_mask=valid_mask)
    monkeypatch.setattr(PyTorchModelWrapper,'_forward',observe)
    physical=[]
    class Observed(workflow.EvaluationEngine):
        def run(self,x,y,**kwargs):
            sink=np.empty(tuple(x.shape),np.float64)
            kwargs['authoritative_physical_output']=sink
            result=super().run(x,y,**kwargs)
            clean=kwargs['clean_physical']
            reference=np.concatenate([clean(i,min(i+self.batch_size,len(x))) for i in range(0,len(x),self.batch_size)]) if callable(clean) else clean
            if self.attack.physical_finalizer=='hard_linf_budget_aware':
                assert check_final_budget(sink,reference,self.attack.feature_names,self.attack.final_budget_contract(),
                    self.attack_normalization.mean,self.attack_normalization.std).all()
            physical.append(hashlib.sha256(sink.tobytes()).hexdigest())
            return result
    monkeypatch.setattr(workflow,'EvaluationEngine',Observed)
    reports=[]
    for index,policy in enumerate((standard,'hard_linf_budget_aware','hard_linf_budget_aware')):
        cfg['attack']['physical_finalizer']=policy
        cfg['output_dir']=str(directory/f'evaluation-{index}-{policy}')
        if generator:preflight_action(store,cfg,'evaluate_attack',[13])
        trace.clear()
        evaluate_attack_seed(config=cfg,seed=13,gpu='cpu')
        traces.append(copy.deepcopy(trace))
        report=json.loads((Path(cfg['output_dir'])/'per_seed/evaluate_seed_13.json').read_text())
        reports.append(report)
        with np.load(Path(cfg['output_dir'])/'per_seed/matched_outcomes_seed13.npz') as values:
            eligible=(values['true_labels']!=0)&(values['clean_predictions']==values['true_labels'])
            assert report['metrics']['attack_eligible_sample_count']==int(eligible.sum())
        assert report['budget_stage_diagnostics']['attempted_count']==26
        assert report['protocol']['surrogate_checkpoint_sha256']!=report['protocol']['target_checkpoint_sha256']
    assert traces[0] and traces[0]==traces[1]==traces[2]
    assert physical[1]==physical[2]
    for metric in ('surrogate_generation_inference_records','surrogate_generation_gradient_forward_records'):
        assert len({report['metrics'][metric] for report in reports})==1
    assert reports[1]['budget_stage_diagnostics']['final_out_of_budget_count']==0
    assert before=={p:_file_sha256(Path(p)) for p in before}
    evidence=dict(method=name,cnn=cnn,source_revision_sha256=source_revision_sha256(),
        checkpoints=before,source_state_sha256=source_state,source_traces=traces,
        final_physical_sha256=physical,reports=reports,identical_optimizer_calls=True,
        deterministic_finalization=True,checkpoint_bytes_unchanged=True)
    destination=Path(os.environ.get('G2_P1_RECEIPTS_DIR',str(directory)))
    destination.mkdir(parents=True,exist_ok=True)
    (destination/f'lifecycle-{name}-{"cnn" if cnn else "mlp"}.json').write_text(json.dumps(evidence,indent=2)+'\n')


@pytest.mark.parametrize('role',['targets','surrogates'])
def test_shared_finalizer_does_not_require_current_code_revision(trained_active_pair,monkeypatch,role):
    import workflow.evaluate as workflow
    cfg,_,directory=trained_active_pair
    cfg=copy.deepcopy(cfg);cfg['attack']=native('fgsm');cfg['output_dir']=str(directory/'stale')
    load=workflow._load_checkpoint_metadata
    def older_revision(path):
        result=load(path)
        if role in Path(path).parts:result['source_revision_sha256']='0'*64
        return result
    from core.exceptions import ConfigurationError
    monkeypatch.setattr(workflow,'_load_checkpoint_metadata',older_revision)
    # This legacy synthetic fixture lacks authoritative PCAP source views.
    # Source-revision mismatch must no longer be the blocker, while source
    # attestation must *still* refuse the invalid fixture.
    with pytest.raises(ConfigurationError,match='registered source view unavailable'):
        evaluate_attack_seed(config=cfg,seed=4,gpu='cpu')
