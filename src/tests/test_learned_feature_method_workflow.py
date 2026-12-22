"""Learned feature-space native recipes through existing registries, independent fits and held-out scoring."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from core.registry import discover_all
from workflow.train import train_nids_seed, train_attack_seed
from workflow.evaluate import evaluate_attack_seed
from workflow.distribution_stress import distribution_stress_seed
from runtime.experiment import ExperimentStore
from workflow.preflight import preflight_action

NAMES=('PL','IAT','DIR','WIN','FLG','TTL')
ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def native_pair(tmp_path, request):
    from attacks.feature_space.amd_gan import ciciomt_scenarios
    from test_ciciomt2024_curated_source import make_training_miniature
    from workflow.split_artifacts import prepare_split_seeds

    discover_all()
    torch.set_num_threads(1)
    # Five well-supported classes exercise multiclass admission in every split.
    # The separately held AMD-GAN case retains its specific scenario labels.
    amd_case = getattr(getattr(request.node, 'callspec', None), 'params', {}).get('name') == 'amd_gan'
    classes = (tuple(ciciomt_scenarios()['Scenario_A']) if amd_case else
               ('benign', 'attack_a', 'attack_b', 'attack_c', 'attack_d'))
    rows_per_class = 40 if amd_case else 26
    for collection, options, _, _ in make_training_miniature(
            tmp_path / 'collection', classes, rows_per_class):
        experiment = tmp_path / 'experiment'
        store = ExperimentStore(experiment, dataset='ciciomt2024', create=True)

        def model(name, role):
            return dict(name=name, requires_flatten=True, params=dict(hidden_dims=[12, 8], dropout=0.),
                        checkpoint=str(experiment / 'checkpoints' / role / name / 'none' / 'seed{seed}' / 'nids.pt'),
                        training=dict(defense_mode='none', strategy='pytorch', epochs=1,
                                      batch_size=16, lr=.001, early_stopping_patience=0))

        cfg = dict(dataset=dict(name='ciciomt2024', params=dict(options,
                   collection_root=str(collection), split_seed=None, fields=list(NAMES))),
                   model=model('mlp', 'targets'), data_split=dict(test_fraction=.2, validation_fraction=.2),
                   experiment_dir=str(experiment), output_dir=str(tmp_path / 'target_fit'),
                   detector=dict(enabled=False), budget=dict(name='smoke'),
                   seed_roles=dict(split=5, target=7, surrogate=11, attack=13))
        source = copy.deepcopy(cfg)
        source['model'] = model('jmila_surrogate', 'surrogates')
        source['output_dir'] = str(tmp_path / 'source_fit')
        prepare_split_seeds(store, cfg, [7, 11])
        train_nids_seed(config=source, seed=11, gpu='cpu')
        train_nids_seed(config=cfg, seed=7, gpu='cpu')
        cfg['surrogate_model'] = {**source['model'], 'enabled': True}
        cfg['evaluation'] = dict(attack_access='transfer', strict_constraints=True,
                                 strict_multiclass=True, benign_label=0, batch_size=7)
        yield cfg, tmp_path


def native_attack(cfg,name):
    context=OmegaConf.create(dict(experiment_dir=cfg['experiment_dir'],dataset=dict(
        immutable_features=['DIR','FLG'],clip_ranges=dict(PL=[0,1500],IAT=[0,1e6],WIN=[0,65535],TTL=[0,255])),
        attack=OmegaConf.load(ROOT/f'configs/attack/{name}.yaml')))
    if name=='a2pm':
        context.attack.params.max_iterations=2
    if name=='nids_gan':
        for k,v in dict(hidden_dim=12,depth=1,epochs=1,batch_size=16,critic_steps=1).items():
            context.attack.params[k]=v
    if name=='tdtce':
        for k,v in dict(epochs=1,timesteps=2,hidden_dim=16,latent_dim=4,num_heads=2,batch_size=16).items():
            context.attack[k]=v
    if name=='amd_gan':
        for suffix in ('large','small','nano'):
            context.attack['training_steps_'+suffix]=1
            context.attack['critic_steps_'+suffix]=1
        context.attack.xai_samples=4
        context.attack.xai_trees=2
        context.attack.latent_dim=4
    if name=='transformer_gan':
        for k,v in dict(epochs=1,model_dim=8,num_heads=2,num_layers=1,noise_dim=4,batch_size=16).items():
            context.attack[k]=v
    return OmegaConf.to_container(context,resolve=True)['attack']


@pytest.mark.parametrize('name', ['a2pm', 'nids_gan', 'tdtce',
                                  pytest.param('amd_gan', marks=pytest.mark.held_workstream),
                                  'transformer_gan'])
def test_native_registered_fit_reload_heldout(native_pair,monkeypatch,name):
    from models.wrapper import PyTorchModelWrapper
    from attacks.feature_space.amd_gan import AMDGANFeatureAttack
    cfg,directory=native_pair
    cfg['attack']=native_attack(cfg,name)
    if name=='amd_gan':
        # Controlled checkpoint-admission seam only. Actual SHAP/XAI semantics
        # are covered separately; this is not empirical generative efficacy.
        monkeypatch.setattr(AMDGANFeatureAttack,'_xai_correlation',lambda *args:.99)
    calls=[]
    original=PyTorchModelWrapper.forward_differentiable
    def observe(self,x,valid_mask=None):
        assert valid_mask is not None and valid_mask.shape==(len(x),20)
        calls.append((len(x),torch.is_grad_enabled() and x.requires_grad))
        return original(self,x,valid_mask=valid_mask)
    monkeypatch.setattr(PyTorchModelWrapper,'forward_differentiable',observe)
    cfg['output_dir']=str(directory/f'{name}_fit')
    fit=train_attack_seed(config=cfg,seed=13,gpu='cpu')
    store=ExperimentStore(cfg['experiment_dir'],dataset='ciciomt2024')
    path=store.generator_path(name,cfg['attack']['variant'],13)
    store.require('generator',path,seed=13,configuration=cfg['attack'])
    payload=torch.load(path,map_location='cpu',weights_only=False)
    origin=payload['artifact_provenance']
    assert origin['source_role']=='surrogate_model' and origin['class_mapping']
    assert origin['training_ids_sha256'] and origin['split_manifest_sha256']
    if name in ('nids_gan','tdtce'):
        assert sum(n for n,gradient in calls if gradient)==fit['surrogate_training_gradient_forward_records']
        assert sum(n for n,gradient in calls if not gradient)==fit['surrogate_training_inference_records']
        assert sum(payload['surrogate_gradient_forward_costs'])==fit['surrogate_training_gradient_forward_records']
        assert sum(payload['surrogate_inference_costs'])==fit['surrogate_training_inference_records']
        assert len(payload['training_sample_ids'])==len(payload['surrogate_gradient_forward_costs'])
    elif name == 'transformer_gan':
        assert calls and not any(gradient for _, gradient in calls)
        assert sum(n for n, _ in calls) == fit['surrogate_training_inference_records']
        assert fit['surrogate_training_gradient_records'] == 0
    else:
        assert calls == []
    cfg['output_dir']=str(directory/f'{name}_evaluate')
    if name=='amd_gan':
        cfg['distribution_stress']=dict(samples_per_class=3,classifier_trees=5,count_scale=.001)
        preflight_action(store,cfg,'evaluate_distribution_stress',[13])
        result=distribution_stress_seed(config=cfg,seed=13,gpu='cpu')
        report=json.loads((Path(cfg['output_dir'])/'per_seed/amd_distribution_seed13.json').read_text())
        stress=report['population_stress']
        assert len(stress['class_mapping'])==13
        assert [v['packet_count'] for v in stress['stress_scenarios'].values()]==[13,55,85,61]
        assert set(stress['diagnostic_training_sample_ids']).isdisjoint(stress['diagnostic_test_sample_ids'])
        assert all(0<=v['macro_f1']<=1 for v in stress['stress_scenarios'].values())
        assert report['target_oracle_queries']==report['surrogate_oracle_queries']==0
        assert result['amd_target_oracle_queries']==0
    else:
        preflight_action(store,cfg,'evaluate_attack',[13])
        result=evaluate_attack_seed(config=cfg,seed=13,gpu='cpu')
        assert result['full_test_sample_count']==26
        assert result['target_adversarial_scored_inference_records']==result['scored_sample_count']
        assert result['scored_sample_count']+result['rejected_sample_count']==result['full_test_sample_count']
        if name in ('nids_gan','transformer_gan'):
            assert result['surrogate_generation_inference_records']==0
    bad=copy.deepcopy(cfg)
    bad['attack']['variant']+='-wrong'
    with pytest.raises(Exception):
        preflight_action(store,bad,'evaluate_distribution_stress' if name=='amd_gan' else 'evaluate_attack',[13])
