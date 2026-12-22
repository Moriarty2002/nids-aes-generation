"""Packet optimization native configuration -> registered synthetic held-out workflow acceptance."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from test_registered_model_and_source_contracts import trained_active_pair

NAMES=('PL','IAT','DIR','WIN','FLG','TTL')
RANGES={'PL':[0,1500],'IAT':[0,1e6],'WIN':[0,65535],'TTL':[0,255]}
METHODS=('fgsm','bim','pgd','cw','deepfool','jsma','nids_constrained_pointwise','trades')


def native(name):
    node=OmegaConf.create({'dataset':{'feature_names':list(NAMES),
        'immutable_features':['DIR','FLG'],'clip_ranges':RANGES},
        'attack':OmegaConf.load(Path(__file__).resolve().parents[1]/'configs'/'attack'/f'{name}.yaml')})
    return OmegaConf.to_container(node,resolve=True)['attack']


@pytest.mark.parametrize('name',METHODS)
def test_native_yaml_resolves_through_single_existing_factory(name):
    from core.registry import discover_all
    from runtime.factory import _instantiate_attack
    discover_all()
    config=native(name)
    cls,params=_instantiate_attack({'attack':config},NAMES,target_label=None if name=='trades' else 0)
    attack=cls(**params)
    assert attack.attack_name==name
    assert tuple(attack.feature_names)==NAMES
    assert tuple(attack.immutable_features)==('DIR','FLG')


@pytest.mark.parametrize('name',METHODS[:-1])
def test_registered_native_attack_synthetic_heldout_workflow(trained_active_pair,name,monkeypatch):
    from workflow.evaluate import evaluate_attack_seed
    config,_,directory=trained_active_pair
    cfg=copy.deepcopy(config)
    cfg['dataset']['immutable_features']=['DIR','FLG']
    cfg['dataset']['clip_ranges']=RANGES
    cfg['attack']=native(name)
    boxes=[]
    if name=='cw':
        from attacks.feature_space.cw import CWL2Attack
        original=CWL2Attack.generate
        def observed(self,x,y,**kwargs):
            out=original(self,x,y,**kwargs)
            boxes.append((out.metadata['optimization_variable'],out.metadata['box_bounds_source']))
            return out
        monkeypatch.setattr(CWL2Attack,'generate',observed)
    # Explicit smoke-only runtime reductions; mechanism and native factory stay.
    for key,value in {'steps':2,'max_steps':3,'binary_search_steps':2,
                      'max_iterations':2,'init_queries':2,'max_queries':6,'binary_steps':2}.items():
        if key in cfg['attack']: cfg['attack'][key]=value
    cfg['output_dir']=str(directory/name)
    result=evaluate_attack_seed(config=cfg,seed=4,gpu='cpu')
    if name=='cw':
        assert boxes and set(boxes)=={('tanh_box','declared_physical_wire_ranges_forward_normalized')}
    assert result['full_test_sample_count']==8
    assert result['target_adversarial_scored_inference_records']==result['scored_sample_count']
    assert result['surrogate_generation_inference_records']>0
    if name=='nids_constrained_pointwise': assert result['surrogate_generation_gradient_forward_records']==0
    else: assert result['surrogate_generation_gradient_forward_records']>0
    report=json.loads((directory/name/'per_seed'/'evaluate_seed_4.json').read_text())
    protocol=report['protocol']
    for key in ('target_checkpoint_sha256','surrogate_checkpoint_sha256',
                'manifest_sha256','selected_test_ids_sha256','class_mapping_sha256'):
        assert protocol[key]
    assert protocol['target_checkpoint_sha256']!=protocol['surrogate_checkpoint_sha256']
    with np.load(directory/name/'per_seed'/'matched_outcomes_seed4.npz') as outcomes:
        eligible=(outcomes['true_labels']!=0)&(outcomes['clean_predictions']==outcomes['true_labels'])
        success=eligible&outcomes['accepted_mask']&(outcomes['constraint_gated_defended_predictions']==0)
        assert result['attack_eligible_sample_count']==int(eligible.sum())
        assert np.all(outcomes['scored_mask']<=outcomes['accepted_mask'])
        if eligible.any(): assert result['asr']==pytest.approx(success.sum()/eligible.sum())


@pytest.mark.held_workstream
def test_registered_trades_empirical_augmentation_stays_defense_only(trained_active_pair,monkeypatch):
    from attacks.feature_space.trades import TRADESAttack
    from scripts.native_recipe_report import _method_publication_evidence,_paper_admitted
    from workflow.train import train_nids_seed
    config,_,directory=trained_active_pair
    cfg=copy.deepcopy(config)
    generated=[]
    original=TRADESAttack.generate
    def observed(self,x,y,**kwargs):
        assert kwargs['valid_mask'] is not None
        assert kwargs['_clean_authoritative_physical'].dtype==np.float64
        out=original(self,x,y,**kwargs)
        generated.append(len(x))
        return out
    monkeypatch.setattr(TRADESAttack,'generate',observed)
    cfg['model']={'name':'random_forest','requires_flatten':True,
        'params':{'n_estimators':4,'n_jobs':1},
        'checkpoint':str(directory/'experiment'/'checkpoints'/'targets'/'random_forest'/'empirical_at'/'seed{seed}'/'nids.pt'),
        'training':{'strategy':'sklearn','defense_mode':'empirical_at','empirical_at':{
            'surrogate':{'name':'jmila_surrogate','requires_flatten':True,
                'params':{'hidden_dims':[8,4],'dropout':0.},
                'training':{'epochs':1,'batch_size':8,'lr':.001,'defense_mode':'none'}},
            # The existing empirical_at training recipe enables the lattice;
            # its standalone inner-optimization YAML intentionally does not.
            'attack':dict(native('trades'),steps=2,physical_finalizer='lattice'),
            'augmentation':{'ratio':.5,'batch_size':4,'filter_realizable':True}}}}
    cfg['output_dir']=str(directory/'trades_augmentation')
    result=train_nids_seed(config=cfg,seed=4,gpu='cpu')
    assert generated and sum(generated)>0
    assert Path(cfg['model']['checkpoint'].format(seed=4)).is_file()
    evidence=_method_publication_evidence('trades')
    assert evidence['publication_role']=='defense_only' and not _paper_admitted(evidence)


def test_pointwise_shipped_hydra_route_uses_factory_dataset_schema():
    """The shipped route must resolve without a fixture-only dataset key."""
    from hydra import compose, initialize_config_dir
    from core.registry import discover_all
    from runtime.factory import _instantiate_attack

    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(version_base='1.3', config_dir=str(root/'configs')):
        config = compose(config_name='config', overrides=['attack=nids_constrained_pointwise'])
        attack_config = OmegaConf.to_container(config.attack, resolve=True)
        names = tuple(config.dataset.params.fields)
    discover_all()
    cls, params = _instantiate_attack({'attack': attack_config}, names, target_label=0)
    attack = cls(**params)
    assert tuple(attack.feature_names) == names
    assert tuple(attack.immutable_features) == ('DIR', 'FLG')
    assert attack.attack_name == 'nids_constrained_pointwise'


@pytest.mark.parametrize('model,training,strategy', [
    ('mlp', None, 'pytorch'), ('cnn', None, 'pytorch'),
    ('lstm', None, 'pytorch'), ('transformer', None, 'pytorch'),
    ('jmila_surrogate', None, 'pytorch'), ('random_forest', None, 'sklearn'),
    ('rf', None, 'sklearn'), ('mlp', 'trades_at', 'pytorch'),
    ('cnn', 'trades_at', 'pytorch'), ('lstm', 'trades_at', 'pytorch'),
    ('transformer', 'trades_at', 'pytorch'), ('rf', 'sklearn', 'sklearn'),
    ('random_forest', 'empirical_at', 'sklearn'),
])
def test_shipped_model_training_defaults_and_explicit_defense_routes(model, training, strategy):
    """Actual Hydra routes must select one family-compatible training recipe."""
    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[1]
    overrides = ['model=' + model]
    if training is not None:
        overrides.append('model/training=' + training)
    with initialize_config_dir(version_base='1.3', config_dir=str(root/'configs')):
        config = compose(config_name='config', overrides=overrides)
        actual = OmegaConf.to_container(config.model.training, resolve=True)
    assert actual['strategy'] == strategy
    recipe = training or ('sklearn' if strategy == 'sklearn' else 'default')
    expected = OmegaConf.to_container(OmegaConf.load(root/'configs/model/training'/f'{recipe}.yaml'), resolve=True)
    def assert_declared_values(observed, declared):
        for key, value in declared.items():
            if key == 'defaults':
                continue
            if isinstance(value, dict):
                assert_declared_values(observed[key], value)
            else:
                assert observed[key] == value
    assert_declared_values(actual, expected)
