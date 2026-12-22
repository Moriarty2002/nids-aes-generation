"""Failure-first original-method release-gate regressions against source contracts."""
from __future__ import annotations

from pathlib import Path
import copy

import numpy as np
import pytest
import torch

from test_registered_model_and_source_contracts import trained_active_pair
from defenses.lee_contract import POLICIES


def test_cw_uses_declared_physical_box_transformed_forward_not_image_defaults():
    from attacks.feature_space.cw import _normalized_wire_bounds
    x = torch.tensor([[0.0, 0.0, -1., 0., 2., 64.]], dtype=torch.float32)
    editable = torch.tensor([[True, True, False, True, False, True]])
    names = ('PL','IAT','DIR','WIN','FLG','TTL')
    lower, upper = _normalized_wire_bounds(
        x, names, {'PL':(0.,1500.), 'IAT':(0.,1.e6), 'WIN':(0.,65535.), 'TTL':(0.,255.)},
        np.array([100.,0.,0.,200.,0.,60.],np.float32),
        np.array([10.,2.,1.,100.,1.,2.],np.float32),editable)
    assert float(lower[0,0]) == pytest.approx(-10.)
    assert float(upper[0,1]) == pytest.approx(500000.)
    assert torch.isfinite(lower[0,2]) and lower[0,2] < upper[0,2]  # masked dummy interval only
    assert float(upper[0,5]) == pytest.approx(97.5)
    assert _normalized_wire_bounds(x, names, {'IAT':(0.,1.e6)},
        np.zeros(6,np.float32), np.ones(6,np.float32),editable) is None


@pytest.mark.held_workstream
@pytest.mark.parametrize('preprocessing_magnitude', [0., .001])
def test_lee_calibrate_detector_action_publishes_registered_validation_bound_state(
        trained_active_pair, preprocessing_magnitude):
    from workflow.calibrate_detector import calibrate_detector_seed
    from runtime.experiment import ExperimentStore
    from workflow.evaluate import evaluate_attack_seed
    config, surrogate, directory = trained_active_pair
    cfg = copy.deepcopy(config)
    cfg['dataset']['immutable_features'] = ['DIR','FLG']
    cfg['dataset']['clip_ranges'] = {'PL':[0,1500],'IAT':[0,1e6],'WIN':[0,65535],'TTL':[0,255]}
    cfg['detector'] = {'name':'mahalanobis_multilayer_val_calibrated', 'enabled':True,
                       'params':{'covariance_ridge':.01,'score_batch_size':4,
                                 'preprocessing_magnitude':preprocessing_magnitude},
                       **POLICIES}
    cfg['output_dir'] = str(directory/'lee_calibration')
    done = calibrate_detector_seed(config=cfg, seed=4, gpu='cpu')
    assert done['lee_validation_sample_count'] > 0
    assert done['lee_calibration_accepted_count'] > 0
    store=ExperimentStore(directory/'experiment',dataset='ciciomt2024')
    path = store.detector_path(store.model_path('mlp','none',4))
    assert store.require('detector',path,seed=4)['validation_membership_sha256']
    state = torch.load(path,weights_only=False,map_location='cpu')
    assert state['state_dict']['calibration_coef'] is not None
    cfg['attack']={'name':'fgsm','epsilon':.01,'targeted':True,'target_label':0,
                  'immutable_features':['DIR','FLG'], 'clip_ranges':cfg['dataset']['clip_ranges'],
                  'physical_finalizer':'lattice'}
    cfg['output_dir'] = str(directory/'lee_evaluate')
    result=evaluate_attack_seed(config=cfg,seed=4,gpu='cpu')
    assert result['target_adversarial_scored_inference_records']==result['scored_sample_count']
    assert 'detection_auroc' in result
    if preprocessing_magnitude:
        assert result['target_detector_clean_gradient_forward_records'] > 0
        assert result['target_detector_adversarial_scored_gradient_forward_records'] >= 0


def test_lee_detector_preflight_requires_separate_registered_calibration(trained_active_pair):
    from runtime.experiment import ExperimentStore
    from workflow.preflight import preflight_action
    cfg,_,directory=trained_active_pair
    cfg=copy.deepcopy(cfg)
    cfg['detector']={'name':'mahalanobis_multilayer_val_calibrated','enabled':True,
                     **POLICIES,
                     'params':{'covariance_ridge':.01,'score_batch_size':4,'preprocessing_magnitude':0.}}
    cfg['dataset']['clip_ranges']={'PL':[0,1500],'IAT':[0,1e6],'WIN':[0,65535],'TTL':[0,255]}
    store=ExperimentStore(directory/'experiment',dataset='ciciomt2024')
    preflight_action(store,cfg,'calibrate_detector',[4])
    with pytest.raises(Exception,match='Unregistered detector'):
        preflight_action(store,cfg,'evaluate_attack',[4])


@pytest.mark.held_workstream
def test_amd_registered_distributional_action_uses_only_heldout_records_and_no_target_oracle(trained_active_pair, monkeypatch):
    from attacks.feature_space.amd_gan import AMDGANFeatureAttack
    from workflow.train import train_attack_seed
    from workflow.distribution_stress import distribution_stress_seed
    from runtime.experiment import ExperimentStore
    from workflow.preflight import preflight_action
    config, _, directory = trained_active_pair
    cfg = copy.deepcopy(config)
    generator = directory / 'experiment' / 'checkpoints' / 'generators' / 'amd_gan' / 'small_cpu' / 'seed{seed}.pt'
    cfg['attack'] = {
        'name': 'amd_gan', 'variant': 'small_cpu',
        'continuous_idx': [1], 'categorical_idx': [0,2,3,4,5],
        'latent_dim': 4, 'gumbel_tau': .7, 'max_categories': 100,
        'training_steps_large': 1, 'training_steps_small': 1, 'training_steps_nano': 1,
        'critic_steps_large': 1, 'critic_steps_small': 1, 'critic_steps_nano': 1,
        'xai_threshold': .0, 'xai_samples': 4, 'xai_trees': 2,
        'checkpoint': str(generator), 'immutable_features': ['DIR','FLG'],
        'clip_ranges': {'PL':[0,1500],'IAT':[0,1e6],'WIN':[0,65535],'TTL':[0,255]},
    }
    cfg['output_dir'] = str(directory/'amd_train')
    monkeypatch.setattr(AMDGANFeatureAttack, '_xai_correlation', lambda *args,**kwargs: .99)
    fitted = train_attack_seed(config=cfg, seed=4, gpu='cpu')
    assert fitted['amd_gan_accepted_classes'] >= 2
    cfg['distribution_stress']={'samples_per_class':4,'classifier_trees':5,'count_scale':1.,
        'populations':{'Scenario_A':{'benign':4,'attack':4},'Scenario_B':{'benign':2,'attack':8},
                       'Scenario_C':{'benign':2,'attack':8},'Scenario_D':{'benign':1,'attack':8}}}
    cfg['output_dir'] = str(directory/'amd_distribution')
    store=ExperimentStore(directory/'experiment',dataset='ciciomt2024')
    preflight_action(store,cfg,'evaluate_distribution_stress',[4])
    result=distribution_stress_seed(config=cfg,seed=4,gpu='cpu')
    assert 0<=result['amd_tstr_real_macro_f1']<=1
    assert result['amd_target_oracle_queries']==0
    report=(directory/'amd_distribution'/'per_seed'/'amd_distribution_seed4.json')
    import json
    evidence=json.loads(report.read_text())
    assert evidence['ordered_heldout_sample_ids']
    assert evidence['target_oracle_queries']==0
    assert evidence['heldout_real_packet_count']>0
    bad=copy.deepcopy(cfg)
    bad['attack']['training_steps_small']=2
    with pytest.raises(Exception,match='configuration differs'):
        preflight_action(store,bad,'evaluate_distribution_stress',[4])


@pytest.mark.held_workstream
@pytest.mark.parametrize('labels', [[0,0,0], [0,0,1]])
def test_deepred_refuses_insufficient_malicious_train_support(labels):
    from attacks.problem_space.deepred import _fit_gan
    with pytest.raises(ValueError, match='benign and >=2 malicious TRAIN'):
        _fit_gan(np.ones((3,2), dtype=np.float64), np.array(labels),
                 latent_dim=4, indices=(0,), epochs=1, batch_size=2,
                 learning_rate=.001, seed=4, device=torch.device('cpu'))


def test_cw_native_yaml_resolves_to_physical_feature_bounds():
    """The *active* C&W recipe must not silently use the old delta-only branch."""
    import yaml
    from omegaconf import OmegaConf
    from attacks.feature_space.cw import CWL2Attack
    yaml_path = Path(__file__).resolve().parents[1] / 'configs' / 'attack' / 'cw.yaml'
    fields = {'PL':[0,1500], 'IAT':[0,1000000], 'WIN':[0,65535], 'TTL':[0,255]}
    combined=OmegaConf.create({'dataset':{'immutable_features':['DIR','FLG'],
                                           'clip_ranges':fields},
                               'attack':yaml.safe_load(yaml_path.read_text())})
    resolved=OmegaConf.to_container(combined,resolve=True)['attack']
    assert resolved['clip_ranges']==fields
    # Test the actual class accepts the declared bounds in its scientific policy.
    attack=CWL2Attack(clip_ranges=resolved['clip_ranges'],
                      immutable_features=tuple(combined.dataset.immutable_features),
                      feature_names=('PL','IAT','DIR','WIN','FLG','TTL'))
    assert attack.clip_ranges['WIN'] == [0,65535]
