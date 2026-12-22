"""Deterministic, data-free artifact planning and immutable-registry regressions."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from core.exceptions import ConfigurationError
from runtime.experiment import ExperimentStore
from workflow.artifact_plan import plan_seed_artifacts


def _config(root: Path, *, attack='transformer_gan', detector=False):
    exp = str(root)
    return {
        'experiment_dir': exp, 'dataset': {'name': 'ciciomt2024'},
        'model': {'name': 'mlp', 'training': {'defense_mode': 'none'},
                  'checkpoint': f'{exp}/checkpoints/targets/mlp/none/seed{{seed}}/nids.pt',
                  'params': {'hidden_dims': [10, 4]}, 'requires_flatten': True},
        'surrogate_model': {'enabled': True, 'name': 'jmila_surrogate',
                            'params': {'hidden_dims': [9, 3]}, 'requires_flatten': True,
                            'checkpoint': f'{exp}/checkpoints/surrogates/jmila_surrogate/none/seed{{seed}}/nids.pt'},
        'attack': {'name': attack, 'variant': 'v1', 'epochs': 3,
                   'checkpoint': f'{exp}/checkpoints/generators/{attack}/v1/seed{{seed}}.pt'},
        'detector': {'enabled': detector, 'name': 'mahalanobis', 'checkpoint': None},
        'evaluation': {'attack_access': 'transfer'},
        'seed_roles': {'split': 17, 'target': 20, 'surrogate': 21,
                       'attack': None, 'detector': None},
        'seeds': [31, 32], 'parallel_workers': 2, 'action': 'evaluate_attack',
        'output_dir': None, 'gpu': 'cpu', 'gpu_partitions': ['cpu'],
        'budget': {'name': 'smoke'},
    }


def _surrogate_training(cfg):
    return {**deepcopy(cfg['surrogate_model']), 'training': {'defense_mode': 'none'}}


def _split(seed=17, *, test_ids=None):
    return {'seed': seed, 'train_ids': ['t1', 't2'], 'validation_ids': ['v1'],
            'test_ids': test_ids or ['s1', 's2'],
            'identity': {'source_sha256': 'x' * 64, 'feature_names':
                         ['PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL'],
                         'transformation': {'flatten': True, 'sequence_length': 20}}}


def _model(store, name, seed, *, state, role=None, split=None):
    path = store.model_path(name, 'none', seed, role=role)
    staging = store.new_staging_directory(path.parent)
    (staging / 'nids.pt').write_bytes(('model:' + state).encode())
    (staging / 'split_manifest.json').write_text('{}')
    (staging / 'training_provenance.json').write_text('{}')
    store.publish_model(staging, path, split or _split(), state_sha256=state,
                        seed=seed, split_hash='split-hash')
    return path


def _plan(store, cfg, seeds=(31, 32)):
    return plan_seed_artifacts(store, cfg, list(seeds),
                               surrogate_training_model=_surrogate_training(cfg))


def test_missing_dependencies_are_deduplicated_in_dependency_order(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store.root)
    plan = _plan(store, cfg)
    assert plan['status'] == 'PREPARATION_REQUIRED'
    assert [s['role'] for s in plan['stages']] == ['target', 'surrogate', 'generator']
    assert [s['seeds'] for s in plan['stages']] == [[20], [21], [31, 32]]
    assert [r['status'] for r in plan['artifacts']] == ['MISSING'] * 4
    assert plan['stages'][0]['config']['model']['name'] == 'mlp'
    assert plan['stages'][1]['config']['model']['name'] == 'jmila_surrogate'
    assert plan['stages'][1]['config']['detector']['enabled'] is False
    assert plan['stages'][2]['config']['action'] == 'train_attack'
    assert plan['stages'][2]['config']['seeds'] == [31, 32]
    assert plan['evaluation_was_run'] is False and plan['training_was_run'] is False
    assert store.read()['artifacts'] == {} and store.read()['executions'] == {}


def test_existing_registered_target_is_reused_and_not_retrained(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store.root, attack='pgd')
    _model(store, 'mlp', 20, state='target')
    plan = _plan(store, cfg)
    assert plan['status'] == 'PREPARATION_REQUIRED'
    assert [s['role'] for s in plan['stages']] == ['surrogate']
    target = next(row for row in plan['artifacts'] if row['path'].endswith('/targets/mlp/none/seed20/nids.pt'))
    assert target['status'] == 'EXISTS_VERIFIED'
    assert len(target['registered_sha256']) == 64
    _model(store, 'jmila_surrogate', 21, state='independent', role='surrogates')
    ready = _plan(store, cfg)
    assert ready['status'] == 'REGISTERED_PREREQUISITES_VERIFIED'
    assert ready['stages'] == []


def test_frozen_generator_seed_trained_once(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store.root)
    cfg['seed_roles']['attack'] = 35
    plan = _plan(store, cfg)
    assert plan['stages'][2]['seeds'] == [35]
    assert [r['attack'] for r in plan['seed_roles']] == [35, 35]


def test_incompatible_registered_bytes_are_a_hold_not_a_missing_artifact(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store.root)
    path = _model(store, 'mlp', 20, state='target')
    path.write_bytes(b'changed registered checkpoint')
    plan = _plan(store, cfg)
    assert plan['status'] == 'HOLD' and not plan['stages']
    assert any(r['status'] == 'INCOMPATIBLE' for r in plan['artifacts'])
    assert path.read_bytes() == b'changed registered checkpoint'


def test_unregistered_occupied_path_never_becomes_a_training_stage(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store.root)
    path = store.generator_path('transformer_gan', 'v1', 31)
    path.parent.mkdir(parents=True)
    path.write_bytes(b'unregistered')
    plan = _plan(store, cfg)
    assert plan['status'] == 'HOLD' and not plan['stages']
    assert 'Unregistered' in str(plan['blockers'])


def test_split_role_mismatch_blocks_before_training(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store.root)
    cfg['seed_roles']['split'] = None
    plan = _plan(store, cfg)
    assert plan['status'] == 'HOLD' and not plan['stages']
    assert any('split' in reason for reason in plan['blockers'])


def test_nonindependent_registered_states_are_rejected(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store.root, attack='pgd')
    _model(store, 'mlp', 20, state='copied')
    _model(store, 'jmila_surrogate', 21, state='copied', role='surrogates')
    plan = _plan(store, cfg)
    assert plan['status'] == 'HOLD'
    assert any('not independent' in reason for reason in plan['blockers'])


def test_generator_configuration_change_blocks_reuse(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store.root)
    path = store.generator_path('transformer_gan', 'v1', 31)
    with store.claim_generator(path):
        path.write_bytes(b'generator')
        store.publish_generator(path, seed=31, configuration=cfg['attack'])
    cfg['attack']['epochs'] = 9
    plan = _plan(store, cfg)
    assert plan['status'] == 'HOLD'
    assert any('configuration differs' in reason for reason in plan['blockers'])


def test_detector_is_integrated_with_new_target_and_blocks_existing_target(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store.root, attack='pgd', detector=True)
    plan = _plan(store, cfg)
    assert plan['status'] == 'PREPARATION_REQUIRED'
    assert plan['stages'][0]['config']['detector']['enabled'] is True
    _model(store, 'mlp', 20, state='target')
    blocked = _plan(store, cfg)
    assert blocked['status'] == 'HOLD'
    assert any('Detector missing on an existing target' in reason for reason in blocked['blockers'])


def test_exact_template_and_duplicate_seed_validation(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store.root)
    cfg['model']['checkpoint'] = '/elsewhere/seed{seed}/nids.pt'
    assert _plan(store, cfg)['status'] == 'HOLD'
    with pytest.raises(ConfigurationError, match='unique'):
        _plan(store, cfg, (31, 31))


def test_deferred_generator_training_is_never_scheduled(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store.root, attack='deepred')
    plan = _plan(store, cfg)
    assert plan['status'] == 'HOLD'
    assert not plan['stages']
    assert 'postponed' in str(plan['blockers'])


def test_missing_checkpoint_template_cannot_be_implicitly_repaired(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store.root)
    cfg['attack'].pop('checkpoint')
    plan = _plan(store, cfg)
    assert plan['status'] == 'HOLD' and not plan['stages']
    assert 'Missing generator.checkpoint' in str(plan['blockers'])


def test_outstanding_generator_claim_is_not_a_free_path(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store.root)
    path = store.generator_path('transformer_gan', 'v1', 31)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix('.pt.claim').write_text('pending')
    plan = _plan(store, cfg)
    assert plan['status'] == 'HOLD'
    assert 'writer claim' in str(plan['blockers'])


def test_stage_yaml_preserves_role_seeds_and_exact_model_template(tmp_path):
    from omegaconf import OmegaConf
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store.root)
    stages = _plan(store, cfg)['stages']
    for index, stage in enumerate(stages):
        path = tmp_path / f'stage_{index}.yaml'
        OmegaConf.save(OmegaConf.create(stage['config']), path, resolve=True)
        restored = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        assert restored['seeds'] == stage['seeds']
        assert restored['seed_roles'] == cfg['seed_roles']
        assert restored['experiment_dir'] == str(store.root)
        assert '{seed}' in restored['model']['checkpoint']
    assert stages[0]['config']['action'] == 'train_nids'
    assert stages[-1]['config']['action'] == 'train_attack'


def test_transfer_without_surrogate_is_structured_hold(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store.root, attack='fgsm')
    cfg.pop('surrogate_model')
    result = plan_seed_artifacts(store, cfg, [31], surrogate_training_model=None)
    assert result['status'] == 'HOLD' and result['stages'] == []
    assert any('surrogate' in blocker.lower() for blocker in result['blockers'])


def test_model_independent_fgsm_has_no_fitting_stages(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store.root, attack='fgsm')
    cfg['evaluation']['attack_access'] = 'model_independent'
    cfg['surrogate_model']['enabled'] = False
    result = plan_seed_artifacts(store, cfg, [31], surrogate_training_model=None)
    assert result['status'] == 'HOLD' and result['stages'] == []
    assert any('surrogate' in blocker.lower() or 'model_independent' in blocker.lower()
               for blocker in result['blockers'])


def test_valid_model_independent_centroid_can_plan(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store.root, attack='benign_centroid_drift')
    cfg['evaluation']['attack_access'] = 'model_independent'
    cfg['surrogate_model']['enabled'] = False
    cfg['seed_roles']['attack'] = 35
    result = plan_seed_artifacts(store, cfg, [31], surrogate_training_model=None)
    assert result['status'] == 'PREPARATION_REQUIRED', result['blockers']
    assert [stage['role'] for stage in result['stages']] == ['target', 'generator']
