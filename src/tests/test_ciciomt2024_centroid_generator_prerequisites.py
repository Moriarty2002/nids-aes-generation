"""Generator prerequisites must agree between planning, parent preflight and workers.

Uses only tiny temporary checkpoint bytes and the real ExperimentStore registry;
never reads a curated dataset, launches training or invokes a generator.
"""
from __future__ import annotations

from copy import deepcopy

import pytest

from core.exceptions import ConfigurationError
from runtime.experiment import ExperimentStore
from workflow.artifact_plan import plan_seed_artifacts
from workflow.preflight import preflight_action


def _split():
    return {
        'seed': 17, 'train_ids': ['t1', 't2'],
        'validation_ids': ['v1'], 'test_ids': ['s1', 's2'],
        'identity': {
            'source_sha256': 'x' * 64,
            'feature_names': ['PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL'],
            'transformation': {'flatten': True, 'sequence_length': 20},
        },
    }


def _publish_model(store, name, seed, role, state):
    checkpoint = store.model_path(name, 'none', seed, role=role)
    stage = store.new_staging_directory(checkpoint.parent)
    (stage / 'nids.pt').write_bytes(('model:' + state).encode('ascii'))
    (stage / 'split_manifest.json').write_text('{}', encoding='utf-8')
    (stage / 'training_provenance.json').write_text('{}', encoding='utf-8')
    store.publish_model(stage, checkpoint, _split(),
                        state_sha256=state, seed=seed, split_hash='test-split')


def _ready_pair(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    root = store.root
    config = {
        'experiment_dir': str(root),
        'dataset': {'name': 'ciciomt2024'},
        'model': {
            'name': 'mlp', 'training': {'defense_mode': 'none'},
            'checkpoint': str(root / 'checkpoints/targets/mlp/none/seed{seed}/nids.pt'),
            'params': {'hidden_dims': [10, 4]}, 'requires_flatten': True,
        },
        'surrogate_model': {
            'enabled': False, 'name': 'jmila_surrogate',
            'checkpoint': str(root / 'checkpoints/surrogates/jmila_surrogate/none/seed{seed}/nids.pt'),
            'params': {'hidden_dims': [9, 3]}, 'requires_flatten': True,
        },
        'attack': {
            'name': 'benign_centroid_drift', 'variant': 'v1',
            'epochs': 3,
            'checkpoint': str(root / 'checkpoints/generators/benign_centroid_drift/v1/seed{seed}.pt'),
        },
        'detector': {'enabled': False},
        'evaluation': {'attack_access': 'model_independent'},
        'seed_roles': {'split': 17, 'target': 20, 'surrogate': 21,
                       'attack': None, 'detector': None},
    }
    _publish_model(store, 'mlp', 20, None, 'target-independent-state')
    return store, config


def _plan(store, config):
    return plan_seed_artifacts(store, config, [31])


def _publish_generator(store, config):
    checkpoint = store.generator_path('benign_centroid_drift', 'v1', 31)
    with store.claim_generator(checkpoint):
        checkpoint.write_bytes(b'centroid-only-regression-checkpoint')
        store.publish_generator(checkpoint, seed=31, configuration=config['attack'])
    return checkpoint


def test_parent_preflight_fails_before_workers_when_centroid_generator_missing(tmp_path):
    store, config = _ready_pair(tmp_path)
    with pytest.raises(ConfigurationError, match='generator'):
        preflight_action(store, config, 'evaluate_attack', [31])
    assert not store.read()['artifacts'].get(
        store.record_key('generator', store.generator_path('benign_centroid_drift', 'v1', 31)))


def test_planner_schedules_missing_centroid_generator_instead_of_false_ready(tmp_path):
    store, config = _ready_pair(tmp_path)
    plan = _plan(store, config)
    assert plan['status'] == 'PREPARATION_REQUIRED'
    assert [(stage['role'], stage['action'], stage['seeds']) for stage in plan['stages']] == [
        ('generator', 'train_attack', [31]),
    ]
    generator = [row for row in plan['artifacts'] if row['kind'] == 'generator']
    assert len(generator) == 1 and generator[0]['status'] == 'MISSING'


def test_registered_centroid_generator_passes_both_prerequisite_checks(tmp_path):
    store, config = _ready_pair(tmp_path)
    _publish_generator(store, config)
    preflight_action(store, config, 'evaluate_attack', [31])
    plan = _plan(store, config)
    assert plan['status'] == 'REGISTERED_PREREQUISITES_VERIFIED'
    assert plan['stages'] == []
    generator = [row for row in plan['artifacts'] if row['kind'] == 'generator']
    assert len(generator) == 1 and generator[0]['status'] == 'EXISTS_VERIFIED'
    assert len(generator[0]['registered_sha256']) == 64


def test_centroid_generator_changed_configuration_fails_closed(tmp_path):
    store, config = _ready_pair(tmp_path)
    _publish_generator(store, config)
    modified = deepcopy(config)
    modified['attack']['epochs'] += 1
    with pytest.raises(ConfigurationError, match='configuration differs'):
        preflight_action(store, modified, 'evaluate_attack', [31])
    plan = _plan(store, modified)
    assert plan['status'] == 'HOLD' and plan['stages'] == []
    assert any('configuration differs' in str(reason) for reason in plan['blockers'])


def test_centroid_transfer_policy_rejected_without_generator_side_effects(tmp_path):
    store, cfg = _ready_pair(tmp_path)
    cfg['evaluation']['attack_access'] = 'transfer'
    cfg['surrogate_model']['enabled'] = True
    with pytest.raises(ConfigurationError, match='model_independent'):
        preflight_action(store, cfg, 'evaluate_attack', [31])
    plan = _plan(store, cfg)
    assert plan['status'] == 'HOLD' and not plan['stages']
    assert any('model-independent' in blocker for blocker in plan['blockers'])
    assert store.read()['artifacts'] and not any('generator' in key for key in store.read()['artifacts'])


def test_centroid_generator_fitting_preflight_requires_prepared_split(tmp_path):
    store, cfg = _ready_pair(tmp_path)
    with pytest.raises(ConfigurationError, match='split|prepared'):
        preflight_action(store, cfg, 'train_attack', [31])
