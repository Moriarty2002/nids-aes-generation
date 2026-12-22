"""Planner must emit executable generator-fitting stages, never impossible commands.

These tests use only a temporary experiment registry and synthetic checkpoint
bytes. They do not read PCAPs, train models, or execute the planned stages.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from attacks.budget_mode import training_configuration, validate_configuration
from runtime.experiment import ExperimentStore
from workflow.artifact_plan import plan_seed_artifacts


def _config(store: ExperimentStore, *, method: str = 'tdtce') -> dict:
    exp = str(store.root)
    return {
        'experiment_dir': exp,
        'dataset': {'name': 'ciciomt2024'},
        'model': {'name': 'mlp', 'training': {'defense_mode': 'none'},
                  'checkpoint': f'{exp}/checkpoints/targets/mlp/none/seed{{seed}}/nids.pt'},
        'surrogate_model': {'enabled': True, 'name': 'jmila_surrogate',
                            'params': {'hidden_dims': [9, 3]}, 'requires_flatten': True,
                            'checkpoint': (f'{exp}/checkpoints/surrogates/jmila_surrogate/'
                                           'none/seed{seed}/nids.pt')},
        'attack': {'name': method, 'variant': 'v1', 'budget_mode': 'native',
                   'physical_finalizer': 'lattice',
                   'checkpoint': (f'{exp}/checkpoints/generators/{method}/v1/'
                                  'seed{seed}.pt')},
        'detector': {'enabled': False, 'name': 'mahalanobis', 'checkpoint': None},
        'evaluation': {'attack_access': 'transfer'},
        'seed_roles': {'split': 5, 'target': 5, 'surrogate': 5,
                       'attack': 9, 'detector': None},
        'action': 'evaluate_attack', 'seeds': [5], 'parallel_workers': 1,
        'output_dir': None,
    }


def _plan(store: ExperimentStore, cfg: dict) -> dict:
    surrogate_training_model = {**deepcopy(cfg['surrogate_model']),
                                'training': {'defense_mode': 'none'}}
    if cfg['evaluation']['attack_access'] == 'model_independent':
        surrogate_training_model = None
    return plan_seed_artifacts(store, cfg, [5],
                               surrogate_training_model=surrogate_training_model)


def _register_generator(store: ExperimentStore, cfg: dict) -> Path:
    attack = cfg['attack']
    path = store.generator_path(attack['name'], attack['variant'], 9)
    with store.claim_generator(path):
        path.write_bytes(b'isolated-registered-generator-9')
        store.publish_generator(path, seed=9, configuration=attack)
    return path


def test_missing_transfer_generator_cannot_fit_on_different_implicit_split(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store)
    cfg['seed_roles']['split'] = None
    plan = _plan(store, cfg)
    assert plan['status'] == 'HOLD'
    assert plan['stages'] == []
    assert any('generator TRAIN split' in message for message in plan['blockers'])
    assert cfg['seed_roles']['split'] is None


def test_explicit_common_split_allows_missing_transfer_generator_plan(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store)
    plan = _plan(store, cfg)
    assert plan['status'] == 'PREPARATION_REQUIRED'
    generator = next(stage for stage in plan['stages'] if stage['role'] == 'generator')
    assert generator['seeds'] == [9]
    assert generator['config']['seed_roles']['split'] == 5
    assert generator['config']['attack']['budget_mode'] == 'native'


def test_verified_transfer_generator_reuse_does_not_require_hypothetical_fit_split(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store)
    _register_generator(store, cfg)
    cfg['seed_roles']['split'] = None
    plan = _plan(store, cfg)
    assert plan['status'] == 'PREPARATION_REQUIRED'  # models still missing
    assert not any('generator TRAIN split' in message for message in plan['blockers'])
    assert not any(stage['role'] == 'generator' for stage in plan['stages'])
    assert any(row['kind'] == 'generator' and row['status'] == 'EXISTS_VERIFIED'
               for row in plan['artifacts'])


@pytest.mark.parametrize('method', ['tdtce', 'nids_gan', 'a2pm'])
def test_unbounded_evaluation_emits_only_native_reusable_fit(tmp_path, method):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store, method=method)
    cfg['attack']['budget_mode'] = 'unbounded'
    original_attack = deepcopy(cfg['attack'])
    plan = _plan(store, cfg)
    assert plan['status'] == 'PREPARATION_REQUIRED'
    stage = next(s for s in plan['stages'] if s['role'] == 'generator')
    assert stage['action'] == 'train_attack'
    assert stage['config']['attack']['budget_mode'] == 'native'
    validate_configuration(stage['config']['attack'], action='train_attack')
    assert training_configuration(stage['config']['attack']) == training_configuration(original_attack)
    assert cfg['attack'] == original_attack  # evaluation treatment is unchanged
    serialized = json.dumps(stage['config'], sort_keys=True, separators=(',', ':'),
                            allow_nan=False).encode('utf-8')
    assert stage['configuration_sha256'] == hashlib.sha256(serialized).hexdigest()
    assert stage['config']['attack']['checkpoint'] == original_attack['checkpoint']
    yaml_file = tmp_path / 'planned_native_fit.yaml'
    OmegaConf.save(OmegaConf.create(stage['config']), yaml_file, resolve=True)
    serialized_stage = OmegaConf.to_container(OmegaConf.load(yaml_file), resolve=True)
    assert serialized_stage['attack']['budget_mode'] == 'native'
    assert serialized_stage['attack']['checkpoint'] == original_attack['checkpoint']


def test_native_fitted_generator_is_verified_for_unbounded_evaluation(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store)
    _register_generator(store, cfg)
    cfg['attack']['budget_mode'] = 'unbounded'
    plan = _plan(store, cfg)
    assert plan['status'] == 'PREPARATION_REQUIRED'  # models still missing
    assert not any(s['role'] == 'generator' for s in plan['stages'])
    assert any(row['kind'] == 'generator' and row['status'] == 'EXISTS_VERIFIED'
               for row in plan['artifacts'])


def test_unbounded_nonreusable_generator_does_not_get_forbidden_fit(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store, method='transformer_gan')
    cfg['attack']['budget_mode'] = 'unbounded'
    plan = _plan(store, cfg)
    assert plan['status'] == 'HOLD'
    assert not plan['stages']
    assert any('native' in message.lower() and 'unbounded' in message.lower()
               for message in plan['blockers'])
