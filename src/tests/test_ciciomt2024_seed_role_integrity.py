"""Fail-closed planner coverage for split, generator seed and access roles.

Uses an empty temporary registry: incompatible role plans must HOLD before
attempting to train or scoring any dataset/packet input.
"""
from __future__ import annotations

from copy import deepcopy

import pytest

from attacks.provenance import generator_artifact_provenance
from core.exceptions import ConfigurationError
from runtime.experiment import ExperimentStore
from workflow.artifact_plan import plan_seed_artifacts


def _cfg(store, attack='nids_gan', access='transfer'):
    exp = str(store.root)
    return {
        'experiment_dir': exp,
        'dataset': {'name': 'ciciomt2024'},
        'model': {'name': 'mlp', 'training': {'defense_mode': 'none'},
                  'checkpoint': f'{exp}/checkpoints/targets/mlp/none/seed{{seed}}/nids.pt'},
        'surrogate_model': {'enabled': access == 'transfer', 'name': 'jmila_surrogate',
                            'checkpoint': f'{exp}/checkpoints/surrogates/jmila_surrogate/none/seed{{seed}}/nids.pt'},
        'attack': {'name': attack, 'variant': 'v1',
                   'checkpoint': f'{exp}/checkpoints/generators/{attack}/v1/seed{{seed}}.pt'},
        'detector': {'enabled': False},
        'evaluation': {'attack_access': access},
        'seed_roles': {'split': 17, 'target': 20, 'surrogate': 21,
                       'attack': None, 'detector': None},
    }


def _plan(store, cfg, seeds=(31, 32)):
    surrogate = ({**deepcopy(cfg['surrogate_model']), 'training': {'defense_mode': 'none'}}
                 if cfg['evaluation']['attack_access'] == 'transfer' else None)
    return plan_seed_artifacts(store, cfg, list(seeds), surrogate_training_model=surrogate)


def test_frozen_target_split_must_match_each_evaluation_worker(tmp_path):
    store = ExperimentStore(tmp_path/'exp', dataset='ciciomt2024', create=True)
    cfg = _cfg(store, attack='pgd')
    cfg['seed_roles']['split'] = None
    cfg['seed_roles']['surrogate'] = 20
    plan = _plan(store, cfg)
    assert plan['status'] == 'HOLD' and not plan['stages']
    assert any('dataset split does not match target' in reason for reason in plan['blockers'])


def test_fixed_generator_seed_must_train_against_worker_surrogate(tmp_path):
    store = ExperimentStore(tmp_path/'exp', dataset='ciciomt2024', create=True)
    cfg = _cfg(store)
    cfg['seed_roles']['surrogate'] = None
    cfg['seed_roles']['attack'] = 35
    plan = _plan(store, cfg)
    assert plan['status'] == 'HOLD' and not plan['stages']
    assert any('different surrogate seed' in reason for reason in plan['blockers'])


def test_matching_frozen_transfer_roles_still_plan_training(tmp_path):
    store = ExperimentStore(tmp_path/'exp', dataset='ciciomt2024', create=True)
    cfg = _cfg(store)
    cfg['seed_roles']['attack'] = 35
    plan = _plan(store, cfg)
    assert plan['status'] == 'PREPARATION_REQUIRED'
    assert [(stage['role'], stage['seeds']) for stage in plan['stages']] == [
        ('target', [20]), ('surrogate', [21]), ('generator', [35])]


def test_model_independent_centroid_has_no_surrogate_training_stage(tmp_path):
    store = ExperimentStore(tmp_path/'exp', dataset='ciciomt2024', create=True)
    cfg = _cfg(store, attack='benign_centroid_drift', access='model_independent')
    cfg['seed_roles']['attack'] = 35
    plan = _plan(store, cfg)
    assert plan['status'] == 'PREPARATION_REQUIRED'
    assert [(stage['role'], stage['seeds']) for stage in plan['stages']] == [
        ('target', [20]), ('generator', [35])]
    assert not any(row['kind'] == 'model' and 'surrogates' in row['path'] for row in plan['artifacts'])


def test_centroid_generator_split_must_match_workers(tmp_path):
    store = ExperimentStore(tmp_path/'exp', dataset='ciciomt2024', create=True)
    cfg = _cfg(store, attack='benign_centroid_drift', access='model_independent')
    cfg['seed_roles']['target'] = None
    cfg['seed_roles']['split'] = None
    cfg['seed_roles']['attack'] = 35
    plan = _plan(store, cfg)
    assert plan['status'] == 'HOLD'
    assert any('centroid generator TRAIN split' in reason for reason in plan['blockers'])


def test_dataset_only_generator_provenance_binds_training_ids():
    manifest = {
        'seed': 17, 'train_ids': ['b0', 'b1'], 'validation_ids': ['v0'], 'test_ids': ['t0'],
        'identity': {'source_sha256': 'x' * 64, 'feature_names': ['PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL']},
    }
    args = dict(manifest=manifest, source_state_sha256='', source_role='dataset',
                attack_config={'name': 'benign_centroid_drift', 'params': {'strength': .2}},
                seed=35, input_shape=(20, 6),
                feature_names=['PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL'],
                class_mapping={'benign': 0, 'malicious': 1}, access_mode='model_independent')
    provenance = generator_artifact_provenance(**args)
    assert provenance['source_role'] == 'dataset'
    assert provenance['authorized_source_state_sha256'] is None
    assert provenance['authorized_source_checkpoint_sha256'] is None
    assert len(provenance['training_ids_sha256']) == 64
    with pytest.raises(ConfigurationError, match='contradict'):
        generator_artifact_provenance(**{**args, 'access_mode': 'transfer'})


def test_dataset_only_generator_rejects_classifier_byte_binding():
    manifest = {
        'train_ids': ['b0'], 'identity': {'source_sha256': 'x' * 64},
    }
    args = dict(manifest=manifest, source_state_sha256='x' * 64,
                source_checkpoint_sha256=None, source_role='dataset',
                attack_config={'name': 'benign_centroid_drift'}, seed=1,
                input_shape=(20, 6), feature_names=['PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL'],
                class_mapping={'benign': 0}, access_mode='model_independent')
    with pytest.raises(ConfigurationError, match='must not bind classifier'):
        generator_artifact_provenance(**args)


def test_tdtce_dataset_loader_uses_worker_split_and_source_layout(monkeypatch):
    from attacks.feature_space import tdtce

    class Constructor:
        def __init__(self, *, flatten=False):
            pass

    monkeypatch.setattr(tdtce.DATASETS, 'get', lambda name: Constructor)
    observed = []
    sentinel = object()

    def registered_factory(cfg, worker_seed):
        observed.append((cfg['dataset']['params']['flatten'],
                         cfg['dataset']['params']['split_seed'], worker_seed))
        return sentinel

    monkeypatch.setattr(tdtce, '_instantiate_dataset', registered_factory)
    cfg = {'dataset': {'name': 'ciciomt2024', 'params': {'split_seed': None}}}
    assert tdtce._instantiate_training_dataset(cfg, (120,), 35) is sentinel
    assert tdtce._instantiate_training_dataset(cfg, (20, 6), 36) is sentinel
    assert observed == [(True, None, 35), (False, None, 36)]
