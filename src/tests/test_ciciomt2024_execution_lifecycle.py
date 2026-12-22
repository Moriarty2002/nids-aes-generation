"""An initialized ordinary invocation must record an early failure, not results.

These synthetic tests exercise parent execution bookkeeping only. They neither
load the scientific corpus nor fit/publish a learned artifact.
"""
from __future__ import annotations

import json
from pathlib import Path

from omegaconf import OmegaConf
import pytest

from core.exceptions import ConfigurationError
from runtime.experiment import ExperimentStore


@pytest.fixture
def main_module(monkeypatch):
    # Import the real entrypoint once, retaining its registered Hydra resolvers.
    import main as module

    monkeypatch.setattr(module, 'discover_all', lambda: None)
    monkeypatch.setattr(module, 'resolve_device', lambda _gpu: None)
    return module


def _config(store: ExperimentStore, action: str, *, attack: str = 'tdtce'):
    return OmegaConf.create({
        'action': action, 'gpu': 'cpu', 'gpu_partitions': ['cpu'],
        'seeds': [1], 'parallel_workers': 1,
        'experiment_dir': str(store.root), 'output_dir': None,
        'dataset': {'name': 'ciciomt2024'},
        'model': {'name': 'mlp', 'training': {'defense_mode': 'none'},
                  'checkpoint': str(store.root / 'checkpoints/targets/mlp/none/seed{seed}/nids.pt')},
        'attack': {'name': attack, 'variant': 'v1', 'budget_mode': 'native',
                   'checkpoint': str(store.root / f'checkpoints/generators/{attack}/v1/seed{{seed}}.pt')},
        'evaluation': {'attack_access': 'model_independent', 'max_samples': None},
        'surrogate_model': {'enabled': False},
        'seed_roles': {'split': None, 'target': None, 'surrogate': None,
                       'attack': None, 'detector': None},
        'budget': {'name': 'research'},
    })


def _execution(store: ExperimentStore, expected_status: str) -> Path:
    entries = store.read()['executions']
    assert len(entries) == 1, 'Initialized execution must have one registry entry'
    entry = next(iter(entries.values()))
    assert entry['status'] == expected_status
    path = store.root / entry['path']
    assert (path / 'resolved_config.json').is_file()
    if expected_status == 'failed':
        assert 'output_sha256' not in entry
        assert not (path / 'summary.json').exists()
    return path


def _register_fake_target(store: ExperimentStore):
    """Publish a minimal but hash-verified target; never fit a classifier."""
    path = store.model_path('mlp', 'none', 1)
    staging = store.new_staging_directory(path.parent)
    (staging / 'nids.pt').write_bytes(b'synthetic target state')
    (staging / 'training_provenance.json').write_text('{}', encoding='utf-8')
    (staging / 'split_manifest.json').write_text('{}', encoding='utf-8')
    membership = {
        'seed': 1,
        'identity': {'source_sha256': 'ab' * 32,
                     'feature_names': ['PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL'],
                     'transformation': {'sequence_length': 20, 'flatten': False}},
        'train_ids': ['train-1'], 'validation_ids': ['val-1'], 'test_ids': ['test-1'],
    }
    store.publish_model(staging, path, membership, state_sha256='synthetic-state',
                        seed=1, split_hash='synthetic-source')


def test_missing_centroid_generator_preflight_records_failed_invocation(
        tmp_path, main_module, monkeypatch):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    _register_fake_target(store)
    cfg = _config(store, 'evaluate_attack', attack='benign_centroid_drift')
    monkeypatch.setattr(main_module, 'run_seed_jobs',
                        lambda **_kwargs: pytest.fail('A failing preflight dispatched workers'))
    with pytest.raises(ConfigurationError, match='Unregistered generator'):
        main_module._action(cfg)
    _execution(store, 'failed')
    assert not list((store.root / 'executions').glob('*/per_seed/*'))


def test_failed_parent_split_preparation_records_failed_invocation(
        tmp_path, main_module, monkeypatch):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store, 'train_nids')
    monkeypatch.setattr(main_module, 'prepare_split_seeds',
                        lambda *_args: (_ for _ in ()).throw(ConfigurationError('synthetic split HOLD')))
    monkeypatch.setattr(main_module, 'run_seed_jobs',
                        lambda **_kwargs: pytest.fail('A failed split preparation dispatched workers'))
    with pytest.raises(ConfigurationError, match='synthetic split HOLD'):
        main_module._action(cfg)
    _execution(store, 'failed')
    assert not store.read()['splits']
    assert not store.read()['artifacts']


def test_worker_failure_remains_fail_closed(tmp_path, main_module, monkeypatch):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store, 'train_attack')
    monkeypatch.setattr(main_module, 'preflight_action', lambda *_args: None)

    def fail_worker(**_kwargs):
        raise RuntimeError('synthetic worker failure')

    monkeypatch.setattr(main_module, 'run_seed_jobs', fail_worker)
    with pytest.raises(RuntimeError, match='synthetic worker failure'):
        main_module._action(cfg)
    _execution(store, 'failed')
    assert not store.read()['artifacts']


def test_successful_ordinary_action_is_recorded_once(tmp_path, main_module, monkeypatch):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store, 'train_attack')
    monkeypatch.setattr(main_module, 'preflight_action', lambda *_args: None)
    monkeypatch.setattr(main_module, 'run_seed_jobs',
                        lambda **_kwargs: [{'seed': 1, 'gpu': 'cpu', 'synthetic_metric': 0.5}])
    main_module._action(cfg)
    path = _execution(store, 'completed')
    entry = next(iter(store.read()['executions'].values()))
    assert entry['output_sha256']['summary.json']
    assert (path / 'summary.json').is_file()
    assert (path / 'seed_metrics.csv').is_file()
    assert store.read()['artifacts'] == {}


@pytest.mark.parametrize('fails', [False, True])
def test_prepare_splits_keeps_its_existing_execution_lifecycle(
        tmp_path, main_module, monkeypatch, fails):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store, 'prepare_splits')

    def prepare(*_args):
        if fails:
            raise ConfigurationError('synthetic prepare_splits HOLD')
        return {'prepared_seeds': [1]}

    monkeypatch.setattr(main_module, 'prepare_split_seeds', prepare)
    monkeypatch.setattr(main_module, 'run_seed_jobs',
                        lambda **_kwargs: pytest.fail('prepare_splits must not dispatch workers'))
    if fails:
        with pytest.raises(ConfigurationError, match='synthetic prepare_splits HOLD'):
            main_module._action(cfg)
    else:
        main_module._action(cfg)
    entries = store.read()['executions']
    assert len(entries) == 1
    entry = next(iter(entries.values()))
    assert entry['status'] == ('failed' if fails else 'completed')
    path = store.root / entry['path']
    assert (path / 'resolved_config.json').is_file()
    if not fails:
        assert json.loads((path / 'prepared_splits.json').read_text()) == {'prepared_seeds': [1]}


def test_parent_success_finalization_hash_error_records_failed(tmp_path, main_module, monkeypatch):
    import runtime.experiment as experiment_module
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store, 'train_attack')
    monkeypatch.setattr(main_module, 'preflight_action', lambda *_args: None)
    monkeypatch.setattr(main_module, 'run_seed_jobs', lambda **_kwargs: [{'seed': 1, 'metric': .5}])
    def fail_hash(_path):
        raise OSError('synthetic output hashing failure')
    monkeypatch.setattr(experiment_module, '_file_sha256', fail_hash)
    with pytest.raises(OSError, match='output hashing failure'):
        main_module._action(cfg)
    entry = next(iter(store.read()['executions'].values()))
    assert entry['status'] == 'failed'
    assert 'output_sha256' not in entry
    assert (store.root / entry['path'] / 'summary.json').is_file()


def test_prepare_splits_finalization_hash_error_records_failed(tmp_path, main_module, monkeypatch):
    import runtime.experiment as experiment_module
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _config(store, 'prepare_splits')
    monkeypatch.setattr(main_module, 'prepare_split_seeds', lambda *_args: {'prepared': True})
    monkeypatch.setattr(experiment_module, '_file_sha256',
                        lambda _path: (_ for _ in ()).throw(OSError('synthetic output hashing failure')))
    with pytest.raises(OSError, match='output hashing failure'):
        main_module._action(cfg)
    _execution(store, 'failed')
