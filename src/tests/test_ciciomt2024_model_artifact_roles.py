"""Explicit checkpoint roles across parent and evaluation worker.

All artifacts are synthetic and local to pytest's temporary directories. No
scientific dataset, target classifier, model training, or real experiment is used.
"""
from __future__ import annotations

import json

import pytest

from runtime.experiment import ExperimentStore
from test_ciciomt2024_execution_lifecycle import main_module, _config as _main_config


def test_parent_can_complete_explicit_cnn_surrogate(
        tmp_path, main_module, monkeypatch):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _main_config(store, 'train_nids')
    cfg.model.name = 'cnn'
    cfg.model.artifact_role = 'surrogates'
    cfg.model.checkpoint = str(store.model_path('cnn', 'none', 1, role='surrogates'))
    monkeypatch.setattr(main_module, 'prepare_split_seeds', lambda *_args: None)
    seen_curves = []
    monkeypatch.setattr(main_module.ExperimentReporter, 'plot_multi_seed_curves',
                        lambda _reporter, paths: seen_curves.extend(paths))

    def fake_worker(**_kwargs):
        final = store.model_path('cnn', 'none', 1, role='surrogates')
        staging = store.new_staging_directory(final.parent)
        (staging / 'nids.pt').write_bytes(b'synthetic cnn model')
        (staging / 'training_provenance.json').write_text(
            json.dumps({'classes': ['Benign', 'Attack']}))
        (staging / 'split_manifest.json').write_text('{}')
        (staging / 'training_curve.csv').write_text('epoch,loss\n1,0.2\n')
        membership = {'seed': 1, 'identity': {'source_sha256': 'x' * 64},
                      'train_ids': ['t'], 'validation_ids': ['v'], 'test_ids': ['s']}
        store.publish_model(staging, final, membership, state_sha256='different-surrogate',
                            seed=1, split_hash='synthetic-split')
        return [{'seed': 1, 'gpu': 'cpu', 'training_loss': .2}]

    monkeypatch.setattr(main_module, 'run_seed_jobs', fake_worker)
    main_module._action(cfg)
    records = list(store.read()['executions'].values())
    assert len(records) == 1 and records[0]['status'] == 'completed'
    assert len(seen_curves) == 1
    assert 'checkpoints/surrogates/cnn/none/seed1' in str(seen_curves[0])


def test_evaluation_target_lookup_honors_explicit_role(tmp_path, monkeypatch):
    """The worker must read the explicit registered model role before scoring."""
    from types import SimpleNamespace

    import numpy as np
    from core.registry import discover_all
    from workflow import evaluate as workflow

    discover_all()
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _main_config(store, 'evaluate_attack', attack='fgsm')
    cfg.model.name = 'cnn'
    cfg.model.artifact_role = 'surrogates'
    target = store.model_path('cnn', 'none', 1, role='surrogates')
    cfg.model.checkpoint = str(target)
    staging = store.new_staging_directory(target.parent)
    (staging / 'nids.pt').write_bytes(b'synthetic role-specific evaluation checkpoint')
    (staging / 'training_provenance.json').write_text('{}')
    (staging / 'split_manifest.json').write_text('{}')
    membership = {'seed': 1, 'identity': {'source_sha256': 'x' * 64},
                  'train_ids': ['t'], 'validation_ids': ['v'], 'test_ids': ['s']}
    store.publish_model(staging, target, membership, state_sha256='separate-evaluation-target',
                        seed=1, split_hash='synthetic-split')
    dataset = SimpleNamespace(raw_arrays=lambda: (np.zeros((1, 20, 6), dtype=np.float64),
                                                   np.array([0], dtype=np.int64)),
                              class_mapping={'benign': 0})
    monkeypatch.setattr(workflow, '_instantiate_dataset', lambda *_args: dataset)

    class TargetMetadataRequested(Exception):
        pass

    def read_metadata(path):
        assert path == target
        raise TargetMetadataRequested

    monkeypatch.setattr(workflow, '_load_checkpoint_metadata', read_metadata)
    with pytest.raises(TargetMetadataRequested):
        workflow.evaluate_attack_seed(config=cfg, seed=1, gpu='cpu')


def test_parent_evaluation_resolves_explicit_target_role(tmp_path, main_module, monkeypatch):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _main_config(store, 'evaluate_attack', attack='fgsm')
    cfg.model.name = 'cnn'
    cfg.model.artifact_role = 'surrogates'
    cfg.model.checkpoint = str(store.model_path('cnn', 'none', 1, role='surrogates'))
    target = store.model_path('cnn', 'none', 1, role='surrogates')
    staging = store.new_staging_directory(target.parent)
    (staging / 'nids.pt').write_bytes(b'synthetic role-specific evaluation checkpoint')
    (staging / 'training_provenance.json').write_text(
        json.dumps({'classes': ['Benign', 'Attack']}))
    (staging / 'split_manifest.json').write_text('{}')
    membership = {'seed': 1, 'identity': {'source_sha256': 'x' * 64},
                  'train_ids': ['t'], 'validation_ids': ['v'], 'test_ids': ['s']}
    store.publish_model(staging, target, membership, state_sha256='separate-evaluation-target',
                        seed=1, split_hash='synthetic-split')
    monkeypatch.setattr(main_module, 'preflight_action', lambda *_args: None)
    monkeypatch.setattr(main_module, 'run_seed_jobs',
                        lambda **_kwargs: [{'seed': 1, 'gpu': 'cpu', 'asr': 0.0}])
    main_module._action(cfg)
    executions = list(store.read()['executions'].values())
    assert len(executions) == 1 and executions[0]['status'] == 'completed'
    assert (store.root / executions[0]['path'] / 'summary.json').is_file()
