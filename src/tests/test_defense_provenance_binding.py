"""Registered EAT surrogate and source-independent model compatibility; synthetic bytes only.

These regression checks do not read experiment data or score TEST identities.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.exceptions import ConfigurationError
from core.provenance import _file_sha256
from runtime.experiment import ExperimentStore


def _split() -> dict:
    return {
        'seed': 4, 'train_ids': ['train-1', 'train-2'],
        'validation_ids': ['validation-1'], 'test_ids': ['sealed-test-id'],
        'identity': {'feature_names': ['PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL']},
    }


def _staged_eat(store: ExperimentStore, *, split_hash: str = 'synthetic-split') -> tuple[Path, Path]:
    target = store.model_path('random_forest', 'empirical_at', 7)
    stage = store.new_staging_directory(target.parent)
    (stage / 'nids.pt').write_bytes(b'synthetic target model, no real checkpoint')
    (stage / 'training_provenance.json').write_text('{}')
    (stage / 'split_manifest.json').write_text('{}')
    checkpoint = stage / 'empirical_at_surrogate' / 'nids.pt'
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b'independent frozen surrogate, synthetic sentinel')
    (stage / 'empirical_at_provenance.json').write_text(json.dumps({
        'seed_roles': {'split': 4, 'target': 7, 'surrogate': 11, 'attack': 13},
        'split_manifest_sha256': split_hash,
        'training_sample_ids': ['train-1', 'train-2'],
        'validation_sample_ids': ['validation-1'],
        'selected_sample_ids': ['train-1'],
        'accepted_sample_ids': ['train-1'],
        'surrogate_checkpoint_sha256': _file_sha256(checkpoint),
    }))
    return stage, target


def test_source_revision_is_descriptive_not_model_compatibility(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    staged, target = _staged_eat(store)
    store.publish_model(staged, target, _split(), state_sha256='synthetic-state',
                        seed=7, split_hash='synthetic-split', defense_mode='empirical_at')
    original_target = store.require('model', target, seed=7)['sha256']
    manifest = store.read()
    manifest['source_revision_sha256'] = '0' * 64
    store.manifest_file.write_text(json.dumps(manifest))
    assert store.read()['source_revision_sha256'] == '0' * 64  # historical provenance retained
    assert store.require('model', target, seed=7)['sha256'] == original_target


def test_eat_surrogate_first_class_registry_and_postpublication_tamper(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    staged, target = _staged_eat(store)
    store.publish_model(staged, target, _split(), state_sha256='synthetic-state',
                        seed=7, split_hash='synthetic-split', defense_mode='empirical_at')
    parent = store.require('model', target, seed=7)
    inner = target.parent / 'empirical_at_surrogate' / 'nids.pt'
    entry = store.require('eat_surrogate', inner, seed=11)
    assert parent['eat_surrogate_path'] == store.relative(inner)
    assert entry['parent_model_path'] == store.relative(target)
    original = inner.read_bytes()
    inner.write_bytes(original + b'altered')
    with pytest.raises(ConfigurationError, match='bytes changed'):
        store.require('model', target, seed=7)
    inner.write_bytes(original)
    provenance = target.parent / 'empirical_at_provenance.json'
    provenance.write_text(provenance.read_text() + ' ')
    with pytest.raises(ConfigurationError, match='provenance changed'):
        store.require('model', target, seed=7)


@pytest.mark.parametrize('bad', ['checkpoint_missing', 'role_mismatch', 'not_train', 'sha_mismatch'])
def test_eat_bad_prepublication_receipt_fails_before_publication(tmp_path, bad):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    staged, target = _staged_eat(store)
    inner = staged / 'empirical_at_surrogate' / 'nids.pt'
    receipt_path = staged / 'empirical_at_provenance.json'
    receipt = json.loads(receipt_path.read_text())
    if bad == 'checkpoint_missing':
        inner.unlink()
    elif bad == 'role_mismatch':
        receipt['seed_roles']['target'] = 999
    elif bad == 'not_train':
        receipt['accepted_sample_ids'].append('sealed-test-id')
    else:
        receipt['surrogate_checkpoint_sha256'] = '0' * 64
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ConfigurationError):
        store.publish_model(staged, target, _split(), state_sha256='synthetic-state',
                            seed=7, split_hash='synthetic-split', defense_mode='empirical_at')
    assert not target.parent.exists(), 'No unregistered published model on EAT preflight failure'
    assert not store.read()['artifacts']


def test_eat_declaration_requires_nested_files(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    target = store.model_path('random_forest', 'empirical_at', 7)
    staged = store.new_staging_directory(target.parent)
    (staged / 'nids.pt').write_bytes(b'target')
    (staged / 'split_manifest.json').write_text('{}')
    with pytest.raises(ConfigurationError, match='independent surrogate'):
        store.publish_model(staged, target, _split(), state_sha256='synthetic-state',
                            seed=7, split_hash='synthetic-split', defense_mode='empirical_at')
    assert not target.parent.exists()
