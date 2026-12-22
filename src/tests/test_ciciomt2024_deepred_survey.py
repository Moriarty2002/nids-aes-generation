"""Bounded source-only DeepRed survey and explicit native cohort safeguards."""

import json

import numpy as np
import pytest
import torch

from models.wrapper import PyTorchModelWrapper
from runtime.experiment import ExperimentStore
from test_ciciomt2024_curated_source import dataset_for, miniature
from workflow.native_support import spread_nonbenign_test_rows
from workflow.registered_deepred_smoke import run_registered_deepred_smoke
from workflow.registered_deepred_survey import (
    deepred_generator_inventory, survey_registered_deepred,
)
import workflow.registered_deepred_smoke as smoke
import workflow.registered_deepred_survey as survey

pytestmark = pytest.mark.held_workstream


def test_spread_fixed_nonbenign_test_ids_without_prediction_access():
    labels = np.asarray([0, 1, 0, 1, 1, 0, 1, 1, 0, 1], dtype=np.int64)
    actual, population = spread_nonbenign_test_rows(labels, tuple(range(10)), 3)
    assert population == 6
    assert actual == (1, 4, 9)
    assert spread_nonbenign_test_rows(labels, tuple(range(10)), 64)[1] == population
    assert spread_nonbenign_test_rows(labels, (0, 2, 5), 64) == ((), 0)
    with pytest.raises(ValueError, match='NATIVE_SURVEY_LIMIT_OUT_OF_RANGE'):
        spread_nonbenign_test_rows(labels, tuple(range(10)), 65)


def test_inventory_requires_an_explicit_registered_generator(tmp_path):
    store = ExperimentStore(tmp_path / 'registered', dataset='ciciomt2024', create=True)
    target = tmp_path / 'unrelated-target.pt'
    target.write_bytes(b'checkpoint-identity-only')
    unconfigured = deepred_generator_inventory(store, 1, None, target)
    assert unconfigured['entries'] == []
    assert unconfigured['status'] == 'HOLD_EXPLICIT_GENERATOR_CONFIG_REQUIRED'
    config = tmp_path / 'generator.yaml'
    config.write_text('attack:\n  name: deepred\n  variant: source_replacement_udp_adapted\n'
                      '  checkpoint: /tmp/unregistered-generator.pt\n')
    rejected = deepred_generator_inventory(store, 1, config, target)
    assert rejected['status'] == 'HOLD_INVALID_OR_UNREGISTERED_GENERATOR'
    assert 'configuration' not in rejected


def _tiny_checkpoint(tmp_path):
    checkpoint = tmp_path / 'mock-target.pt'
    torch.save({'seed_roles': {'split': 1}, 'input_shape': (20, 6),
                'model_state_sha256': 'c' * 64}, checkpoint)
    return checkpoint


def test_survey_uses_registered_test_and_records_entire_fixed_cohort(
    miniature, tmp_path, monkeypatch,
):
    dataset = dataset_for(miniature)
    store = ExperimentStore(tmp_path / 'experiment', dataset='ciciomt2024', create=True)
    checkpoint = _tiny_checkpoint(tmp_path)
    monkeypatch.setattr(survey, '_dataset_for_target', lambda *_args: dataset)
    monkeypatch.setattr(survey, '_qualified_target', lambda *_args: (None, None, {}))
    record = survey_registered_deepred(
        dataset_root=miniature[0], experiment_dir=store.root,
        target_checkpoint=checkpoint, scratch_dir=tmp_path / 'survey',
        survey_limit=5, native_limit=2)
    stored = json.loads((tmp_path / 'survey' / 'survey_receipt.json').read_text())
    assert stored == record
    assert record['status'] == 'PASS_WITH_SCOPE'
    assert record['scope'].endswith('NOT_ASR')
    assert len(record['rows']) == 5
    assert len(record['selected_native_rows']) == 2
    assert record['supported_count'] == 5
    assert record['registered_nonbenign_test_population'] >= 5
    assert record['generator']['status'] == 'HOLD_EXPLICIT_GENERATOR_CONFIG_REQUIRED'
    assert record['native_generations'] == 0
    assert record['attack_asr'] is None
    assert {row['native_outcome'] for row in record['rows']} == {
        'FIXED_FOR_SEPARATE_NATIVE_SMOKE', 'SURVEY_ONLY_NOT_ATTEMPTED'}
    assert all(row['label'] != 0 for row in record['rows'])
    assert all(row['row'] in dataset.partition_indices['test'] for row in record['rows'])
    assert all(not row['attempted'] for row in record['rows'])


def test_native_smoke_uses_explicit_registered_cohort_and_atomic_generator_hold(
    miniature, tmp_path, monkeypatch,
):
    dataset = dataset_for(miniature)
    store = ExperimentStore(tmp_path / 'experiment', dataset='ciciomt2024', create=True)
    checkpoint = _tiny_checkpoint(tmp_path)
    model = PyTorchModelWrapper(torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(120, 2)))
    stats = dataset.registered_normalization()
    from constraints.gatekeeper import UniversalConstraintGatekeeper
    monkeypatch.setattr(smoke, '_dataset_for_target', lambda *_args: dataset)
    monkeypatch.setattr(smoke, '_qualified_target', lambda *_args: (
        model, UniversalConstraintGatekeeper(normalization_mean=stats.mean,
                                              normalization_std=stats.std), {}))
    rows = tuple(int(i) for i in dataset.partition_indices['test'] if dataset._labels[int(i)] != 0)[:2]
    result = run_registered_deepred_smoke(
        dataset_root=miniature[0], experiment_dir=store.root,
        target_checkpoint=checkpoint, scratch_dir=tmp_path / 'native',
        source_count=2, source_rows=rows)
    assert result['selection'] == 'EXPLICIT_PREDECLARED_NONBENIGN_TEST_ROWS'
    assert result['fixed_source_rows'] == list(rows)
    assert [row['row'] for row in result['rows']] == list(rows)
    assert result['reason'] == 'REGISTERED_DEEPRED_GENERATOR_CONFIG_REQUIRED'
    assert result['native_generations'] == 0
    assert all(not row['attempted'] for row in result['rows'])


def test_explicit_native_cohort_cannot_substitute_train_or_benign(
    miniature, tmp_path, monkeypatch,
):
    dataset = dataset_for(miniature)
    store = ExperimentStore(tmp_path / 'experiment', dataset='ciciomt2024', create=True)
    checkpoint = _tiny_checkpoint(tmp_path)
    monkeypatch.setattr(smoke, '_dataset_for_target', lambda *_args: dataset)
    monkeypatch.setattr(smoke, '_qualified_target', lambda *_args: (None, None, {}))
    train = int(dataset.partition_indices['train'][0])
    with pytest.raises(ValueError, match='DEEPRED_EXPLICIT_COHORT_NOT_REGISTERED_TEST_NONBENIGN'):
        run_registered_deepred_smoke(
            dataset_root=miniature[0], experiment_dir=store.root,
            target_checkpoint=checkpoint, scratch_dir=tmp_path / 'train',
            source_count=1, source_rows=(train,))
    with pytest.raises(ValueError, match='DEEPRED_EXPLICIT_COHORT_INVALID'):
        run_registered_deepred_smoke(
            dataset_root=miniature[0], experiment_dir=store.root,
            target_checkpoint=checkpoint, scratch_dir=tmp_path / 'duplicate',
            source_count=2, source_rows=(1, 1))


def test_survey_rejects_research_scale_counts(tmp_path):
    with pytest.raises(ValueError, match='DEEPRED_SURVEY_BOUNDS'):
        survey_registered_deepred(
            dataset_root=tmp_path, experiment_dir=tmp_path,
            target_checkpoint=tmp_path / 'missing.pt',
            scratch_dir=tmp_path / 'out', survey_limit=65)
