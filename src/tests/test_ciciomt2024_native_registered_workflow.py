"""Ordinary native workflow qualification without permitting attack ASR."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from attacks.problem_space import tantra
from constraints.gatekeeper import UniversalConstraintGatekeeper
from models.wrapper import PyTorchModelWrapper
from test_ciciomt2024_curated_source import dataset_for, miniature
from workflow import evaluate as ordinary
from workflow import native_execution as native

pytestmark = pytest.mark.held_workstream


def _config(root, output, attack='deepred', mode='udp_physical_diagnostic', rows=None):
    return {
        'dataset': {'name': 'ciciomt2024', 'params': {'collection_root': str(root)}},
        'model': {'name': 'mlp', 'checkpoint': str(root.parent / 'mock-target.pt')},
        'attack': {'name': attack, 'params': {}},
        'experiment_dir': str(root.parent / 'fake-experiment'),
        'output_dir': str(output),
        'budget': {'name': 'smoke'},
        'evaluation': {'native_mode': mode, 'native_test_rows': list(rows or ()),
                       'strict_constraints': True, 'benign_label': 0},
    }


def _stubs(monkeypatch, dataset, store_root):
    class MockStore:
        def __init__(self, path, *, dataset):
            self.root = store_root

        def read(self):
            return {'experiment_id': store_root.name}
    monkeypatch.setattr(native, 'ExperimentStore', MockStore)
    monkeypatch.setattr(native, '_dataset_for_target', lambda *args: dataset)
    monkeypatch.setattr(native, '_file_sha256', lambda *args: 'f' * 64)
    shape = (120,) if dataset.flatten else (20, 6)
    monkeypatch.setattr(native, '_load_checkpoint_metadata', lambda *args: {
        'seed_roles': {'split': 1}, 'input_shape': shape,
        'model_state_sha256': 'd' * 64,
        'model_params': {'input_shape': list(shape)},
        'class_mapping': dataset.class_mapping,
    })
    stats = dataset.registered_normalization()
    model = PyTorchModelWrapper(torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(120, 2)))
    gate = UniversalConstraintGatekeeper(strict=True, normalization_mean=stats.mean,
                                         normalization_std=stats.std)
    manifest = {
        'seed': 1,
        'identity': {'source_sha256': 'fixture-source',
                     'transformation': {'sequence_policy': 'first_20_real_packets'}},
        'test_ids': [dataset.sample_ids[int(i)] for i in dataset.partition_indices['test']],
        'split_policy': {'version': 'audited_class_coverage_v1'},
    }
    monkeypatch.setattr(native, '_qualified_target', lambda *args: (model, gate, manifest))


@pytest.mark.parametrize('flatten', (False, True))
def test_ordinary_entry_reads_changed_pcap_and_writes_aligned_reports(miniature, monkeypatch,
                                                                       tmp_path, flatten):
    with dataset_for(miniature, flatten=flatten) as dataset:
        row = next(int(i) for i in dataset.partition_indices['test']
                   if int(dataset._labels[i]) != 0 and i != 0)
        output = tmp_path / 'new-native-run'
        cfg = _config(miniature[0], output, rows=(row,))
        _stubs(monkeypatch, dataset, tmp_path / 'registered-experiment')
        metrics = ordinary.evaluate_attack_seed(config=cfg, seed=1, gpu='cpu')
        assert metrics['native_selected'] == 1
        assert metrics['native_attempted'] == metrics['native_scored'] == 1
        ledger = json.loads((output / 'per_seed/native_outcomes_seed1.json').read_text())
        assert ledger['status'] == 'DIAGNOSTIC_COMPLETED'
        assert ledger['metrics']['asr'] is None
        assert ledger['rows'][0]['candidate_sha256']
        assert ledger['rows'][0]['changed_raw']
        common = json.loads((output / 'per_seed/evaluate_seed_1.json').read_text())
        assert common['protocol']['evaluation_population'] == 'selected_registered_test_nonbenign'
        assert common['protocol']['selected_test_count'] == 1
        assert common['protocol']['selected_test_rows'] == [row]
        assert common['protocol']['selected_test_ids_sha256'] != common['protocol']['registered_full_test_ids_sha256']
        assert common['native_outcomes_file'] == 'native_outcomes_seed1.json'
        assert common['metrics']['asr'] is None
        with np.load(output / 'per_seed/matched_outcomes_seed1.npz') as data:
            assert data['scored_mask'].tolist() == [True]
            assert data['sample_ids'][0] == dataset.sample_ids[row]
        assert len(list((output / 'native_scratch').glob('*.pcap'))) == 1


def test_ordinary_native_run_refuses_unselected_rows_and_research_budget(miniature, monkeypatch,
                                                                             tmp_path):
    with dataset_for(miniature) as dataset:
        _stubs(monkeypatch, dataset, tmp_path / 'registered-experiment')
        benign = next(int(i) for i in dataset.partition_indices['test']
                      if int(dataset._labels[i]) == 0)
        cfg = _config(miniature[0], tmp_path / 'run-one', rows=(benign,))
        with pytest.raises(ValueError, match='NATIVE_EXPLICIT_COHORT_NOT_REGISTERED_TEST_NONBENIGN'):
            native.evaluate_registered_native_seed(config=cfg, seed=1)
        assert not (tmp_path / 'run-one').exists()
        cfg['budget']['name'] = 'research'
        # Research-size native cohorts must declare their capacity explicitly;
        # they are no longer tied to the old four-source engineering smoke.
        with pytest.raises(ValueError, match='NATIVE_RESEARCH_EXPLICIT_SOURCE_CAP_REQUIRED'):
            native.evaluate_registered_native_seed(config=cfg, seed=1)
        cfg['evaluation']['native_max_sources'] = 5
        with pytest.raises(ValueError, match='NATIVE_EXPLICIT_COHORT_NOT_REGISTERED_TEST_NONBENIGN'):
            native.evaluate_registered_native_seed(config=cfg, seed=1)


def test_native_target_output_must_not_overlap_immutable_storage(miniature, monkeypatch, tmp_path):
    with dataset_for(miniature) as dataset:
        _stubs(monkeypatch, dataset, tmp_path / 'registered-experiment')
        row = next(int(i) for i in dataset.partition_indices['test']
                   if int(dataset._labels[i]) != 0)
        cfg = _config(miniature[0], miniature[0] / 'not-allowed', rows=(row,))
        with pytest.raises(ValueError, match='NATIVE_OUTPUT_OVERLAPS_REGISTERED_STORAGE'):
            native.evaluate_registered_native_seed(config=cfg, seed=1)


def test_native_method_registry_does_not_expand_protocol_support():
    assert native.native_method_spec('deepred', {}).policy.protocol == 17
    assert native.native_method_spec('mirage', {}).policy.protocol == 6
    assert native.native_method_spec('tantra', {}).policy.fixed_prefix == 50
    with pytest.raises(ValueError, match='NATIVE_UNSUPPORTED_METHOD'):
        native.native_method_spec('dummy', {})
    with pytest.raises(ValueError, match='TANTRA_METHOD_LIMITS_INVALID'):
        native.native_method_spec('tantra', {'window_size': 20})


def test_native_generator_requires_independently_registered_surrogate():
    class NeverStore:
        def __getattr__(self, name):
            raise AssertionError('Cannot access checkpoints without a surrogate declaration')
    with pytest.raises(ValueError, match='NATIVE_INDEPENDENT_SURROGATE_REQUIRED'):
        native._registered_generator(None, NeverStore(), {
            'attack': {'name': 'mirage'}, 'evaluation': {'attack_access': 'transfer'},
        }, {}, 1)


def test_legacy_tantra_checkpoint_requires_registered_training_provenance(tmp_path):
    import torch
    from attacks.problem_space.tantra import TantraProblemSpaceAttack, _TantraLSTM
    path = tmp_path / 'old.pt'
    torch.save({'attack_name': 'tantra', 'format_version': 1,
                'raw_adapter': 'mapping-v1', 'seed': 1,
                'model_state': _TantraLSTM().state_dict()}, path)
    attack = TantraProblemSpaceAttack(checkpoint=str(path))
    with pytest.raises(Exception, match='provenance|provenance|authorized|registered|verified'):
        attack._load(1)


def test_incomplete_native_generation_preserves_attempts_without_scoring(miniature, tmp_path):
    from ciciomt_evidence.deepred_semantics import DeepRedLimits, deepred_method
    from ciciomt_evidence.native_candidate import preflight_native_cohort
    from evaluator.engine import EvaluationEngine, NativeArtifact

    with dataset_for(miniature) as dataset:
        indices = [int(i) for i in dataset.partition_indices['test'] if i != 0][:2]
        if len(indices) != 2:
            pytest.skip('Miniature has too few TEST rows')
        rows = np.asarray(indices)
        selections = tuple(dataset.raw_traffic.select(indices).bind_reference(
            dataset._canonical[rows], dataset.valid_mask[rows],
            [dataset.sample_ids[i] for i in indices]))
        plan = preflight_native_cohort(selections, deepred_method(DeepRedLimits()),
                                       scratch_dir=tmp_path)
        assert plan.ready
        artifacts = (
            NativeArtifact(selections[0].sample_id, 'NATIVE_FAILED', reason='GENERATOR_ERROR'),
            NativeArtifact(selections[1].sample_id, 'NOT_ATTEMPTED_INCOMPLETE_RUN'),
        )
        class NeverQuery:
            def predict(self, *args, **kwargs):
                raise AssertionError('Atomic interrupted generation must not query target')
        stats = dataset.registered_normalization()
        gate = UniversalConstraintGatekeeper(strict=True, normalization_mean=stats.mean,
                                             normalization_std=stats.std)
        result = EvaluationEngine.run_registered_native(
            target_model=NeverQuery(), gatekeeper=gate,
            preflight=plan, artifacts=artifacts, scratch_dir=tmp_path)
        assert result.status == 'HOLD' and result.output is None
        assert result.to_dict()['attempted'] == 1
        assert result.to_dict()['scored'] == 0
        assert result.rows[0]['outcome'] == 'NATIVE_FAILED'
        assert result.rows[1]['outcome'] == 'NOT_ATTEMPTED_INCOMPLETE_RUN'


def test_registered_native_inventory_reports_all_declared_rows(miniature, monkeypatch, tmp_path):
    with dataset_for(miniature) as dataset:
        _stubs(monkeypatch, dataset, tmp_path / 'registered-experiment')
        row = next(int(i) for i in dataset.partition_indices['test']
                   if int(dataset._labels[i]) != 0)
        record = native.inventory_native_support(
            dataset_root=miniature[0], experiment_dir=tmp_path / 'unused',
            checkpoint=tmp_path / 'absent.pt', method='tantra',
            test_rows=(row,), scratch_dir=tmp_path)
        assert record['attempted'] == record['scored'] == 0
        assert record['attack_asr'] is None
        assert record['selected_count'] == len(record['rows']) == 1
        assert record['rows'][0]['source_id'] == dataset.sample_ids[row]
        assert record['rows'][0]['first20_visible_potential'] is False
        assert record['rows'][0]['preflight'] == 'HOLD'


def test_tantra_train_rejects_missing_registered_split_before_fitting(monkeypatch):
    class ToyDataset:
        raw_traffic = ([{'timestamp': 0.0, 'direction': 0}] * 2)
        def raw_arrays(self):
            return np.zeros((2, 20, 6), dtype=np.float64), np.asarray([0, 0])
    monkeypatch.setattr(tantra.DATASETS, 'get', lambda name: lambda **params: ToyDataset())
    def no_manifest(*args, **kwargs):
        raise ValueError('REGISTERED_TRAIN_MANIFEST_REQUIRED')
    monkeypatch.setattr(tantra, 'authorized_attack_training_indices', no_manifest)
    with pytest.raises(ValueError, match='REGISTERED_TRAIN_MANIFEST_REQUIRED'):
        tantra.TantraProblemSpaceAttack.train(config={
            'attack': {'params': {}, 'training': {}},
            'dataset': {'name': 'ciciomt2024', 'params': {}},
        }, seed=1, gpu='cpu')
