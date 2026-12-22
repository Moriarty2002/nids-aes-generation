"""Bounded real-byte diagnostic writer and preflight; no effectiveness claims."""

import json

import numpy as np
import pytest

from ciciomt_evidence import capture
from ciciomt_evidence.clean_input import selected_capture
from ciciomt_evidence.registered_candidate import verify_registered_candidate
from workflow.registered_raw_smoke import (
    MAX_DIAGNOSTICS, MAX_SCREEN, _screen_source, diagnostic_udp_append,
    run_registered_diagnostic,
)
from test_ciciomt2024_curated_source import dataset_for, miniature
from test_ciciomt2024_registered_raw_validation import bound_test_source

pytestmark = pytest.mark.held_workstream


def test_diagnostic_native_udp_bytes_and_registered_lineage(miniature, tmp_path):
    with dataset_for(miniature) as dataset:
        selected = bound_test_source(dataset)
        clean = selected_capture(selected, scratch_dir=tmp_path)
        path = tmp_path / 'changed.pcap'
        digest, policy = diagnostic_udp_append(clean, path)
        assert path.is_file() and policy.method == 'diagnostic-udp-append'
        assert path.read_bytes().startswith(clean.raw)
        assert not path.read_bytes() == clean.raw
        independent = verify_registered_candidate(selected, path, digest,
                                                   scratch_dir=tmp_path, policy=policy)
        assert independent.source_id == selected.sample_id
        assert independent.partition == 'test'
        assert independent.evidence.original_count + 1 == independent.evidence.candidate_count
        assert independent.evidence.changed_raw
        assert independent.evidence.inserted_slots == (independent.evidence.original_count,)
        assert np.all(independent.candidate_physical[:, 3:5][independent.candidate_occupied] == -1)
        assert not independent.candidate_applicable.any(axis=0)[3]
        assert not independent.candidate_applicable.any(axis=0)[4]


def test_diagnostic_requires_exclusive_output_and_hash(miniature, tmp_path):
    with dataset_for(miniature) as dataset:
        selected = bound_test_source(dataset)
        clean = selected_capture(selected, scratch_dir=tmp_path)
        path = tmp_path / 'changed.pcap'
        digest, policy = diagnostic_udp_append(clean, path)
        with pytest.raises(FileExistsError):
            diagnostic_udp_append(clean, path)
        path.write_bytes(path.read_bytes()[:-1] + bytes([path.read_bytes()[-1] ^ 1]))
        with pytest.raises(capture.Hold, match='FILE_HASH_MISMATCH'):
            verify_registered_candidate(selected, path, digest,
                                        scratch_dir=tmp_path, policy=policy)


def test_preflight_actual_packet_protocol_and_bounds(miniature, tmp_path, monkeypatch):
    with dataset_for(miniature) as dataset:
        selected = bound_test_source(dataset)
        assert _screen_source(selected) == 'UDP_PREFLIGHT_ONLY'
        import workflow.registered_raw_smoke as smoke
        monkeypatch.setattr(smoke, 'MAX_SOURCE_BYTES', 10)
        assert _screen_source(selected) == 'SOURCE_OVER_DIAGNOSTIC_BYTE_CAP'


def test_research_budget_guards_are_fixed(tmp_path):
    with pytest.raises(ValueError, match='DIAGNOSTIC_BOUNDS_EXCEEDED'):
        run_registered_diagnostic(dataset_root=tmp_path, experiment_dir=tmp_path,
                                  checkpoint=tmp_path / 'target.pt', scratch_dir=tmp_path / 'output',
                                  screen_count=MAX_SCREEN + 1)
    with pytest.raises(ValueError, match='DIAGNOSTIC_BOUNDS_EXCEEDED'):
        run_registered_diagnostic(dataset_root=tmp_path, experiment_dir=tmp_path,
                                  checkpoint=tmp_path / 'target.pt', scratch_dir=tmp_path / 'output',
                                  diagnostic_count=MAX_DIAGNOSTICS + 1)


def test_full_bounded_smoke_records_real_bytes_and_all_cohort_rows(miniature, tmp_path, monkeypatch):
    import torch
    import workflow.registered_raw_smoke as smoke
    from core.provenance import frozen_model_state_sha256
    from constraints.gatekeeper import UniversalConstraintGatekeeper
    from models.wrapper import PyTorchModelWrapper
    from runtime.experiment import ExperimentStore

    dataset = dataset_for(miniature)
    stats = dataset.registered_normalization()
    model = PyTorchModelWrapper(torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(120, 2)))
    digest = frozen_model_state_sha256(model)
    store = ExperimentStore(tmp_path / 'experiment', dataset='ciciomt2024', create=True)
    checkpoint = store.root / 'metadata-only.pt'
    torch.save({'seed_roles': {'split': 1}, 'input_shape': (20, 6),
                'model_state_sha256': digest, 'model_name': 'test_model',
                'seed': 1, 'split_manifest_sha256': 'fixture'}, checkpoint)
    monkeypatch.setattr(smoke, '_dataset_for_target', lambda *_args: dataset)
    monkeypatch.setattr(smoke, '_qualified_target', lambda *_args: (
        model, UniversalConstraintGatekeeper(normalization_mean=stats.mean,
                                             normalization_std=stats.std), {}))
    root = miniature[0]
    result = run_registered_diagnostic(dataset_root=root, experiment_dir=store.root,
                                       checkpoint=checkpoint, scratch_dir=tmp_path / 'scratch',
                                       screen_count=2, diagnostic_count=1)
    assert result['cohort']['selected_count'] == 2
    assert len(result['rows']) == 2
    assert result['cohort']['attempted'] == 1
    assert result['status'] == 'PASS_WITH_SCOPE'
    assert result['cohort']['scored'] == 1
    assert sum(r['attempted'] for r in result['rows']) == result['cohort']['attempted']
    assert result['cohort']['attack_asr'] is None
    assert result['scope'] == 'REGISTERED_TEST_DIAGNOSTIC_ONLY_NO_GENERATOR_NO_ASR'
    for row in result['rows']:
        if row['outcome'] == 'CHANGED_PCAP_DIAGNOSTIC_SCORED':
            target = tmp_path / 'scratch' / row['candidate_relative_path']
            assert target.is_file()
            assert capture.digest(target.read_bytes()) == row['candidate_sha256']
            arrays = np.load(target.parent / 'canonical_arrays.npz', allow_pickle=False)
            for k, expected in row['arrays'].items():
                assert expected['sha256'] == smoke._array_receipt(arrays[k])['sha256']
    assert json.loads((tmp_path / 'scratch' / 'diagnostic_receipt.json').read_text())['cohort'] == result['cohort']


def test_real_registered_checkpoint_loader_with_fixture(miniature, tmp_path):
    import torch
    from core.provenance import frozen_model_state_sha256, manifest_hash
    from core.registry import discover_modules
    from runtime.experiment import ExperimentStore
    from runtime.factory import _build_model
    from workflow.registered_raw_smoke import _qualified_target

    discover_modules(('models',))
    with dataset_for(miniature, flatten=True) as dataset:
        store = ExperimentStore(tmp_path / 'recorded-experiment', dataset='ciciomt2024', create=True)
        manifest = dataset.committed_split_manifest()
        stats = dataset.registered_normalization()
        params = {'hidden_dims': [8, 4], 'dropout': 0.0}
        model = _build_model({'name': 'mlp', 'params': params, 'requires_flatten': True},
                             (1, 120), device=torch.device('cpu'), num_classes=len(dataset.classes), seed=1)
        state = frozen_model_state_sha256(model)
        ckpt = store.model_path('mlp', 'none', 1)
        staged = tmp_path / 'staging'
        staged.mkdir()
        payload = {
            'model_name': 'mlp', 'model_params': params, 'model_state': model.model.state_dict(),
            'defense_mode': 'none', 'seed': 1, 'seed_roles': {'split': 1},
            'num_classes': len(dataset.classes), 'input_shape': [120],
            'model_state_sha256': state, 'experiment_id': store.read()['experiment_id'],
            'class_mapping': dataset.class_mapping, 'feature_names': list(dataset.feature_names),
            'normalization_version': stats.version, 'normalization_mean': stats.mean,
            'normalization_std': stats.std, 'split_manifest_sha256': manifest_hash(manifest),
            'dataset_identity': manifest['identity'],
        }
        torch.save(payload, staged / 'nids.pt')
        (staged / 'split_manifest.json').write_text(json.dumps(manifest, sort_keys=True))
        (staged / 'training_provenance.json').write_text(json.dumps({'test_fixture': True}))
        ckpt.parent.parent.mkdir(parents=True, exist_ok=True)
        store.publish_model(staged, ckpt, manifest, state_sha256=state, seed=1,
                            split_hash=manifest_hash(manifest))
        target, gate, recovered = _qualified_target(dataset, store, ckpt, payload)
        assert recovered == manifest
        assert frozen_model_state_sha256(target) == state
        assert gate.strict
        # Exercise the actual registered loader, scorer and immutable artifact
        # path together; the model here is randomly initialized, not trained.
        observed = run_registered_diagnostic(
            dataset_root=miniature[0], experiment_dir=store.root,
            checkpoint=ckpt, scratch_dir=tmp_path / 'real-loader-diagnostic',
            screen_count=2, diagnostic_count=1)
        assert observed['status'] == 'PASS_WITH_SCOPE'
        assert observed['cohort']['scored'] == 1
        assert observed['cohort']['selected_count'] == 2
        assert observed['cohort']['attack_asr'] is None
