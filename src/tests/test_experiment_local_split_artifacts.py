"""Atomic experiment-local split registry checks without genuine dataset training."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import pytest

from core.exceptions import ConfigurationError
from runtime.experiment import ExperimentStore
from runtime.factory import _instantiate_dataset
from workflow.split_artifacts import prepare_split_seeds


def _manifest(seed=42, suffix=''):
    return {'seed': seed,
            'identity': {'source_sha256': 'a' * 64, 'transformation': {'flatten': True}},
            'train_ids': ['train0' + suffix, 'train1' + suffix],
            'validation_ids': ['valid0' + suffix], 'test_ids': ['test0' + suffix]}


def _prepare_payload(store, seed=42, *, origin='additional', salt=''):
    stage = store.root / 'splits' / ('private-stage-' + salt)
    stage.mkdir(parents=True)
    for layout in ('sequence', 'flat'):
        folder = stage / layout
        folder.mkdir()
        for name in ('split_manifest.json', 'normalization.json'):
            (folder / name).write_text(json.dumps({'layout': layout, 'name': name, 'salt': salt}))
    if origin == 'additional':
        receipt = stage / 'receipt.json'
        receipt.write_text(json.dumps({'seed': seed, 'salt': salt}))
        receipt_sha = hashlib.sha256(receipt.read_bytes()).hexdigest()
    else:
        (stage / 'qualified_origin.json').write_text('{}')
        receipt_sha = None
    return stage, receipt_sha


def _commit(store, *, seed=42, origin='additional', salt=''):
    path, receipt = _prepare_payload(store, seed, origin=origin, salt=salt)
    return store.commit_prepared_split(_manifest(seed), path, origin=origin,
            dataset_manifest_sha256='b' * 64, receipt_sha256=receipt)


def test_prepare_commit_and_relocation(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    result = _commit(store)
    assert result['origin'] == 'additional'
    assert result['receipt_sha256'] == result['file_sha256']['receipt.json']
    assert store.read()['splits']['42']['sha256']
    moved = tmp_path / 'relocated'
    shutil.copytree(store.root, moved)
    other = ExperimentStore(moved, dataset='ciciomt2024')
    assert other.require_prepared_split(42) == result
    assert other.read()['splits']['42']['path'] == 'splits/seed42.json'


def test_qualified_preserves_distinct_origin_without_synthetic_receipt(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    value = _commit(store, seed=1, origin='qualified')
    assert value['origin'] == 'qualified' and value['receipt_sha256'] is None
    assert 'qualified_origin.json' in value['file_sha256']
    assert 'receipt.json' not in value['file_sha256']


def test_mutated_normalization_and_missing_receipt_fail_closed(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    result = _commit(store)
    folder = store.root / result['directory']
    target = folder / 'sequence/normalization.json'
    original = target.read_bytes()
    target.write_bytes(original + b' ')
    with pytest.raises(ConfigurationError, match='changed'):
        store.require_prepared_split(42)
    target.write_bytes(original)
    (folder / 'receipt.json').unlink()
    with pytest.raises(ConfigurationError, match='unexpected files|changed'):
        store.require_prepared_split(42)


def test_unregistered_publication_never_silently_adopted(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    orphan = store.root / 'splits/artifacts' / ('b' * 64) / 'seed-42'
    orphan.mkdir(parents=True)
    stage, receipt = _prepare_payload(store)
    with pytest.raises(ConfigurationError, match='Unregistered or incomplete'):
        store.commit_prepared_split(_manifest(), stage, origin='additional',
                                    dataset_manifest_sha256='b' * 64, receipt_sha256=receipt)
    assert store.read()['splits'] == {}
    assert orphan.is_dir()


def test_conflicting_membership_and_content_are_not_reused(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    result = _commit(store)
    stage, receipt = _prepare_payload(store, salt='other')
    with pytest.raises(ConfigurationError, match='provenance differs'):
        store.commit_prepared_split(_manifest(), stage, origin='additional',
                                    dataset_manifest_sha256='b' * 64, receipt_sha256=receipt)
    with pytest.raises(ConfigurationError, match='membership conflicts'):
        store.commit_prepared_split(_manifest(suffix='other'), stage, origin='additional',
                                    dataset_manifest_sha256='b' * 64, receipt_sha256=receipt)
    assert store.require_prepared_split(42) == result


def test_identical_concurrent_staging_reuses_only_registered_bytes(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    result = _commit(store)
    stage, receipt = _prepare_payload(store, salt='same-content')
    # The same content case starts with a second staged payload deliberately
    # rebuilt byte-identically rather than inventing a new membership.
    existing = store.root / result['directory']
    for item in stage.rglob('*'):
        if item.is_file():
            item.write_bytes((existing / item.relative_to(stage)).read_bytes())
    receipt = hashlib.sha256((stage / 'receipt.json').read_bytes()).hexdigest()
    assert store.commit_prepared_split(_manifest(), stage, origin='additional',
                      dataset_manifest_sha256='b' * 64, receipt_sha256=receipt) == result
    assert stage.is_dir()  # caller owns private staging cleanup


def test_workflow_requires_registered_split_not_manual_receipts(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    config = {'dataset': {'name': 'ciciomt2024', 'params': {
                  'collection_root': str(tmp_path / 'immutable'), 'split_seed': 42}},
              'model': {'name': 'mlp'}, 'seed_roles': {'split': 42},
              'experiment_dir': str(store.root)}
    with pytest.raises(ConfigurationError, match='No committed experiment-local split'):
        _instantiate_dataset(config, 7)
    config['dataset']['params']['split_receipts'] = {'42': 'f' * 64}
    with pytest.raises(ConfigurationError, match='Manual split artifact'):
        _instantiate_dataset(config, 7)


def test_preparation_does_not_run_on_nonregistered_dataset(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    with pytest.raises(ConfigurationError, match='registered CICIoMT2024'):
        prepare_split_seeds(store, {'dataset': {'name': 'other'}, 'model': {'name': 'mlp'}}, [42])

# This module fixture builds a small synthetic registered collection. It does
# not access, mutate or retrain on any production CICIoMT2024 source.
from test_ciciomt2024_curated_source import miniature  # noqa: E402,F401
from data import ciciomt2024_source as source  # noqa: E402
from data.pcap_collection import sha  # noqa: E402


def _mini_config(root, options, experiment, split_seed, model='mlp'):
    return {'dataset': {'name': 'ciciomt2024', 'params': dict(options,
                    collection_root=str(root), split_seed=split_seed)},
            'model': {'name': model},
            'seed_roles': {'split': split_seed},
            'data_split': {'test_fraction': .2, 'validation_fraction': .2},
            'experiment_dir': str(experiment)}


def test_prepare_additional_seed_automatically_once_and_read_both_topologies(miniature, tmp_path):
    root, options, pins, _ = miniature
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _mini_config(root, options, store.root, 42)
    first = prepare_split_seeds(store, cfg, [31, 32, 33])
    assert len(first) == 1 and first[0]['status'] == 'prepared'
    assert first[0]['origin'] == 'additional'
    record = store.require_prepared_split(42)
    folder = store.root / record['directory']
    receipt = json.loads((folder / 'receipt.json').read_text())
    assert receipt['seed'] == 42
    assert receipt['layouts']['flat']['ordered_partition_ids_sha256'] == receipt['layouts']['sequence']['ordered_partition_ids_sha256']
    with _instantiate_dataset(cfg, 31) as flat:
        assert flat.registration.seed == 42
        assert flat.registration.receipt_sha256 == record['receipt_sha256']
        canonical = store._canonical_split(flat.committed_split_manifest())
        assert json.loads((store.root / 'splits/seed42.json').read_text()) == canonical
        original_stats = flat.registered_normalization().mean[:6].copy()
    second = prepare_split_seeds(store, cfg, [34])
    assert second[0]['status'] == 'verified_reuse'
    seq_cfg = _mini_config(root, options, store.root, 42, model='cnn')
    with _instantiate_dataset(seq_cfg, 32) as sequence:
        assert sequence.registration.seed == 42
        assert sequence.registered_normalization().mean.tobytes() == original_stats.tobytes()
    assert sha(root / 'manifests/DATASET_MANIFEST.json') == pins['dataset_manifest_sha256']


def test_qualified_seed_copies_exact_bytes_from_frozen_collection(miniature, tmp_path):
    root, options, pins, _ = miniature
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _mini_config(root, options, store.root, 1)
    result = prepare_split_seeds(store, cfg, [11, 12])
    assert len(result) == 1 and result[0]['origin'] == 'qualified'
    record = store.require_prepared_split(1)
    assert record['receipt_sha256'] is None
    for layout in ('sequence', 'flat'):
        for file in ('split_manifest.json', 'normalization.json'):
            original = root / 'qualification/splits' / layout / 'seed-1' / file
            stored = store.root / record['directory'] / layout / file
            assert original.read_bytes() == stored.read_bytes()
    with _instantiate_dataset(cfg, 11) as dataset:
        assert dataset.registration.qualified
    assert sha(root / 'manifests/DATASET_MANIFEST.json') == pins['dataset_manifest_sha256']


def test_uncommitted_artifacts_never_created_by_consumer(miniature, tmp_path):
    root, options, _, _ = miniature
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _mini_config(root, options, store.root, 99)
    with pytest.raises(ConfigurationError, match='No committed experiment-local split'):
        _instantiate_dataset(cfg, 101)
    assert not (store.root / 'splits/artifacts').exists()
    assert store.read()['splits'] == {}


def test_wrong_requested_fractions_hold_before_preparation(miniature, tmp_path):
    root, options, _, _ = miniature
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _mini_config(root, options, store.root, 99)
    cfg['data_split']['test_fraction'] = .3
    with pytest.raises(ConfigurationError, match='0.2/0.2'):
        prepare_split_seeds(store, cfg, [101])
    assert store.read()['splits'] == {}


def test_interrupted_same_seed_staging_requires_explicit_recovery(miniature, tmp_path):
    root, options, _, _ = miniature
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    stale = store.root / 'splits/.staging-split-seed-42-abandoned'
    stale.mkdir(parents=True)
    cfg = _mini_config(root, options, store.root, 42)
    with pytest.raises(ConfigurationError, match='Interrupted same-seed staging'):
        prepare_split_seeds(store, cfg, [42])
    assert stale.exists() and store.read()['splits'] == {}


def test_parallel_requests_commit_once_and_reuse(miniature, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    root, options, _, _ = miniature
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _mini_config(root, options, store.root, 42)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: prepare_split_seeds(store, cfg, [17]), range(2)))
    assert sorted(result[0]['status'] for result in results) == ['prepared', 'verified_reuse']
    assert len(store.read()['splits']) == 1
    assert store.require_prepared_split(42)['origin'] == 'additional'


def test_train_normalization_uses_occupied_train_rows_only(miniature, tmp_path):
    import numpy as np
    root, options, _, _ = miniature
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    cfg = _mini_config(root, options, store.root, 42)
    prepare_split_seeds(store, cfg, [42])
    from runtime.factory import _inject_dynamic_dataset_shape
    _inject_dynamic_dataset_shape(cfg)
    with _instantiate_dataset(cfg, 42) as dataset:
        raw, _ = dataset.raw_arrays()
        train = dataset.partition_indices['train']
        samples = raw.reshape(len(raw), 20, 6)[train][dataset.valid_mask[train]]
        expected_mean = samples.mean(axis=0).astype(np.float32)
        expected_std = np.maximum(samples.std(axis=0), 1e-12).astype(np.float32)
        actual = dataset.registered_normalization()
        np.testing.assert_array_equal(actual.mean[:6], expected_mean)
        np.testing.assert_array_equal(actual.std[:6], expected_std)
        np.testing.assert_array_equal(actual.mean, np.tile(expected_mean, 20))
        np.testing.assert_array_equal(actual.std, np.tile(expected_std, 20))
