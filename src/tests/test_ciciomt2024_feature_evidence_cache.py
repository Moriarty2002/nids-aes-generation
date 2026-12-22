"""One-time PCAP evidence export and PCAP-free feature-space parity.

Uses the accepted miniature curated source with real synthetic UDP/TCP wire
frames; no production dataset, experiment registry, training or research run.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from data.feature_evidence import (FeatureEvidence, MASK_NAME, MANIFEST_NAME,
                                   export_feature_evidence)
from data.ciciomt2024_source import verified_applicability
from data.pcap_collection import Collection
from test_ciciomt2024_curated_source import dataset_for, miniature


def _reference(dataset, positions):
    values = dataset.raw_arrays()[0][positions].copy()
    valid = dataset.valid_mask[positions].copy()
    ids = [dataset.sample_ids[i] for i in positions]
    bound = dataset.raw_traffic.select(positions).bind_reference(values, valid, ids)
    return bound, values, valid, ids


def test_full_export_and_pcap_free_source_parity(miniature, tmp_path, monkeypatch):
    with dataset_for(miniature, flatten=False) as dataset:
        cache_dir = tmp_path / 'derived-feature-evidence'
        manifest = export_feature_evidence(dataset, cache_dir, progress_every=0)
        assert manifest['identity']['rows'] == len(dataset) == 100
        assert (cache_dir / MASK_NAME).stat().st_size == 100 * 15
        assert (cache_dir / 'physical_occupancy.sha256').stat().st_size == 100 * 32
        assert manifest['scope'].startswith('feature_space_only')
        positions = [7, 0, 3, 99]
        bound, values, valid, ids = _reference(dataset, positions)
        expected = verified_applicability(bound, values, valid, ids)
        # The cluster backend must not open even a single shard/crosswalk.
        def forbidden(*args, **kwargs):
            raise AssertionError('CLUSTER_REQUESTED_SHARD_PCAP')
        monkeypatch.setattr(Collection, '_shard', forbidden)
        monkeypatch.setenv('CICIOMT2024_FEATURE_EVIDENCE_ROOT', str(cache_dir))
        dataset.release_raw_features()
        actual = verified_applicability(bound, values, valid, ids)
        np.testing.assert_array_equal(actual, expected)
        assert not actual.flags.writeable
        with pytest.raises(Exception, match='CLUSTER_REQUESTED_SHARD_PCAP'):
            bound[0].canonical_window()  # Problem/native packet path unchanged.
        with pytest.raises(Exception, match='EVIDENCE_HOLD'):
            verified_applicability(bound, values[[1, 0, 2, 3]], valid, ids)
        with pytest.raises(Exception, match='EVIDENCE_HOLD'):
            verified_applicability(bound, values, valid, ids[::-1])


def test_cache_reuses_source_population_across_registered_seeds(miniature, tmp_path, monkeypatch):
    cache_dir = tmp_path / 'full-evidence'
    with dataset_for(miniature, seed=1) as first:
        export_feature_evidence(first, cache_dir, progress_every=0)
    monkeypatch.setenv('CICIOMT2024_FEATURE_EVIDENCE_ROOT', str(cache_dir))
    with dataset_for(miniature, seed=3, flatten=True) as second:
        bound, physical, valid, ids = _reference(second, [8, 1])
        values = verified_applicability(bound, physical, valid, ids)
        assert values.shape == (2, 20, 6)
        assert values[:, 1:, :].shape == (2, 19, 6)
        assert not values.flags.writeable


def test_missing_or_changed_cache_fails_closed_not_pcap_fallback(miniature, tmp_path, monkeypatch):
    with dataset_for(miniature) as dataset:
        bound, physical, valid, ids = _reference(dataset, [1])
        missing = tmp_path / 'missing'
        monkeypatch.setenv('CICIOMT2024_FEATURE_EVIDENCE_ROOT', str(missing))
        with pytest.raises(Exception, match='EVIDENCE_HOLD'):
            verified_applicability(bound, physical, valid, ids)
        monkeypatch.delenv('CICIOMT2024_FEATURE_EVIDENCE_ROOT')
        cache_dir = tmp_path / 'cache'
        export_feature_evidence(dataset, cache_dir, progress_every=0)
        with (cache_dir / MASK_NAME).open('r+b') as handle:
            original = handle.read(1)
            handle.seek(0)
            handle.write(bytes([original[0] ^ 0x01]))
        monkeypatch.setenv('CICIOMT2024_FEATURE_EVIDENCE_ROOT', str(cache_dir))
        with pytest.raises(Exception, match='EVIDENCE_HOLD'):
            verified_applicability(bound, physical, valid, ids)


def test_wrong_dataset_identity_and_incomplete_cache_refused(miniature, tmp_path):
    with dataset_for(miniature) as dataset:
        cache_dir = tmp_path / 'cache'
        export_feature_evidence(dataset, cache_dir, progress_every=0)
        manifest_path = cache_dir / MANIFEST_NAME
        manifest = json.loads(manifest_path.read_text())
        manifest['identity']['parquet_sha256'] = '0' * 64
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match='dataset/schema identity'):
            FeatureEvidence(cache_dir, dataset.registration)
        manifest_path.unlink()
        with pytest.raises(ValueError, match='manifest missing'):
            FeatureEvidence(cache_dir, dataset.registration)


def test_export_does_not_replace_existing_evidence(miniature, tmp_path):
    with dataset_for(miniature) as dataset:
        path = tmp_path / 'cache'
        export_feature_evidence(dataset, path, progress_every=0)
        with pytest.raises(FileExistsError):
            export_feature_evidence(dataset, path, progress_every=0)


def test_feature_space_runs_with_pcap_and_crosswalk_files_absent(miniature, tmp_path, monkeypatch):
    root = miniature[0]
    cache = tmp_path / 'evidence'
    with dataset_for(miniature) as source_dataset:
        source_indices = [0, 7, 51]
        _, phys, valid, ids = _reference(source_dataset, source_indices)
        expectation = verified_applicability(
            source_dataset.raw_traffic.select(source_indices).bind_reference(phys, valid, ids),
            phys, valid, ids)
        export_feature_evidence(source_dataset, cache, progress_every=0)

    collection_manifest = json.loads((root / 'manifests/PCAP_COLLECTION.json').read_text())
    originals = [root / shard[field]
                 for family in collection_manifest['families'].values()
                 for shard in family['shards']
                 for field in ('pcap_path', 'crosswalk_path')]
    renamed = []
    try:
        # Mimic the cluster transfer: retain all registered metadata/Parquet,
        # but physically remove both PCAP shards and their crosswalk files.
        for path in originals:
            moved = path.with_suffix(path.suffix + '.not_on_cluster')
            path.rename(moved)
            renamed.append((path, moved))
        monkeypatch.setenv('CICIOMT2024_FEATURE_EVIDENCE_ROOT', str(cache))
        with dataset_for(miniature) as cluster_dataset:
            bound, values, occupancy, ordered_ids = _reference(cluster_dataset, source_indices)
            actual = verified_applicability(bound, values, occupancy, ordered_ids)
            np.testing.assert_array_equal(actual, expectation)
            with pytest.raises(Exception):
                bound[0].canonical_window()
    finally:
        for original, moved in reversed(renamed):
            moved.rename(original)


@pytest.fixture
def tcp_miniature(tmp_path):
    from test_ciciomt2024_curated_source import make_miniature
    root = tmp_path / 'tcp-udp-mixed'
    root.mkdir()
    yield from make_miniature(root, 'frame_control', tcp_control=True)


def test_mixed_tcp_udp_source_protocol_applicability_exact(tcp_miniature, tmp_path, monkeypatch):
    cache = tmp_path / 'evidence'
    with dataset_for(tcp_miniature) as dataset:
        indices = [0, 1]
        bound, original, occupancy, ids = _reference(dataset, indices)
        wire = verified_applicability(bound, original, occupancy, ids)
        assert wire[0, 0, 3] and wire[0, 0, 4]   # TCP WIN/FLG
        assert not wire[1, 0, 3] and not wire[1, 0, 4]  # UDP sentinel
        export_feature_evidence(dataset, cache, progress_every=0)
        monkeypatch.setenv('CICIOMT2024_FEATURE_EVIDENCE_ROOT', str(cache))
        cached = verified_applicability(bound, original, occupancy, ids)
        np.testing.assert_array_equal(wire, cached)
        assert not cached[0, ~occupancy[0], :].any()
