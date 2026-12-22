"""Synthetic collection qualification: no real traffic, model or native attack calls."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from ciciomt_evidence.frozen import frozen
from ciciomt_evidence.barrier import require_action_release
from attacks.provenance import authorized_attack_training_indices
from evaluator.engine import EvaluationEngine, _slice_batch
from workflow.train import train_nids_seed
from core.exceptions import ConfigurationError, DeviceConfigurationError
from core.packet_schema import CICIOMT2024_FIELDS
from core.provenance import create_split_manifest, load_split_manifest, manifest_hash, split_indices
from runtime.factory import _instantiate_dataset
from data import ciciomt2024_source as source
from data.ciciomt2024 import SequenceParquetDataset
from data.pcap_collection import CROSS, locator, sha
from fixtures.ciciomt2024.fixtures import pcap, udp, tcp, A, B


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding='utf-8')
    return sha(path)


def identity(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


@pytest.fixture(scope='module', params=['parquet'] if importlib.util.find_spec('pyarrow') else ['frame_control'])
def miniature(tmp_path_factory, request):
    yield from make_miniature(tmp_path_factory.mktemp('curated'), request.param)


def make_miniature(root, mode, tcp_control=False, *, training_rows=None):
    ids, groups, rows, occurrences, metadata = [], [], [], [[], [], []], []
    originals = [identity('source-' + str(i)) for i in range(3)]
    for row in range(100 if training_rows is None else len(training_rows)):
        sid = identity(row)
        n = 105 if row == 0 else 3
        records = [(i * 1_000_000 + (59_000_000 if i == 104 else 0),
                    udp(payload=b'abc' + b'x' * (i % 3), sport=1000 + row)) for i in range(n)]
        if tcp_control and row == 0:
            records = []
            for i in range(n):
                block, position = divmod(i, 3)
                seq = 100 + 4 * block
                frame = (tcp(b'ab' if position == 0 else b'cd', sport=1000, seq=seq + 2 * position)
                         if position < 2 else tcp(b'', src=B, dst=A, sport=80, dport=1000,
                                                 seq=0, ack=seq+4, flags=16))
                records.append((i * 1_000_000, frame))
        label = 'benign' if row % 2 == 0 else 'attack'
        if training_rows is not None:
            label, records = training_rows[row]
            n = len(records)
        packets = [frozen.decode_frame(frozen.Frame(t, i, raw)) for i, (t, raw) in enumerate(records)]
        group = source.conversation_group_id(packets[0].bidirectional_key)
        flow, = frozen.flow_rows(iter(packets))
        ids.append(sid)
        groups.append(group)
        rows.append(dict(zip(CICIOMT2024_FIELDS, flow.physical.T.tolist()), Index=sid, Group_ID=group,
                         LABEL=label, FEAT_PAD=100 - min(n, 100)))
        first_src = 0 if row == 0 else 2
        metadata.append((row, bytes.fromhex(sid), bytes.fromhex(group), n, bytes.fromhex(originals[first_src]),
                         len(occurrences[first_src]), records[0][0], records[-1][0], 'synthetic',
                         sum(16 + len(raw) for _, raw in records)))
        for k, (t, raw) in enumerate(records):
            src = (0 if k < min(60, n - 1) else 1) if row == 0 else 2
            occurrences[src].append((row, k, t, raw))
    parquet = root / 'flows.parquet'
    frame = pd.DataFrame(rows)
    with pytest.MonkeyPatch.context() as mp:
        if mode == 'parquet':
            frame.to_parquet(parquet, index=False)
        else:
            parquet.write_bytes(b'fabricated dataframe control; parquet dependency unavailable')
            mp.setattr(pd, 'read_parquet', lambda path, columns=None: frame[columns].copy() if columns else frame.copy())
        db_path = root / 'provenance/selected-population.private.sqlite'
        db_path.parent.mkdir()
        with sqlite3.connect(db_path) as db:
            db.execute('CREATE TABLE selected (row_index INTEGER, stable_source_id BLOB, group_hash BLOB, '
                       'observed_count INTEGER, original_source_hash BLOB, first_ordinal INTEGER, '
                       'first_us INTEGER, last_us INTEGER, scenario TEXT, record_bytes INTEGER)')
            db.executemany('INSERT INTO selected VALUES (?,?,?,?,?,?,?,?,?,?)', metadata)
        db.close()
        shards, locations = [], [[] for _ in rows]
        for src, records in enumerate(occurrences):
            path, cross = root / f'shard-{src}.pcap', root / f'shard-{src}.cross'
            data = pcap([(t, raw) for _, _, t, raw in records])
            path.write_bytes(data)
            offset = 24
            with cross.open('wb') as stream:
                for ordinal, (row, k, _, raw) in enumerate(records):
                    stream.write(CROSS.pack(src, ordinal, offset, row, k))
                    locations[row].append(locator(src, ordinal, offset))
                    offset += 16 + len(raw)
            shards.append(dict(source_index=src, source_sha256=originals[src], records=len(records),
                               pcap_path=path.name, pcap_sha256=sha(path), pcap_bytes=len(data),
                               crosswalk_path=cross.name, crosswalk_sha256=sha(cross),
                               crosswalk_bytes=cross.stat().st_size, global_header_hex=data[:24].hex()))
        lookup = root / 'qualification/lookup'
        lookup.mkdir(parents=True)
        offsets, index = lookup / 'row-offsets.npy', lookup / 'occurrence-locators.bin'
        np.save(offsets, np.array([0] + np.cumsum([len(x) for x in locations]).tolist(), dtype='<u8'))
        np.array([v for locs in locations for v in locs], dtype='<u8').tofile(index)
        totals = dict(flows=len(rows), records=sum(map(len, locations)))
        common = dict(totals=totals, selection_db_sha256=sha(db_path), ordered_stable_ids_sha256=source.ordered_ids_digest(ids))
        collection_hash = write_json(root / 'manifests/PCAP_COLLECTION.json', dict(common, families={'test': {'shards': shards}}))
        dataset_hash = write_json(root / 'manifests/DATASET_MANIFEST.json', dict(common,
            collection_manifest_path='manifests/PCAP_COLLECTION.json', collection_manifest_sha256=collection_hash,
            parquet_path=parquet.name, parquet_sha256=sha(parquet), id_column='Index', group_column='Group_ID',
            label_column='LABEL', feat_pad_column='FEAT_PAD'))
        receipt_hash = write_json(lookup / 'INDEX_RECEIPT.json', dict(collection_sha256=collection_hash,
            selection_sha256=sha(db_path), rows=len(rows), records=totals['records'], offsets_sha256=sha(offsets), index_sha256=sha(index)))
        pins = dict(dataset_manifest_sha256=dataset_hash, collection_sha256=collection_hash,
                    index_receipt_sha256=receipt_hash, selection_sha256=sha(db_path), parquet_sha256=sha(parquet),
                    ordered_stable_ids_sha256=common['ordered_stable_ids_sha256'], rows=len(rows), records=totals['records'], splits={})
        options = dict(label_column='LABEL', group_column='Group_ID', benign_string='benign',
                       task_mode='multiclass', require_explicit_normalization=True)
        for layout in ('sequence', 'flat'):
            pins['splits'][layout] = {}
            dataset = SequenceParquetDataset(parquet, flatten=layout == 'flat', **options)
            x, y = dataset.raw_arrays()
            for seed in range(1, 6):
                manifest = create_split_manifest(dataset, y, seed)
                folder = root / f'qualification/splits/{layout}/seed-{seed}'
                mh = manifest_hash(manifest)
                file_hash = write_json(folder / 'split_manifest.json', manifest)
                train = split_indices(manifest, dataset, 'train')
                stats = dataset.fit_normalization(x[train], valid_mask=dataset.valid_mask[train])
                digests = {part: source.ordered_ids_digest(manifest[part + '_ids']) for part in source.PARTITIONS}
                nh = write_json(folder / 'normalization.json', dict(mean=stats.mean.tolist(), std=stats.std.tolist(),
                    version=stats.version, feature_names=list(stats.feature_names), split_manifest_hash=mh,
                    fit_membership_sha256=digests['train'], seed=seed, layout=layout,
                    fit_scope='train_partition_only', occupancy=source.OCCUPANCY_POLICY))
                pins['splits'][layout][str(seed)] = dict(manifest_hash=mh, manifest_file_sha256=file_hash,
                    normalization_sha256=nh, training_ids_sha256=digests['train'], ordered_partition_ids_sha256=digests)
        pin_path = root.parent / 'miniature-registration.json'
        write_json(pin_path, pins)
        mp.setattr(source, 'REGISTRATION_PATH', pin_path)
        yield root, options, pins, frame


def make_training_miniature(root, classes, rows_per_class):
    """Real synthetic TCP occurrences with distinct class/flow measurements."""
    training_rows = []
    lengths = (3, 1, 19, 20, 2, 6, 7, 15, 4, 5)
    for i in range(rows_per_class):
        for label, name in enumerate(classes):
            row = len(training_rows)
            n = lengths[i % len(lengths)]
            records = []
            for position in range(n):
                payload = b'x' * (40 + 10 * label + 3 * i + position)
                reverse = position == n - 1 and n > 1
                frame = tcp(payload, src=B if reverse else A, dst=A if reverse else B,
                            sport=80 if reverse else 1000 + row,
                            dport=1000 + row if reverse else 80,
                            seq=100 + position * 200, flags=2, win=2048 + 100 * i,
                            ttl=64 + label)
                records.append((position * (1 + i), frame))
            training_rows.append((name, records))
    root.mkdir()
    mode = 'parquet' if importlib.util.find_spec('pyarrow') else 'frame_control'
    yield from make_miniature(root, mode, training_rows=training_rows)


def dataset_for(miniature, seed=1, flatten=False, **overrides):
    root, options, _, _ = miniature
    return SequenceParquetDataset(**dict(options, collection_root=root, split_seed=seed, flatten=flatten, **overrides))


@pytest.mark.parametrize('seed', range(1, 6))
def test_registered_membership_and_statistics(miniature, seed):
    with dataset_for(miniature, seed) as seq, dataset_for(miniature, seed, True) as flat:
        for part in source.PARTITIONS:
            assert seq.registered_split[part + '_ids'] == flat.registered_split[part + '_ids']
            np.testing.assert_array_equal(seq.partition_indices[part], flat.partition_indices[part])
        x, y = seq.raw_arrays()
        stats = seq.registered_normalization()
        assert stats.mean[3] == stats.mean[4] == -1
        valid = x[seq.train_indices][seq.valid_mask[seq.train_indices]]
        np.testing.assert_array_equal(stats.mean, valid.mean(axis=0).astype(np.float32))
        expected = ((x - stats.mean.astype(np.float64)) / stats.std.astype(np.float64)).astype(np.float32)
        np.testing.assert_array_equal(seq.normalized_arrays()[0], expected)
        np.testing.assert_array_equal(flat.normalized_arrays()[0], expected.reshape(len(x), -1))
        assert seq.raw_traffic.source.collection is None
        with pytest.raises(ConfigurationError, match='refitted'):
            seq.fit_normalization(x)
        seq.normalization = None
        with pytest.raises(ConfigurationError, match='identity'):
            seq.normalized_arrays()


def test_complete_lazy_source(miniature, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with dataset_for(miniature) as dataset:
        view = dataset.raw_traffic
        selected = view.select([7, 0, 3])
        assert [selected[i].row for i in range(3)] == [7, 0, 3]
        assert selected[1:].by_id(dataset.sample_ids[0]).row == 0
        assert view.source.collection is None
        with pytest.raises(ValueError, match='outside'):
            selected.by_id(dataset.sample_ids[1])
        with pytest.raises(ValueError, match='not present'):
            view.by_id('f' * 64)
        with pytest.raises(ValueError, match='indices'):
            view.select([0, 0])
        flow = selected[1]
        records = list(flow.iter_records())
        assert len(records) == 105 and records[-1][3] - records[-2][3] == 60_000_000
        assert [r[0] for r in records] == [0] * 60 + [1] * 45
        reader = view.source.collection
        assert set(reader.opened) == {0, 1}
        window = flow.canonical_window()
        np.testing.assert_array_equal(window.physical, dataset.raw_arrays()[0][0])
        np.testing.assert_array_equal(window.normalized, dataset.normalized_arrays()[0][0])
        assert window.occupied.all() and not window.applicable[:, 3:5].any()
        for name in ('deepred', 'mirage', 'tantra', 'problem_space_dummy'):
            with pytest.raises(ConfigurationError, match='REAL_ADMISSION_HOLD'):
                flow.native_input(name)
        assert set(reader.opened) == {0, 1}
    assert reader.closed
    with pytest.raises(ValueError, match='closed'):
        list(flow.iter_records())


def test_registration_denials(miniature, tmp_path):
    with pytest.raises(ValueError, match='external split_artifact_root'):
        dataset_for(miniature, 99)
    with pytest.raises(ConfigurationError, match='schema'):
        dataset_for(miniature, include_padding_indicator=True)
    with pytest.raises(ConfigurationError, match='Explicit normalization'):
        dataset_for(miniature, normalization_path=tmp_path / 'wrong.json')
    root, _, _, _ = miniature
    path = root / 'qualification/splits/flat/seed-1/normalization.json'
    original = path.read_bytes()
    try:
        path.write_bytes(original + b' ')
        with pytest.raises(ValueError, match='commitment'):
            dataset_for(miniature)
    finally:
        path.write_bytes(original)


def test_config_external_root(miniature, monkeypatch):
    root, _, _, _ = miniature
    monkeypatch.setenv('CICIOMT2024_ROOT', str(root))
    config = OmegaConf.load(Path(__file__).resolve().parents[1] / 'configs/dataset/ciciomt2024.yaml')
    cfg = OmegaConf.create({'dataset': config, 'seed_roles': {'split': 3}})
    params = OmegaConf.to_container(cfg.dataset.params, resolve=True)
    params['flatten'] = False
    with SequenceParquetDataset(**params) as dataset:
        assert dataset.registration.seed == 3


@pytest.mark.parametrize('product', ['manifests/PCAP_COLLECTION.json', 'qualification/lookup/occurrence-locators.bin', 'shard-0.cross'])
def test_corruption_denied(miniature, product):
    root, _, _, _ = miniature
    path = root / product
    original = path.read_bytes()
    try:
        path.write_bytes(original + b'!')
        with pytest.raises(ValueError, match='commitment|extent'):
            with dataset_for(miniature) as dataset:
                list(dataset.raw_traffic[0].iter_records())
    finally:
        path.write_bytes(original)


def test_wrong_crosswalk_even_with_fixture_commitment(miniature, monkeypatch):
    root, _, pins, _ = miniature
    # Repin only fabricated evidence, never the accepted production registration.
    collection_path = root / 'manifests/PCAP_COLLECTION.json'
    receipt_path = root / 'qualification/lookup/INDEX_RECEIPT.json'
    dataset_path = root / 'manifests/DATASET_MANIFEST.json'
    cross = root / 'shard-0.cross'
    pin_path = source.REGISTRATION_PATH
    files = [collection_path, receipt_path, dataset_path, cross, pin_path]
    originals = [p.read_bytes() for p in files]
    try:
        cross.write_bytes(CROSS.pack(0, 0, 24, 1, 0) + originals[3][CROSS.size:])
        collection, receipt, dataset, _, registration = [json.loads(b) if i != 3 else None for i, b in enumerate(originals)]
        collection['families']['test']['shards'][0]['crosswalk_sha256'] = sha(cross)
        ch = write_json(collection_path, collection)
        receipt['collection_sha256'] = dataset['collection_manifest_sha256'] = registration['collection_sha256'] = ch
        registration['index_receipt_sha256'] = write_json(receipt_path, receipt)
        registration['dataset_manifest_sha256'] = write_json(dataset_path, dataset)
        write_json(pin_path, registration)
        with dataset_for(miniature) as ds, pytest.raises(ValueError, match='crosswalk membership'):
            list(ds.raw_traffic[0].iter_records())
    finally:
        for p, b in zip(files, originals):
            p.write_bytes(b)


@pytest.mark.parametrize('change', ['reordered', 'duplicate', 'group', 'label'])
def test_wrong_dataset_membership_even_with_fixture_commitment(miniature, monkeypatch, change):
    root, options, pins, frame = miniature
    modified = frame.copy(deep=True)
    if change == 'reordered':
        modified = modified.iloc[::-1].reset_index(drop=True)
    elif change == 'duplicate':
        modified.loc[0, 'Index'] = modified.loc[1, 'Index']
    elif change == 'group':
        modified.loc[0, 'Group_ID'] = modified.loc[1, 'Group_ID']
    else:
        modified.loc[0, 'LABEL'] = 'another'
    monkeypatch.setattr(pd, 'read_parquet', lambda path, columns=None: modified[columns].copy() if columns else modified.copy())
    with pytest.raises((ValueError, ConfigurationError)):
        dataset_for(miniature)


def test_training_provenance_requires_a_registered_checkpoint(miniature):
    from_context = {'dataset': {'name': 'ciciomt2024'}}
    with dataset_for(miniature) as ds:
        with pytest.raises(ValueError):
            ds.registered_normalization().mean.setflags(write=True)
        with pytest.raises(ConfigurationError, match='model.checkpoint'):
            authorized_attack_training_indices(ds, ds.raw_arrays()[1], from_context, 1)


@pytest.mark.parametrize('defect', ['layout_identity', 'ordered_membership', 'fit_membership', 'stats_layout'])
def test_semantic_split_denials_even_with_fixture_commitment(miniature, defect):
    root, _, _, _ = miniature
    folder = root / 'qualification/splits/flat/seed-1'
    manifest_path = folder / 'split_manifest.json'
    stats_path = folder / 'normalization.json'
    pin_path = source.REGISTRATION_PATH
    files = [manifest_path, stats_path, pin_path]
    originals = [p.read_bytes() for p in files]
    manifest, stats, pins = map(json.loads, originals)
    flat_pins = pins['splits']['flat']['1']
    try:
        if defect == 'layout_identity':
            manifest['identity']['transformation']['flatten'] = False
        elif defect == 'ordered_membership':
            manifest['train_ids'].reverse()
            flat_pins['ordered_partition_ids_sha256']['train'] = source.ordered_ids_digest(manifest['train_ids'])
        elif defect == 'fit_membership':
            stats['fit_membership_sha256'] = '0' * 64
        else:
            stats['layout'] = 'sequence'
        flat_pins['manifest_hash'] = stats['split_manifest_hash'] = manifest_hash(manifest)
        flat_pins['manifest_file_sha256'] = write_json(manifest_path, manifest)
        flat_pins['normalization_sha256'] = write_json(stats_path, stats)
        write_json(pin_path, pins)
        with pytest.raises(ValueError, match='layout identity|ordered layout membership|statistics binding'):
            dataset_for(miniature)
    finally:
        for path, original in zip(files, originals):
            path.write_bytes(original)


def test_workflow_and_batch_denial(miniature):
    with dataset_for(miniature) as dataset:
        view = dataset.raw_traffic.select([3, 0, 7])
        sliced = _slice_batch(view, 1, 3)
        assert [sliced[i].row for i in range(len(sliced))] == [0, 7]
        engine = object.__new__(EvaluationEngine)
        with pytest.raises(ConfigurationError, match='PROBLEM_SPACE_HOLD'):
            engine.run(None, None, feature_names=('unrelated',), raw_traffic=view)
        assert view.source.collection is None
    # Malformed training configuration is still refused, but by the normal
    # configuration/device validator rather than a blanket model-operation hold.
    for config in ({'dataset': {'name': 'ciciomt2024'}},
                   {'dataset': {'name': 'alias', 'params': {'fields': CICIOMT2024_FIELDS}}}):
        with pytest.raises((KeyError, ValueError, ConfigurationError, DeviceConfigurationError)):
            train_nids_seed(config=config, seed=1, gpu='forbidden')


@pytest.mark.parametrize('seed', [0, 17, 42])
def test_additional_seed_commitment(miniature, tmp_path, seed):
    root, options, pins, _ = miniature
    external = tmp_path / 'splits'
    with pytest.raises(ValueError, match='receipt SHA-256'):
        dataset_for(miniature, seed, split_artifact_root=external)
    with dataset_for(miniature, seed, split_artifact_root=external, prepare_split=True) as prepared:
        receipt = prepared.registration.receipt_sha256
        manifest = prepared.registered_split
        x, labels = prepared.raw_arrays()
        train = prepared.train_indices
        valid = x[train][prepared.valid_mask[train]]
        stats = prepared.registered_normalization()
        np.testing.assert_array_equal(stats.mean, valid.mean(axis=0).astype(np.float32))
        np.testing.assert_array_equal(stats.std, np.maximum(valid.std(axis=0), 1e-12).astype(np.float32))
        assert create_split_manifest(prepared, labels, seed) == manifest
        with pytest.raises(ConfigurationError, match='committed curated'):
            create_split_manifest(prepared, labels, seed + 1)
        assert prepared.raw_traffic.source.collection is None
    assert source.sha(root / 'manifests/DATASET_MANIFEST.json') == pins['dataset_manifest_sha256']
    with pytest.raises(ValueError, match='never overwrite'):
        dataset_for(miniature, seed, split_artifact_root=external, prepare_split=True)
    common = dict(split_artifact_root=external, split_receipts={str(seed): receipt})
    with dataset_for(miniature, seed, **common) as sequence, dataset_for(miniature, seed, True, **common) as flat:
        for part in source.PARTITIONS:
            assert sequence.registered_split[part + '_ids'] == flat.registered_split[part + '_ids']
        memberships = [set(sequence.group_ids[i] for i in sequence.partition_indices[p]) for p in source.PARTITIONS]
        assert not any(memberships[i] & memberships[j] for i, j in ((0, 1), (0, 2), (1, 2)))
        np.testing.assert_array_equal(sequence.normalized_arrays()[0].reshape(len(sequence), -1), flat.normalized_arrays()[0])
        bad = dict(sequence.registered_split)
        bad['train_ids'] = list(reversed(bad['train_ids']))
        path = tmp_path / 'foreign_manifest.json'
        write_json(path, bad)
        with pytest.raises(ConfigurationError, match='committed curated'):
            load_split_manifest(path, sequence, labels, seed)
    # Independently prepared from the other layout yields byte-identical receipt and artifacts.
    with dataset_for(miniature, seed, True, split_artifact_root=tmp_path / 'second', prepare_split=True) as second:
        assert second.registration.receipt_sha256 == receipt
    with pytest.raises(ValueError, match='commitment'):
        dataset_for(miniature, seed, split_artifact_root=external, split_receipts={str(seed): '0'*64})
    folder = external / pins['dataset_manifest_sha256'] / f'seed-{seed}'
    stats_path = folder / 'flat/normalization.json'
    stats_path.write_bytes(stats_path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='commitment'):
        dataset_for(miniature, seed, **common)


def test_additional_seed_fail_closed(miniature, tmp_path, monkeypatch):
    root, _, _, _ = miniature
    with pytest.raises(ValueError, match='outside immutable collection'):
        dataset_for(miniature, 42, split_artifact_root=root / 'derived', prepare_split=True)
    with pytest.raises(ValueError, match='qualified seed'):
        dataset_for(miniature, 1, prepare_split=True)
    def impossible(*args, **kwargs):
        raise ConfigurationError('Research validation partition missing classes')
    monkeypatch.setattr(source, 'create_split_manifest', impossible)
    external = tmp_path / 'splits'
    with pytest.raises(ConfigurationError, match='missing classes'):
        dataset_for(miniature, 42, split_artifact_root=external, prepare_split=True)
    assert not external.exists()


def test_factory_resolves_default_worker_seed(miniature):
    root, options, _, _ = miniature
    cfg = {'dataset': {'name': 'ciciomt2024', 'params': dict(options, collection_root=root,
           split_seed=None, flatten=False)}, 'seed_roles': {'split': None}}
    with _instantiate_dataset(cfg, 4) as dataset:
        assert dataset.registration.seed == 4
    cfg['seed_roles']['split'] = 3
    with _instantiate_dataset(cfg, 4) as dataset:
        assert dataset.registration.seed == 3
    cfg['dataset']['params']['prepare_split'] = True
    with pytest.raises(ConfigurationError, match='parent experiment service'):
        _instantiate_dataset(cfg, 4)


def test_committed_checkpoint_metadata(miniature, tmp_path):
    with dataset_for(miniature, 42, split_artifact_root=tmp_path / 'splits', prepare_split=True) as ds:
        stats = ds.registered_normalization()
        metadata = dict(split_manifest_sha256=manifest_hash(ds.registered_split),
                        feature_names=list(stats.feature_names), normalization_version=stats.version,
                        normalization_mean=stats.mean.tolist(), normalization_std=stats.std.tolist())
        ds.registration.verify_checkpoint_binding(metadata, 'sequence')
        for field, value in (('split_manifest_sha256', '0'*64), ('normalization_mean', [0]*6),
                             ('normalization_std', [0]*6)):
            with pytest.raises(ValueError, match='committed'):
                ds.registration.verify_checkpoint_binding(dict(metadata, **{field: value}), 'sequence')
        ds.registered_split['train_ids'].reverse()
        with pytest.raises(ConfigurationError, match='Registered split identity'):
            create_split_manifest(ds, ds.raw_arrays()[1], 42)


def test_group_split_rejects_missing_class_support():
    # One attack-bearing group cannot be represented in all three partitions.
    labels = np.zeros(100, dtype=np.int64)
    labels[0] = 1
    dataset = SimpleNamespace(group_ids=tuple(str(i) for i in range(100)),
                              classes=('benign', 'attack'), require_explicit_normalization=True)
    with pytest.raises(ConfigurationError, match='missing a class|missing classes'):
        create_split_manifest(dataset, labels, 42)


def test_hydra_seed_configuration(miniature, monkeypatch, tmp_path):
    hydra = pytest.importorskip('hydra')
    from main import _action
    from runtime.experiment import ExperimentStore

    root, _, _, _ = miniature
    monkeypatch.setenv('CICIOMT2024_ROOT', str(root))
    experiment = tmp_path / 'new-experiment'
    with hydra.initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / 'configs'), version_base=None):
        config = hydra.compose(config_name='config', overrides=[
            'action=prepare_splits', 'budget=smoke', 'gpu=cpu',
            'seeds=[31,32]', 'seed_roles.split=42',
            'experiment_dir=' + str(experiment),
        ])
    cfg = OmegaConf.to_container(config, resolve=True)
    assert 'split_artifact_root' not in cfg['dataset']['params']
    assert 'split_receipts' not in cfg['dataset']['params']
    _action(config)
    store = ExperimentStore(experiment, dataset='ciciomt2024')
    assert set(store.read()['splits']) == {'42'}
    record = store.require_prepared_split(42)
    assert record['origin'] == 'additional'
    assert not list((experiment / 'checkpoints').rglob('*.pt'))
    with _instantiate_dataset(dict(cfg, experiment_dir=str(experiment)), 31) as dataset:
        assert dataset.registration.receipt_sha256 == record['receipt_sha256']


def test_retired_preprocessing_has_no_configuration():
    config_dir = Path(__file__).resolve().parents[1] / 'configs'
    default = OmegaConf.load(config_dir / 'config.yaml')
    assert all(not isinstance(entry, dict) or 'preprocessing' not in entry
               for entry in OmegaConf.to_container(default.defaults))
    assert not list((config_dir / 'preprocessing').glob('*.yaml'))
    assert 'preprocessing' not in default


def test_current_default_config_uses_registered_schema(monkeypatch, tmp_path):
    hydra = pytest.importorskip('hydra')
    from main import _action
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('CICIOMT2024_ROOT', str(tmp_path / 'not-opened'))
    config_dir = Path(__file__).resolve().parents[1] / 'configs'
    assert not (config_dir / 'dataset/ciciomt2024_provenance.yaml').exists()
    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base=None):
        for model, flatten in [('mlp', True), ('random_forest', True), ('cnn', False),
                               ('lstm', False), ('transformer', False), ('jmila_surrogate', True)]:
            cfg = hydra.compose(config_name='config', overrides=[f'model={model}', 'seed_roles.split=3'])
            params = OmegaConf.to_container(cfg.dataset.params, resolve=True)
            assert cfg.dataset.name == 'ciciomt2024'
            assert 'preprocessing' not in cfg
            # These are active held operation bounds, not clean representation ranges.
            assert OmegaConf.to_container(cfg.dataset.clip_ranges) == {
                'WIN': [0., 65535.], 'TTL': [0., 255.], 'PL': [0., 1500.], 'IAT': [0., 1.e6]}
            assert params['collection_root'] == str(tmp_path / 'not-opened')
            assert params['split_seed'] == 3 and params['task_mode'] == 'multiclass'
            assert params['group_column'] == 'Group_ID' and params['require_explicit_normalization']
            assert 'path' not in params and params['flatten'] is None
            assert cfg.model.requires_flatten is flatten
            assert 'num_classes' not in cfg.model
    # The CLI guard must deny the retired action before discovery or output writes.
    for name in ('ciciomt2024', 'ciciot2023'):
        retired = OmegaConf.create({'dataset': {'name': name}, 'action': 'preprocess'})
        with pytest.raises(ConfigurationError, match='REGISTERED_PHYSICAL_PREPROCESSING_HOLD'):
            _action(retired)
    assert not (tmp_path / 'runs').exists()
