"""Registered, read-only clean traffic views for the curated CICIoMT2024 corpus.

A selected flow is not a complete recording context and does not authorize
native generation. The original source identities travel with each occurrence.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
from typing import Iterator
import weakref

import numpy as np
import sklearn

from ciciomt_evidence.frozen import frozen
from ciciomt_evidence import capture
from ciciomt_evidence.clean_input import selected_capture, prepare_clean_representation
from ciciomt_evidence.source_view import CanonicalWindow
from core.exceptions import ConfigurationError
from core.packet_schema import CICIOMT2024_FIELDS, CICIOMT2024_PAD_VALUES
from core.provenance import (create_split_manifest, load_split_manifest, manifest_hash,
                             split_indices, validate_split_manifest)
from .base import NormalizationStats
from .feature_evidence import FeatureEvidence
from .pcap_collection import (Collection, Record, checked_path, header_parser,
                              pinned, read_json, require, sha)

REGISTRATION_PATH = Path(__file__).with_name('ciciomt2024_registration.json')
PARTITIONS = ('train', 'validation', 'test')
OCCUPANCY_POLICY = 'valid_mask; padding excluded; occupied non-TCP sentinels retained; applicability separate'


def ordered_ids_digest(ids):
    """The collection's committed digest uses raw, ordered 32-byte stable IDs."""
    digest = hashlib.sha256()
    for sid in ids:
        require(isinstance(sid, str) and len(sid) == 64, 'stable ID format')
        raw = bytes.fromhex(sid)
        require(raw.hex() == sid, 'stable ID format')
        digest.update(raw)
    return digest.hexdigest()


def conversation_group_id(key):
    """Exact group identity defined by the accepted selection policy."""
    encoded = json.dumps(['ciciomt2024-conversation-key-v1', key], sort_keys=True,
                         separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


class RegisteredData:
    """Resolve the accepted data and split commitments outside the repository."""

    def __init__(self, root, seed, artifact_root=None, receipts=None, prepare=False):
        self.root = Path(root)
        require(self.root.is_absolute(), 'collection_root must be an absolute path')
        self.root = self.root.resolve()
        require(type(seed) is int and 0 <= seed < 2**32 - 1, 'split seed must allow seed + 1 in uint32')
        self.seed = seed
        self.pins = read_json(REGISTRATION_PATH)
        self.qualified = str(seed) in self.pins['splits']['sequence']
        require(self.qualified == (str(seed) in self.pins['splits']['flat']), 'incomplete qualified seed')
        require(type(prepare) is bool, 'prepare_split must be boolean')
        self.prepare = prepare
        self.receipt_sha256 = None
        self.artifact_dir = None
        if self.qualified:
            require(not prepare, 'qualified seed artifacts must be reused')
        else:
            require(artifact_root is not None, 'additional seed requires external split_artifact_root')
            root_path = Path(artifact_root)
            require(root_path.is_absolute(), 'split_artifact_root must be absolute')
            root_path = root_path.resolve()
            require(not root_path.is_relative_to(self.root) and not self.root.is_relative_to(root_path),
                    'split artifacts must be outside immutable collection')
            self.artifact_dir = root_path / self.pins['dataset_manifest_sha256'] / f'seed-{seed}'
            require(self.artifact_dir.resolve() == self.artifact_dir, 'split artifact directory symlink')
            if not prepare:
                expected = {str(k): v for k, v in (receipts or {}).items()}.get(str(seed))
                require(isinstance(expected, str) and len(expected) == 64, 'additional seed requires committed receipt SHA-256')
                self._load_receipt(expected)
            else:
                require(not self.artifact_dir.exists(), 'additional seed already exists or incomplete; never overwrite')
        d = read_json(self.product('manifests/DATASET_MANIFEST.json', 'dataset_manifest_sha256'))
        m = read_json(self.product('manifests/PCAP_COLLECTION.json', 'collection_sha256'))
        ir = read_json(self.product('qualification/lookup/INDEX_RECEIPT.json', 'index_receipt_sha256'))
        require(d['collection_manifest_path'] == 'manifests/PCAP_COLLECTION.json' and
                d['collection_manifest_sha256'] == ir['collection_sha256'] == self.pins['collection_sha256'] and
                d['selection_db_sha256'] == m['selection_db_sha256'] == ir['selection_sha256'] == self.pins['selection_sha256'] and
                d['ordered_stable_ids_sha256'] == m['ordered_stable_ids_sha256'] == self.pins['ordered_stable_ids_sha256'] and
                d['parquet_sha256'] == self.pins['parquet_sha256'] and
                d['totals']['flows'] == m['totals']['flows'] == ir['rows'] == self.pins['rows'] and
                d['totals']['records'] == m['totals']['records'] == ir['records'] == self.pins['records'],
                'registered dataset/collection/index identity')
        require((d['id_column'], d['group_column'], d['label_column'], d['feat_pad_column']) ==
                ('Index', 'Group_ID', 'LABEL', 'FEAT_PAD'), 'registered dataset schema')
        self.parquet = self.product(d['parquet_path'], 'parquet_sha256')

    def product(self, relative, key):
        return pinned(checked_path(self.root, relative), self.pins[key])

    def _load_receipt(self, expected):
        receipt = read_json(pinned(checked_path(self.artifact_dir, 'receipt.json'), expected))
        require(receipt['version'] == 1 and receipt['seed'] == self.seed and
                receipt['dataset_manifest_sha256'] == self.pins['dataset_manifest_sha256'] and
                receipt['parquet_sha256'] == self.pins['parquet_sha256'] and
                set(receipt['layouts']) == {'flat', 'sequence'}, 'additional seed receipt identity')
        for layout, pins in receipt['layouts'].items():
            self.pins['splits'][layout][str(self.seed)] = pins
        self.receipt_sha256 = expected

    def _split_file(self, layout, filename, key):
        pin = self.pins['splits'][layout][str(self.seed)][key]
        if self.qualified:
            return pinned(checked_path(self.root, f'qualification/splits/{layout}/seed-{self.seed}/{filename}'), pin)
        return pinned(checked_path(self.artifact_dir, f'{layout}/{filename}'), pin)

    def prepare_artifacts(self, dataset, labels):
        """Commit one audited membership and one fit, represented in both layouts.

        Explicit preparation only. A receipt is written last; an incomplete
        directory is never silently reused, repaired, or overwritten.
        """
        require(self.prepare and not self.qualified, 'explicit additional seed preparation required')
        layout = 'flat' if dataset.flatten else 'sequence'
        counterpart = 'sequence' if dataset.flatten else 'flat'
        reference = self.pins['splits'][layout]['1']
        # Bind the actual loaded IDs, groups, labels and transform to accepted seed 1.
        load_split_manifest(pinned(checked_path(self.root, f'qualification/splits/{layout}/seed-1/split_manifest.json'),
                                   reference['manifest_file_sha256']), dataset, labels, 1,
                            expected_hash=reference['manifest_hash'])
        manifest = create_split_manifest(dataset, labels, self.seed)
        validate_split_manifest(manifest, labels, dataset)
        train = split_indices(manifest, dataset, 'train')
        raw, _ = dataset.raw_arrays()
        stats = dataset._compute_normalization(raw[train], valid_mask=dataset.valid_mask[train])
        other = deepcopy(manifest)
        other['identity']['transformation']['flatten'] = not dataset.flatten
        digests = {part: ordered_ids_digest(manifest[part + '_ids']) for part in PARTITIONS}
        receipt = dict(version=1, seed=self.seed, dataset_manifest_sha256=self.pins['dataset_manifest_sha256'],
                       parquet_sha256=self.pins['parquet_sha256'], sklearn_version=sklearn.__version__,
                       numpy_version=np.__version__, layouts={})
        # Recheck at the write boundary, not just during registration. Existing
        # directories/files (including hardlinks) are never opened for writing.
        require(self.artifact_dir.resolve() == self.artifact_dir and
                not self.artifact_dir.is_relative_to(self.root) and
                not self.root.is_relative_to(self.artifact_dir),
                'split artifacts must be outside immutable collection')
        self.artifact_dir.mkdir(parents=True, exist_ok=False)
        for name, split in ((layout, manifest), (counterpart, other)):
            folder = self.artifact_dir / name
            folder.mkdir()
            mh = manifest_hash(split)
            mean, std = stats.mean[:6], stats.std[:6]
            if name == 'flat':
                mean, std = np.tile(mean, 20), np.tile(std, 20)
            payload = dict(mean=mean.tolist(), std=std.tolist(), version=stats.version,
                           feature_names=list(stats.feature_names), split_manifest_hash=mh,
                           fit_membership_sha256=digests['train'], seed=self.seed, layout=name,
                           fit_scope='train_partition_only', occupancy=OCCUPANCY_POLICY)
            hashes = {}
            for filename, key, content in (('split_manifest.json', 'manifest_file_sha256', split),
                                           ('normalization.json', 'normalization_sha256', payload)):
                path = folder / filename
                with path.open('x', encoding='utf-8') as stream:
                    json.dump(content, stream, sort_keys=True, indent=2, allow_nan=False)
                hashes[key] = sha(path)
            receipt['layouts'][name] = dict(hashes, manifest_hash=mh, training_ids_sha256=digests['train'],
                                             ordered_partition_ids_sha256=digests)
        path = self.artifact_dir / 'receipt.json'
        with path.open('x', encoding='utf-8') as stream:
            json.dump(receipt, stream, sort_keys=True, indent=2, allow_nan=False)
        self._load_receipt(sha(path))

    def manifest_digest(self, layout):
        return self.pins['splits'][layout][str(self.seed)]['manifest_hash']

    def verify_checkpoint_binding(self, metadata, layout):
        """Check serialized provenance and exact float32 statistics, never load a model."""
        pins = self.pins['splits'][layout][str(self.seed)]
        stats = self._statistics(layout, pins)
        require(metadata.get('split_manifest_sha256') == pins['manifest_hash'] and
                tuple(metadata.get('feature_names', ())) == stats.feature_names and
                metadata.get('normalization_version') == stats.version,
                'checkpoint differs from committed split or normalization schema')
        for name in ('mean', 'std'):
            actual = np.asarray(metadata.get('normalization_' + name), dtype=np.float32)
            expected = getattr(stats, name)
            require(actual.shape == expected.shape and actual.tobytes() == expected.tobytes(),
                    'checkpoint differs from committed normalization ' + name)

    def normalization_path(self, layout):
        return self._split_file(layout, 'normalization.json', 'normalization_sha256')

    def bind(self, dataset, labels):
        """Use the existing manifest verifier; compare layouts by actual ordered IDs."""
        ids = dataset.sample_ids
        require(len(ids) == len(set(ids)) == self.pins['rows'] and
                ordered_ids_digest(ids) == self.pins['ordered_stable_ids_sha256'],
                'registered ordered sample IDs')
        layout = 'flat' if dataset.flatten else 'sequence'
        counterpart = 'sequence' if dataset.flatten else 'flat'
        current_pins = self.pins['splits'][layout][str(self.seed)]
        path = self._split_file(layout, 'split_manifest.json', 'manifest_file_sha256')
        manifest = load_split_manifest(path, dataset, labels, self.seed,
                                       expected_hash=current_pins['manifest_hash'])
        validate_split_manifest(manifest, labels, dataset)
        other = read_json(self._split_file(counterpart, 'split_manifest.json', 'manifest_file_sha256'))
        other_pins = self.pins['splits'][counterpart][str(self.seed)]
        expected_identity = dict(manifest['identity'])
        expected_identity['transformation'] = dict(expected_identity['transformation'],
                                                    flatten=not dataset.flatten)
        require(other['seed'] == self.seed and other['version'] == manifest['version'] and
                manifest_hash(other) == other_pins['manifest_hash'] and other['identity'] == expected_identity and
                other['split_policy'] == manifest['split_policy'],
                'other layout identity')
        for part in PARTITIONS:
            members = manifest[part + '_ids']
            require(members == other[part + '_ids'] and
                    ordered_ids_digest(members) == current_pins['ordered_partition_ids_sha256'][part] ==
                    other_pins['ordered_partition_ids_sha256'][part], 'ordered layout membership ' + part)
        stats = self._statistics(layout, current_pins)
        other_stats = self._statistics(counterpart, other_pins)
        require(stats.mean[:6].tobytes() == other_stats.mean[:6].tobytes() and
                stats.std[:6].tobytes() == other_stats.std[:6].tobytes(),
                'cross-layout registered statistics')
        indices = {part: split_indices(manifest, dataset, part) for part in PARTITIONS}
        for values in indices.values():
            values.setflags(write=False)
        return manifest, stats, indices

    def _statistics(self, layout, pins):
        payload = read_json(self.normalization_path(layout))
        require(payload['split_manifest_hash'] == pins['manifest_hash'] and
                payload['fit_membership_sha256'] == pins['training_ids_sha256'] == pins['ordered_partition_ids_sha256']['train'] and
                payload['seed'] == self.seed and payload['layout'] == layout and
                payload['fit_scope'] == 'train_partition_only' and payload['occupancy'] == OCCUPANCY_POLICY and
                tuple(payload['feature_names']) == CICIOMT2024_FIELDS and
                payload['version'] == 'sequence-parquet-2.0', 'registered statistics binding')
        width = 120 if layout == 'flat' else 6
        mean = np.asarray(payload['mean'], dtype=np.float32)
        std = np.asarray(payload['std'], dtype=np.float32)
        require(mean.shape == std.shape == (width,) and np.isfinite(mean).all() and
                np.isfinite(std).all() and np.all(std >= np.float32(1e-12)), 'registered statistics domain')
        if layout == 'flat':
            require(mean.tobytes() == np.tile(mean[:6], 20).tobytes() and
                    std.tobytes() == np.tile(std[:6], 20).tobytes(), 'flat statistics topology')
        stats = NormalizationStats(mean, std, CICIOMT2024_FIELDS, payload['version'])
        # Immutable byte-backed arrays cannot be made writable by setflags().
        object.__setattr__(stats, 'mean', np.frombuffer(stats.mean.tobytes(), dtype=np.float32))
        object.__setattr__(stats, 'std', np.frombuffer(stats.std.tobytes(), dtype=np.float32))
        return stats

    def normalization_binding(self, dataset):
        """Resolve prospective statistics and exact training membership from pins."""
        require(dataset.registration is self, 'registered dataset identity')
        layout = 'flat' if dataset.flatten else 'sequence'
        manifest = dataset.committed_split_manifest()
        pins = self.pins['splits'][layout][str(self.seed)]
        train_digest = ordered_ids_digest(manifest['train_ids'])
        require(train_digest == pins['training_ids_sha256'] and
                manifest_hash(manifest) == pins['manifest_hash'], 'registered training membership')
        stats = self._statistics(layout, pins)
        current = dataset.registered_normalization()
        require(stats.mean.tobytes() == current.mean.tobytes() and
                stats.std.tobytes() == current.std.tobytes(), 'registered normalization substitution')
        raw = self.normalization_path(layout).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == pins['normalization_sha256'],
                'registered normalization bytes')
        return raw, dict(dataset_manifest_sha256=self.pins['dataset_manifest_sha256'],
                         seed=self.seed, layout=layout, split_manifest_hash=pins['manifest_hash'],
                         training_ids_sha256=train_digest, normalization_sha256=pins['normalization_sha256'],
                         additional_seed_receipt_sha256=self.receipt_sha256)

    def open_collection(self):
        return Collection(self.root, self.pins['collection_sha256'], self.pins['index_receipt_sha256'])


class CuratedSource:
    """Own one lazy collection handle shared by all subsets of a dataset."""

    def __init__(self, dataset, registration):
        self.dataset = weakref.ref(dataset)
        self.registration = registration
        self.sample_ids = dataset.sample_ids
        self.group_ids = dataset.group_ids
        self.collection = None
        self._feature_evidence = None
        self.closed = False
        self.by_id = None

    def open(self):
        require(not self.closed, 'curated source closed')
        if self.collection is None:
            self.collection = self.registration.open_collection()
        return self.collection

    def feature_evidence(self):
        """Explicit feature-space backend; absent opt-in retains PCAP decoding."""
        require(not self.closed, 'curated source closed')
        directory = os.environ.get('CICIOMT2024_FEATURE_EVIDENCE_ROOT')
        if not directory:
            return None
        if self._feature_evidence is None:
            self._feature_evidence = FeatureEvidence(directory, self.registration)
        return self._feature_evidence

    def close(self):
        self.closed = True
        if self._feature_evidence is not None:
            self._feature_evidence.close()
            self._feature_evidence = None
        if self.collection is not None:
            self.collection.close()
            self.collection = None

    def row_for_id(self, sid):
        require(not self.closed, 'curated source closed')
        # The array identity was verified at bind; no occurrence read is needed.
        if self.by_id is None:
            self.by_id = {sid: row for row, sid in enumerate(self.sample_ids)}
        require(isinstance(sid, str) and sid in self.by_id, 'stable ID not present')
        return self.by_id[sid]

    def flow(self, row, reference_digest=None):
        require(not self.closed, 'curated source closed')
        require(type(row) is int and 0 <= row < len(self.sample_ids), 'raw source row range')
        return SelectedFlow(self, row, self.sample_ids[row], self.group_ids[row], reference_digest)


@dataclass(frozen=True)
class SelectedFlow:
    """One stable-ID source descriptor; constructing it does not read packets."""
    source: CuratedSource
    row: int
    sample_id: str
    group_id: str
    reference_digest: str | None = None

    def _metadata(self):
        collection = self.source.open()
        require(collection.row_for_id(self.sample_id) == self.row, 'Parquet/registry row alignment')
        metadata = collection.flow_metadata(self.row)
        require(metadata['stable_source_id'].hex() == self.sample_id and
                metadata['group_hash'].hex() == self.group_id and
                metadata['observed_count'] > 0, 'registered flow identity')
        return collection, metadata

    def iter_records(self) -> Iterator[Record]:
        """Stream the complete selected membership, including cross-shard suffixes.

        Full consumption is necessary to verify the final count, time and size.
        This is a target-flow view, never a whole curated-family context proof.
        """
        collection, metadata = self._metadata()
        count = size = 0
        last = None
        for record in collection.iter_records(self.row):
            src, ordinal, _, timestamp, _, _, raw = record
            if count == 0:
                require((collection.shards[src]['source_sha256'], ordinal, timestamp) ==
                        (metadata['original_source_hash'].hex(), metadata['first_ordinal'], metadata['first_us']),
                        'registered source anchor')
            require(last is None or 0 <= timestamp - last <= frozen.IDLE_US, 'complete flow chronology')
            require(count < metadata['observed_count'], 'unexpected additional occurrence')
            last = timestamp
            count += 1
            size += 16 + len(raw)
            yield record
        require((count, last, size) == (metadata['observed_count'], metadata['last_us'], metadata['record_bytes']),
                'complete flow count/time/extent')

    def _decoded(self):
        key = None
        headers = {}
        for position, record in enumerate(self.iter_records()):
            _, _, offset, timestamp, header, record_header, frame = record
            if header not in headers:
                observed = capture.parse(header, 'registered-clean-header', 'source')
                headers[header] = observed, header_parser(header)
            observed, parser = headers[header]
            seconds, fraction, caplen, origlen = parser.unpack(record_header)
            raw = capture.Record(position, seconds, fraction, observed.resolution,
                                 caplen, origlen, frame, offset)
            require(caplen == origlen == len(frame) and caplen <= observed.snaplen,
                    'clean capture truncation or geometry')
            require(raw.canonical_us == raw.exact_us == timestamp, 'clean capture clock precision')
            packet = frozen.decode_frame(frozen.Frame(record[3], position, record[-1]))
            if isinstance(packet, frozen.Issue):
                raise ValueError(f'HOLD: curated flow wire domain at position {position}: '
                                 f'{packet.category}/{packet.reason}')
            require(isinstance(packet, frozen.Packet), 'curated flow wire domain')
            if key is None:
                key = packet.bidirectional_key
                require(conversation_group_id(key) == self.group_id, 'canonical group identity')
            require(packet.bidirectional_key == key, 'mixed canonical flow key')
            yield packet

    def canonical_window(self) -> CanonicalWindow:
        """Compare a complete streamed clean flow to its registered feature row."""
        dataset = self.source.dataset()
        require(dataset is not None and dataset.registration is self.source.registration and
                dataset.sample_ids[self.row] == self.sample_id and
                dataset.group_ids[self.row] == self.group_id, 'clean feature identity unavailable')
        expected = self.reference_digest
        if dataset._canonical is not None:
            live = clean_reference_digest(dataset._canonical[self.row], dataset.valid_mask[self.row])
            require(expected is None or expected == live, 'bound clean reference changed')
            expected = live
        require(expected is not None, 'clean feature row unavailable')
        rows = frozen.flow_rows(self._decoded())
        row = next(rows, None)
        require(row is not None and next(rows, None) is None, 'natural flow membership')
        window = frozen.to_model_window(row, pad_values=CICIOMT2024_PAD_VALUES)
        stats = dataset.registered_normalization()
        reference = CanonicalWindow(window.physical, window.occupied, window.applicable,
                                    mean=stats.mean, std=stats.std)
        require(clean_reference_digest(reference.physical, reference.occupied) == expected and
                np.array_equal(reference.occupied, dataset.valid_mask[self.row]),
                'clean physical64/occupancy parity')
        return reference

    def normalization_binding(self):
        dataset = self.source.dataset()
        require(not self.source.closed and dataset is not None and
                dataset.sample_ids[self.row] == self.sample_id and
                dataset.group_ids[self.row] == self.group_id, 'registered source identity')
        raw, binding = self.source.registration.normalization_binding(dataset)
        manifest = dataset.committed_split_manifest()
        partitions = [part for part in PARTITIONS if self.sample_id in manifest[part + '_ids']]
        require(len(partitions) == 1, 'registered partition membership')
        return raw, dict(binding, sample_id=self.sample_id, group_id=self.group_id,
                         partition=partitions[0])

    def clean_input(self, method, *, endpoint, scratch_dir=None):
        """Prepare a bounded clean representation for inspection, not generation."""
        window = self.canonical_window()
        _, binding = self.normalization_binding()
        prepared = prepare_clean_representation(selected_capture(self, scratch_dir=scratch_dir), method, endpoint)
        return replace(prepared, evidence=dict(prepared.evidence, registered_source=binding,
                                               clean_window=window.receipt()))

    def native_input(self, method):
        """No production native representation is authorized by source parity."""
        if method in ('deepred', 'mirage'):
            reason = 'COMPLETE_CONTEXT_AND_NATIVE_PCAP_AUTHORITY_MISSING'
        elif method in ('tantra', 'problem_space_dummy'):
            reason = 'MAPPING_PHYSICAL_CORRESPONDENCE_AND_AUTHORITY_MISSING'
        else:
            raise ConfigurationError('Unknown problem-space method ' + str(method))
        raise ConfigurationError(f'REAL_ADMISSION_HOLD: {reason}')


def clean_reference_digest(physical, occupied):
    """Commit exact float64 row and Boolean occupancy; no inverse normalization."""
    require(physical.dtype == np.float64 and physical.shape == (20, 6) and
            occupied.dtype == np.bool_ and occupied.shape == (20,), 'clean reference layout')
    return hashlib.sha256(physical.tobytes() + occupied.tobytes()).hexdigest()


class RawSourceView:
    """Row-aligned, lazy batch/selection view, not a list of native attack inputs."""

    def __init__(self, source, rows=None, reference_digests=None):
        self.source = source
        self.rows = range(len(source.sample_ids)) if rows is None else rows
        self.reference_digests = reference_digests
        require(reference_digests is None or len(reference_digests) == len(self.rows),
                'clean reference count')

    def bind_reference(self, physical, occupied, sample_ids):
        """Verify the selected rows before releasing the full feature cache.

        Only per-row commitments are retained; the caller owns the selected
        physical reference already needed by evaluation. Selection and slicing
        preserve commitment order. A released, unbound view cannot be rebound.
        """
        dataset = self.source.dataset()
        require(not self.source.closed and dataset is not None and
                dataset._canonical is not None and dataset.registration is self.source.registration,
                'clean feature row unavailable')
        dataset.committed_split_manifest()
        dataset.registered_normalization()
        physical, occupied = np.asarray(physical), np.asarray(occupied)
        n = len(self)
        shape = (n, 120) if dataset.flatten else (n, 20, 6)
        require(physical.shape == shape and physical.dtype == np.float64 and
                occupied.shape == (n, 20) and occupied.dtype == np.bool_, 'clean reference batch layout')
        require(tuple(sample_ids) == tuple(self.source.sample_ids[i] for i in self.rows),
                'clean reference ordered IDs')
        values = physical.reshape(n, 20, 6)
        digests = []
        for i, row in enumerate(self.rows):
            require(dataset.sample_ids[row] == self.source.sample_ids[row] and
                    dataset.group_ids[row] == self.source.group_ids[row], 'clean reference row identity')
            digest = clean_reference_digest(values[i], occupied[i])
            require(digest == clean_reference_digest(dataset._canonical[row], dataset.valid_mask[row]),
                    'clean reference physical64/occupancy mismatch')
            digests.append(digest)
        return RawSourceView(self.source, self.rows, tuple(digests))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return RawSourceView(self.source, self.rows[index],
                                 None if self.reference_digests is None else self.reference_digests[index])
        if isinstance(index, (int, np.integer)) and not isinstance(index, (bool, np.bool_)):
            if not 0 <= int(index) < len(self):
                raise IndexError('raw source index range')
            return self.source.flow(int(self.rows[int(index)]),
                                    None if self.reference_digests is None else self.reference_digests[int(index)])
        raise TypeError('Use select() for ordered, noncontiguous raw source subsets')

    def select(self, indices):
        values = np.asarray(indices)
        require(values.ndim == 1 and (values.size == 0 or values.dtype.kind in 'iu') and
                np.all(values >= 0) and np.all(values < len(self)) and
                len(np.unique(values)) == len(values), 'raw source selection indices')
        return RawSourceView(self.source, tuple(int(self.rows[int(i)]) for i in values),
                             None if self.reference_digests is None else tuple(self.reference_digests[int(i)] for i in values))

    def by_id(self, sid):
        row = self.source.row_for_id(sid)
        require(row in self.rows, 'stable ID outside selected membership')
        return self[self.rows.index(row)]

    def close(self):
        self.source.close()

    def __enter__(self):
        require(not self.source.closed, 'curated source closed')
        return self

    def __exit__(self, *args):
        self.close()


def verified_applicability(bound_view: RawSourceView, physical: np.ndarray,
                           occupied: np.ndarray, sample_ids) -> np.ndarray:
    """Independently recover original-occurrence applicability in bound row order.

    The masks are source facts, not protocol guesses or attack-provided claims.
    Calling code must bind reference rows and ordered registered IDs *before*
    releasing the dataset cache. This helper neither decodes candidate PCAPs
    nor supplies authority for changed packet membership.
    """
    if not isinstance(bound_view, RawSourceView) or bound_view.reference_digests is None:
        raise ConfigurationError('EVIDENCE_HOLD: bound registered source view required')
    values = np.asarray(physical)
    real = np.asarray(occupied)
    n = len(bound_view)
    if tuple(map(str, sample_ids)) != tuple(bound_view[i].sample_id for i in range(n)):
        raise ConfigurationError('EVIDENCE_HOLD: ordered source IDs do not match bound rows')
    if (values.dtype != np.float64 or values.size != n * 120 or
            values.shape not in ((n, 120), (n, 20, 6)) or
            real.dtype != np.bool_ or real.shape != (n, 20)):
        raise ConfigurationError('EVIDENCE_HOLD: fixed source physical64/occupancy mismatch')
    rows = values.reshape(n, 20, 6)
    applicable = np.empty((n, 20, 6), dtype=np.bool_)
    try:
        evidence = bound_view.source.feature_evidence()
    except Exception as exc:
        raise ConfigurationError(f'EVIDENCE_HOLD: feature evidence: {exc}') from exc
    for index in range(n):
        try:
            if evidence is not None:
                # Same registered physical64/occupancy row and SOURCE-derived
                # applicability as the PCAP path, in the bound stable-ID order.
                applicable[index] = evidence.row(
                    int(bound_view.rows[index]), rows[index], real[index],
                    bound_view.reference_digests[index])
            else:
                window = bound_view[index].canonical_window()
                if (not np.array_equal(window.physical.view(np.uint64), rows[index].view(np.uint64))
                        or not np.array_equal(window.occupied, real[index])):
                    raise ValueError('registered source physical/occupancy mismatch')
                applicable[index] = window.applicable
        except Exception as exc:
            raise ConfigurationError(f'EVIDENCE_HOLD: source row {index}: {exc}') from exc
    applicable.setflags(write=False)
    return applicable
