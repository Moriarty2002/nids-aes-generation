"""PCAP-derived, row-aligned clean applicability for *feature-space* research.

Generate once from the registered curated packet sources using the unchanged
canonical decoder. The cluster may then read these physical-reference digests
and exact applicability bits instead of opening the 25-GB shard PCAPs.

This is NOT a native/packet-source adapter: raw-record iteration, native inputs,
and problem-space candidate verification still require the original PCAPs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .pcap_collection import require, sha

VERSION = 1
WINDOW = (20, 6)
MASK_BYTES = 15  # 20 * 6 bits, bitorder='little', flattened C-order
REFERENCE_BYTES = 32
MANIFEST_NAME = 'feature_evidence.json'
MASK_NAME = 'applicability.bits'
REFERENCE_NAME = 'physical_occupancy.sha256'


def _dataset_identity(registration):
    pins = registration.pins
    return {
        'dataset_manifest_sha256': pins['dataset_manifest_sha256'],
        'collection_manifest_sha256': pins['collection_sha256'],
        'selection_db_sha256': pins['selection_sha256'],
        'parquet_sha256': pins['parquet_sha256'],
        'ordered_stable_ids_sha256': pins['ordered_stable_ids_sha256'],
        'rows': pins['rows'],
    }


class FeatureEvidence:
    """One read-only, population-wide applicability cache tied to registered rows."""

    def __init__(self, directory, registration):
        self.directory = Path(directory).expanduser().resolve(strict=True)
        manifest_path = self.directory / MANIFEST_NAME
        require(manifest_path.is_file(), 'feature evidence manifest missing')
        metadata = json.loads(manifest_path.read_text(encoding='utf-8'))
        require(isinstance(metadata, dict) and metadata.get('version') == VERSION and
                metadata.get('window') == [20, 6] and
                metadata.get('mask_bitorder') == 'little' and
                metadata.get('identity') == _dataset_identity(registration),
                'feature evidence dataset/schema identity')
        count = int(registration.pins['rows'])
        require(count > 0, 'feature evidence empty population')
        paths = (self.directory / MASK_NAME, self.directory / REFERENCE_NAME)
        sizes = (count * MASK_BYTES, count * REFERENCE_BYTES)
        for path, size, key in zip(paths, sizes, ('applicability_sha256', 'reference_sha256')):
            require(path.is_file() and not path.is_symlink() and path.stat().st_size == size,
                    'feature evidence dimensions ' + str(path))
            require(sha(path) == metadata.get(key), 'feature evidence bytes ' + str(path))
        self.masks = np.memmap(paths[0], dtype=np.uint8, mode='r', shape=(count, MASK_BYTES))
        self.references = np.memmap(paths[1], dtype=np.uint8, mode='r', shape=(count, REFERENCE_BYTES))
        self.count = count

    def row(self, index, physical, occupied, expected_digest):
        """Return 120 source-derived applicability bits for one already-bound row.

        The physical+occupancy fingerprint is computed from the *original*
        float64 data (never by reversing normalized float32 features).
        """
        from .ciciomt2024_source import clean_reference_digest

        require(type(index) is int and 0 <= index < self.count, 'feature evidence row range')
        digest = clean_reference_digest(physical, occupied)
        saved = self.references[index].tobytes().hex()
        require(digest == expected_digest == saved, 'feature evidence clean physical/occupancy parity')
        bits = np.unpackbits(np.asarray(self.masks[index]), bitorder='little').reshape(WINDOW)
        applicable = np.asarray(bits, dtype=np.bool_)
        require(not np.any(applicable & ~occupied[:, None]),
                'feature evidence applicable padded packet')
        return applicable

    def close(self):
        for name in ('masks', 'references'):
            value = getattr(self, name, None)
            if isinstance(value, np.memmap):
                value._mmap.close()
            setattr(self, name, None)


def export_feature_evidence(dataset, directory, *, progress_every=10_000):
    """One-time FULL registered population export, not a split or smoke subset.

    Uses SelectedFlow.canonical_window(), including the complete source
    membership/chronology verification and the canonical PCAP decoder. The
    generated applicability is *not* inferred from WIN/FLG values in Parquet.
    Publication of the final manifest occurs only after complete validation.
    """
    from .ciciomt2024_source import clean_reference_digest

    reg = getattr(dataset, 'registration', None)
    source = getattr(dataset, 'raw_traffic', None)
    require(reg is not None and source is not None and getattr(dataset, '_canonical', None) is not None,
            'registered full source dataset required for feature evidence export')
    require(not dataset.flatten and len(dataset) == reg.pins['rows'],
            'feature evidence export requires complete sequence population')
    require(not getattr(reg, 'prepare', False), 'feature evidence must not prepare split artifacts')
    destination = Path(directory).expanduser().absolute()
    require(destination != reg.root and not destination.is_relative_to(reg.root) and
            not reg.root.is_relative_to(destination),
            'feature evidence directory must be outside immutable collection')
    destination.mkdir(parents=True, exist_ok=False)
    masks_path = destination / MASK_NAME
    refs_path = destination / REFERENCE_NAME
    count = len(dataset)
    with masks_path.open('xb') as masks, refs_path.open('xb') as references:
        for row in range(count):
            # Always use the actual shard PCAPs here; export never reads itself.
            canonical = source[row].canonical_window()
            reference = clean_reference_digest(canonical.physical, canonical.occupied)
            require(reference == clean_reference_digest(dataset._canonical[row], dataset.valid_mask[row]),
                    'feature evidence export physical parity')
            bits = np.asarray(canonical.applicable, dtype=np.bool_)
            require(bits.shape == WINDOW and not np.any(bits & ~canonical.occupied[:, None]),
                    'feature evidence export applicability/occupancy')
            masks.write(np.packbits(bits.reshape(-1), bitorder='little').tobytes())
            references.write(bytes.fromhex(reference))
            if progress_every and ((row + 1) % progress_every == 0 or row + 1 == count):
                print(f'Feature source evidence: {row + 1}/{count} registered rows', flush=True)
    require(masks_path.stat().st_size == count * MASK_BYTES and
            refs_path.stat().st_size == count * REFERENCE_BYTES,
            'feature evidence export payload extent')
    manifest = {
        'version': VERSION,
        'window': list(WINDOW),
        'mask_bitorder': 'little',
        'identity': _dataset_identity(reg),
        'applicability_sha256': sha(masks_path),
        'reference_sha256': sha(refs_path),
        'source': 'complete registered canonical PCAP decode; first 20 occupied packet positions',
        'scope': 'feature_space_only; native/problem_space still requires shard PCAPs',
    }
    # Manifest is the completion marker; incomplete exports must never be used.
    (destination / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n',
                                             encoding='utf-8')
    return manifest
