"""Saved physical seeds for separately evaluated, surrogate-only Pointwise refinement.

This cache intentionally excludes RF predictions. Candidates stay bound to the
same registered source records, split, and independent surrogate learned state.
The ordinary independent evaluator remains the only admission/scoring authority.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


SOURCES = frozenset({'a2pm', 'nids_gan'})
FORMAT = 'pointwise_saved_physical_seeds_v1'


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_clean(clean: np.ndarray) -> str:
    if clean.dtype != np.float64 or not clean.flags.c_contiguous:
        raise ValueError('Saved seeds require contiguous authoritative float64 source')
    digest = hashlib.sha256()
    digest.update(json.dumps(clean.shape).encode())
    for start in range(0, len(clean), 256):
        digest.update(clean[start:start + 256].tobytes())
    return digest.hexdigest()


def _rows(ids, labels, admitted, queries, n):
    ids = np.asarray(ids, dtype='U64')
    labels = np.asarray(labels)
    admitted = np.asarray(admitted)
    queries = np.asarray(queries)
    if (ids.shape != (n,) or labels.shape != (n,) or admitted.shape != (n,)
            or queries.shape != (n,) or len(set(ids.tolist())) != n
            or any(len(sid) != 64 or any(c not in '0123456789abcdef' for c in sid) for sid in ids)):
        raise ValueError('Seed rows must match unique registered source IDs')
    if admitted.dtype != np.bool_ or queries.dtype != np.int64 or np.any(queries < 0):
        raise ValueError('Seed admission or query accounting has invalid dtype/value')
    if labels.dtype.kind not in 'iu':
        raise ValueError('Seed labels must be integers')
    return ids, labels.astype(np.int64), admitted, queries


def save_seed_index(directory: Path, *, candidates: np.ndarray, clean: np.ndarray,
                    source_ids, labels, admitted, queries, method: str,
                    identity: dict) -> None:
    """Publish index after a completed generation/gate lifecycle, not RF selection.

    ``candidates.npy`` is already written by the evaluator's disk-backed sink.
    Caller publishes the entire directory only after completion.
    """
    directory = Path(directory)
    if method not in SOURCES:
        raise ValueError('Only independently qualified A2PM/NIDS-GAN seeds are supported')
    if not isinstance(identity, dict) or not all(identity.get(field) for field in
        ('experiment_id', 'split_sha256', 'target_state_sha256',
         'surrogate_state_sha256', 'normalization_sha256')):
        raise ValueError('Missing registered seed provenance')
    if (candidates.dtype != np.float64 or candidates.shape != clean.shape
            or len(candidates) != len(clean) or not np.isfinite(candidates).all()):
        raise ValueError('Seed candidates must be aligned finite physical float64')
    ids, labels, admitted, queries = _rows(source_ids, labels, admitted, queries, len(clean))
    artifact = directory / 'candidates.npy'
    if not artifact.is_file():
        raise ValueError('Completed physical sink is missing')
    metadata_path = directory / 'manifest.json'
    index_path = directory / 'rows.npz'
    if metadata_path.exists() or index_path.exists():
        raise FileExistsError('Refusing to overwrite an existing seed receipt')
    np.savez_compressed(index_path, source_ids=ids, labels=labels,
                        admitted=admitted, queries=queries)
    metadata = dict(format=FORMAT, method=method, identity=identity,
                    source_sha256=_hash_clean(clean), shape=list(clean.shape),
                    physical_sha256=_hash_file(artifact), rows_sha256=_hash_file(index_path),
                    attempted=len(clean), admitted=int(admitted.sum()),
                    generation_surrogate_inference_records=int(queries.sum()))
    metadata_path.write_text(json.dumps(metadata, sort_keys=True, indent=2) + '\n')


def load_seed_cache(directory: Path, *, clean: np.ndarray, source_ids, labels,
                    identity: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Fail closed before model queries on missing/mismatched source or learned state."""
    directory = Path(directory)
    metadata = json.loads((directory / 'manifest.json').read_text())
    if metadata.get('format') != FORMAT or metadata.get('method') not in SOURCES:
        raise ValueError('Incompatible saved Pointwise seed format or provider')
    if metadata.get('identity') != identity:
        raise ValueError('Seed experiment/split/target/surrogate/normalization identity mismatch')
    if metadata.get('source_sha256') != _hash_clean(clean):
        raise ValueError('Pointwise seed source physical float64 identity mismatch')
    physical_path, index_path = directory / 'candidates.npy', directory / 'rows.npz'
    if (_hash_file(physical_path) != metadata.get('physical_sha256')
            or _hash_file(index_path) != metadata.get('rows_sha256')):
        raise ValueError('Saved Pointwise seed payload integrity mismatch')
    candidates = np.load(physical_path, mmap_mode='r', allow_pickle=False)
    with np.load(index_path, allow_pickle=False) as rows:
        ids, y, admitted, queries = _rows(
            rows['source_ids'], rows['labels'], rows['admitted'], rows['queries'], len(clean))
    if (candidates.dtype != np.float64 or candidates.shape != clean.shape
            or not np.isfinite(candidates).all()
            or not np.array_equal(ids, np.asarray(source_ids, dtype='U64'))
            or not np.array_equal(y, np.asarray(labels, dtype=np.int64))):
        raise ValueError('Saved seeds do not match exact ordered registered source rows')
    return candidates, admitted, queries, str(metadata['method'])
