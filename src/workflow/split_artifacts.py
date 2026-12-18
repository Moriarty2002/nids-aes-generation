"""Experiment-local, fail-closed registered split preparation.

This service is the only workflow allowed to prepare a new CICIoMT2024 split.
Workers and evaluation consume only immutable experiment-registered artifacts.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping

from core.exceptions import ConfigurationError
from core.seed_roles import role_seed
from data.ciciomt2024 import SequenceParquetDataset
from data import ciciomt2024_source as registered_source
from data.pcap_collection import checked_path, pinned, read_json, sha
from runtime.experiment import ExperimentStore
from runtime.factory import _inject_dynamic_dataset_shape

_LAYOUTS = ('sequence', 'flat')
_FILES = ('split_manifest.json', 'normalization.json')


@contextmanager
def _split_claim(store: ExperimentStore, seed: int):
    # One writer for a seed; different seeds may prepare independently.
    folder = store.root / 'splits'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f'.seed-{seed}.lock').open('a+b') as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _dataset_parameters(config: Mapping[str, Any], split_seed: int) -> dict[str, Any]:
    if str(config.get('dataset', {}).get('name')) != 'ciciomt2024':
        raise ConfigurationError('Experiment-local split preparation requires registered CICIoMT2024')
    params = dict(config['dataset'].get('params') or {})
    if not params.get('collection_root'):
        raise ConfigurationError('Split preparation requires registered collection_root')
    if params.get('prepare_split') or params.get('split_artifact_root') or params.get('split_receipts'):
        raise ConfigurationError('Split artifacts and receipts are experiment-owned; remove manual preparation settings')
    if params.get('split_seed') is not None and int(params['split_seed']) != int(split_seed):
        raise ConfigurationError('Requested split role differs from dataset split_seed')
    params['split_seed'] = split_seed
    params.pop('split_artifact_root', None)
    params.pop('split_receipts', None)
    params.pop('prepare_split', None)
    return params


def _safe_roots(store: ExperimentStore, params: Mapping[str, Any]) -> Path:
    collection = Path(str(params['collection_root'])).expanduser().resolve(strict=True)
    if store.root.is_relative_to(collection) or collection.is_relative_to(store.root):
        raise ConfigurationError('Experiment split artifacts must be outside immutable dataset root')
    return collection


def _copy_qualified(root: Path, pins: Mapping[str, Any], seed: int,
                    staged_seed: Path) -> None:
    """Copy certified source bytes, never regenerate or requalify them."""
    for layout in _LAYOUTS:
        folder = staged_seed / layout
        folder.mkdir(parents=True)
        for filename, key in (('split_manifest.json', 'manifest_file_sha256'),
                              ('normalization.json', 'normalization_sha256')):
            digest = pins['splits'][layout][str(seed)][key]
            source = pinned(checked_path(root,
                f'qualification/splits/{layout}/seed-{seed}/{filename}'), digest)
            destination = folder / filename
            with destination.open('xb') as handle:
                handle.write(source.read_bytes())
            if sha(destination) != digest:
                raise ConfigurationError('Qualified split copy differs from immutable origin')
    origin = {'origin': 'qualified', 'seed': seed,
              'dataset_manifest_sha256': pins['dataset_manifest_sha256'],
              'qualification': {layout: pins['splits'][layout][str(seed)] for layout in _LAYOUTS}}
    with (staged_seed / 'qualified_origin.json').open('x', encoding='utf-8') as stream:
        json.dump(origin, stream, indent=2, sort_keys=True, allow_nan=False)


def prepare_split_seeds(store: ExperimentStore, config: Mapping[str, Any],
                        worker_seeds: list[int]) -> list[dict[str, Any]]:
    """Prepare distinct resolved split seeds once; verify and reuse otherwise.

    This must execute in the parent *before* any training workers run.
    No evaluation, attack or detector workflow calls it.
    """
    if str(config.get('dataset', {}).get('name')) != 'ciciomt2024':
        raise ConfigurationError('prepare_splits is supported only for registered CICIoMT2024')
    cfg = dict(config)
    fractions = cfg.get('data_split') or {}
    if ('policy' in fractions or
            float(fractions.get('test_fraction', .2)) != .2 or
            float(fractions.get('validation_fraction', .2)) != .2):
        raise ConfigurationError('Registered split preparation requires the fixed 0.2/0.2 strict split')
    _inject_dynamic_dataset_shape(cfg)
    planned = sorted({role_seed(cfg, 'split', seed) for seed in worker_seeds})
    pins = read_json(registered_source.REGISTRATION_PATH)
    results = []
    for seed in planned:
        if type(seed) is not int or seed < 0 or seed >= 2**32 - 1:
            raise ConfigurationError('Split seed must allow seed+1 in uint32')
        with _split_claim(store, seed):
            results.append(_prepare_one_seed(store, cfg, pins, seed))
    return results


def _prepare_one_seed(store: ExperimentStore, cfg: Mapping[str, Any],
                      pins: Mapping[str, Any], seed: int) -> dict[str, Any]:
    params = _dataset_parameters(cfg, seed)
    root = _safe_roots(store, params)
    qualified = str(seed) in pins['splits']['sequence']
    if qualified != (str(seed) in pins['splits']['flat']):
        raise ConfigurationError('Qualified split layout registration incomplete')
    artifacts_root = store.root / 'splits' / 'artifacts'
    final_dir = artifacts_root / pins['dataset_manifest_sha256'] / f'seed-{seed}'
    registry = store.read()['splits'].get(str(seed))
    if registry is not None:
        record = store.require_prepared_split(seed)
        if record['dataset_manifest_sha256'] != pins['dataset_manifest_sha256'] or (
                record['origin'] == 'qualified') != qualified:
            raise ConfigurationError('Prepared experiment split dataset/origin differs')
        # The consumer revalidates the actual dataset and all split commitments.
        loaded = _consume_existing(cfg, params, store, seed, record)
        loaded.close()
        return {'seed': seed, 'status': 'verified_reuse',
                'origin': record['origin'], 'directory': record['directory']}
    if final_dir.exists():
        raise ConfigurationError('Unregistered split directory exists; preserve evidence and HOLD')
    staging_parent = store.root / 'splits'
    staging_parent.mkdir(parents=True, exist_ok=True)
    if list(staging_parent.glob(f'.staging-split-seed-{seed}-*')):
        raise ConfigurationError('Interrupted same-seed staging directory exists; preserve evidence and HOLD')
    staging = Path(tempfile.mkdtemp(prefix=f'.staging-split-seed-{seed}-', dir=staging_parent))
    stage_dataset = staging / pins['dataset_manifest_sha256']
    stage_dataset.mkdir()
    staged_seed = stage_dataset / f'seed-{seed}'
    committed = False
    dataset = None
    try:
        if qualified:
            dataset = SequenceParquetDataset(**params)
            _copy_qualified(root, pins, seed, staged_seed)
            receipt_sha = None
        else:
            params['split_artifact_root'] = str(staging)
            params['prepare_split'] = True
            dataset = SequenceParquetDataset(**params)
            receipt_sha = dataset.registration.receipt_sha256
            if not receipt_sha:
                raise ConfigurationError('Additional seed preparation produced no receipt')
        manifest = dataset.committed_split_manifest()
        store.commit_prepared_split(manifest, staged_seed, origin='qualified' if qualified else 'additional',
                                    dataset_manifest_sha256=pins['dataset_manifest_sha256'],
                                    receipt_sha256=receipt_sha)
        committed = True
    finally:
        if dataset is not None:
            dataset.close()
        if committed:
            # Only private staging is removed; published artifacts are immutable.
            shutil.rmtree(staging)
    record = store.require_prepared_split(seed)
    return {'seed': seed, 'status': 'prepared', 'origin': record['origin'],
            'directory': record['directory']}


def _consume_existing(cfg: Mapping[str, Any], params: dict[str, Any],
                      store: ExperimentStore, seed: int, record: Mapping[str, Any]) -> SequenceParquetDataset:
    """Check actual committed membership/statistics, not just file existence."""
    if record['origin'] == 'additional':
        params['split_artifact_root'] = str(store.root / 'splits' / 'artifacts')
        params['split_receipts'] = {str(seed): record['receipt_sha256']}
    return SequenceParquetDataset(**params)
