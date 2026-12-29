"""Versioned experiment storage, immutable checkpoint identities and seed pairing.

The directory is the *location*, not the scientific identity: registered SHA-256
hashes and split/transform provenance remain independently verified at load time.
No fallback to the latest timestamp, another seed, or a legacy artifact root exists.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterator, Mapping
from uuid import uuid4

from attacks.budget_mode import training_configuration
from core.exceptions import ConfigurationError
from defenses.rf_variants import EMPIRICAL_MODES, RF_EMPIRICAL_GENERATORS
from core.provenance import _file_sha256, source_revision_sha256

_VERSION = 1
_SAFE = re.compile(r"^[a-zA-Z0-9_.-]+$")


def _part(value: Any) -> str:
    value = str(value)
    if not value or value in {'.', '..'} or not _SAFE.fullmatch(value):
        raise ConfigurationError(f"Unsafe experiment artifact path component: {value!r}")
    return value


def _digest_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def _generator_configuration_identity(config: Mapping[str, Any]) -> dict[str, Any]:
    """Hash scientific generator settings, not the relocatable artifact locator."""
    result = {key: value for key, value in training_configuration(config).items()
              if key not in {'checkpoint', 'output_dir'}}
    if isinstance(result.get('params'), Mapping):
        result['params'] = {key: value for key, value in result['params'].items()
                            if key != 'checkpoint'}
    return result


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    try:
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def create_experiment_dir(root: str | Path = 'runs') -> Path:
    """Create a collision-resistant version under the common runs directory."""
    base = Path(root).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    while True:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        candidate = base / f'experiment_{stamp}_{uuid4().hex[:8]}'
        try:
            candidate.mkdir(mode=0o750)
            return candidate
        except FileExistsError:
            continue


class ExperimentStore:
    """Single canonical registry for training, generation and frozen evaluation."""

    def __init__(self, directory: str | Path, *, dataset: str | None = None,
                 create: bool = False) -> None:
        if not directory:
            raise ConfigurationError('experiment_dir is required; select an existing experiment or create one for training')
        self.root = Path(directory).expanduser().resolve()
        self.manifest_file = self.root / 'experiment_manifest.json'
        self.lock_file = self.root / '.experiment.lock'
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
            with self._locked():
                if not self.manifest_file.exists():
                    _write_json(self.manifest_file, {
                        'schema_version': _VERSION,
                        'experiment_id': self.root.name,
                        'created_utc': datetime.now(timezone.utc).isoformat(),
                        'source_revision_sha256': source_revision_sha256(),
                        'dataset': str(dataset),
                        'splits': {}, 'artifacts': {}, 'executions': {},
                    })
        self.read(dataset=dataset)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        if not self.root.is_dir():
            raise ConfigurationError(f'Experiment directory not found: {self.root}')
        with self.lock_file.open('a+b') as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def read(self, *, dataset: str | None = None) -> dict[str, Any]:
        if not self.manifest_file.is_file():
            raise ConfigurationError(f'Missing experiment_manifest.json in {self.root}; no implicit artifact discovery')
        try:
            result = json.loads(self.manifest_file.read_text(encoding='utf-8'))
        except (ValueError, OSError) as exc:
            raise ConfigurationError(f'Invalid experiment manifest: {self.manifest_file}') from exc
        if result.get('schema_version') != _VERSION:
            raise ConfigurationError('Unsupported experiment manifest version; explicit verified migration required')
        if dataset is not None and result.get('dataset') != str(dataset):
            raise ConfigurationError('Experiment dataset differs from selected dataset')
        return result

    def relative(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.root).as_posix()
        except ValueError as exc:
            raise ConfigurationError(f'Artifact escapes experiment directory: {path}') from exc

    @staticmethod
    def model_role(name: str) -> str:
        return 'surrogates' if str(name) == 'jmila_surrogate' else 'targets'

    def model_path(self, name: str, defense: str, seed: int, *, role: str | None = None) -> Path:
        family = role or self.model_role(name)
        if family not in {'targets', 'surrogates'}:
            raise ConfigurationError('Model artifact role must be targets or surrogates')
        return (self.root / 'checkpoints' / family / _part(name) /
                _part(defense) / f'seed{int(seed)}' / 'nids.pt')

    def generator_path(self, name: str, variant: str, seed: int) -> Path:
        return (self.root / 'checkpoints' / 'generators' / _part(name) /
                _part(variant) / f'seed{int(seed)}.pt')

    def detector_path(self, target_path: Path) -> Path:
        return target_path.parent / 'detector.pt'

    def validate_template(self, configured: str | None, expected: Path, seed: int,
                          *, role: str) -> Path:
        if configured is None or not str(configured):
            raise ConfigurationError(f'Missing {role}.checkpoint in experiment configuration')
        actual = Path(str(configured).format(seed=seed)).expanduser().resolve()
        if actual != expected.resolve():
            raise ConfigurationError(
                f'{role}.checkpoint must resolve to registered experiment path {expected}, got {actual}. '
                'Explicit external, legacy or fixed-seed checkpoint paths are not supported.'
            )
        return actual

    def record_key(self, kind: str, path: Path) -> str:
        return kind + ':' + self.relative(path)

    def preflight_new(self, kind: str, path: Path) -> None:
        key = self.record_key(kind, path)
        if path.exists() or key in self.read()['artifacts']:
            raise ConfigurationError(f'Immutable experiment artifact already exists: {path}; create a new experiment version')

    def new_staging_directory(self, final_directory: Path) -> Path:
        self.preflight_new('model', final_directory / 'nids.pt')
        final_directory.parent.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix='.staging-', dir=final_directory.parent))

    @staticmethod
    def _canonical_split(manifest: Mapping[str, Any]) -> dict[str, Any]:
        identity = dict(manifest.get('identity', {}))
        transform = identity.get('transformation')
        if isinstance(transform, Mapping):
            identity['transformation'] = {k: v for k, v in transform.items() if k != 'flatten'}
        return {
            'seed': int(manifest['seed']),
            'train_ids': list(manifest['train_ids']),
            'validation_ids': list(manifest['validation_ids']),
            'test_ids': list(manifest['test_ids']),
            'physical_identity': identity,
        }

    def validate_partition(self, manifest: Mapping[str, Any]) -> None:
        """Reject a mismatched same-seed data split *before* fitting a classifier."""
        canonical = self._canonical_split(manifest)
        registered = self.read()['splits'].get(str(canonical['seed']))
        if registered is None:
            return
        path = self.root / registered['path']
        if not path.is_file():
            raise ConfigurationError('Registered experiment split is missing')
        existing = json.loads(path.read_text(encoding='utf-8'))
        if existing != canonical or _digest_json(existing) != registered['sha256']:
            raise ConfigurationError('Configured split membership or physical identity differs from this experiment seed')

    def require_prepared_split(self, seed: int) -> dict[str, Any]:
        """Verify one complete experiment-owned split and its immutable bytes.

        A directory without a matching experiment manifest entry is not a
        committed split. No reader may repair, adopt or re-create it.
        """
        seed = int(seed)
        record = self.read()['splits'].get(str(seed))
        if not isinstance(record, dict) or not isinstance(record.get('prepared'), dict):
            raise ConfigurationError(f'No committed experiment-local split artifacts for seed {seed}')
        artifact = record['prepared']
        if artifact.get('origin') not in {'qualified', 'additional'}:
            raise ConfigurationError('Invalid split artifact origin')
        if not isinstance(artifact.get('dataset_manifest_sha256'), str) or not re.fullmatch(r'[0-9a-f]{64}', artifact['dataset_manifest_sha256']):
            raise ConfigurationError('Invalid prepared split dataset identity')
        expected_dir = (f"splits/artifacts/{artifact['dataset_manifest_sha256']}/seed-{seed}")
        if artifact.get('directory') != expected_dir:
            raise ConfigurationError('Experiment split artifact directory mismatch')
        folder = self.root / expected_dir
        if not folder.is_dir() or folder.is_symlink():
            raise ConfigurationError('Committed split artifact directory missing or symlinked')
        file_hashes = artifact.get('file_sha256')
        names = {'flat/split_manifest.json', 'flat/normalization.json',
                 'sequence/split_manifest.json', 'sequence/normalization.json'}
        names.add('receipt.json' if artifact['origin'] == 'additional' else 'qualified_origin.json')
        if not isinstance(file_hashes, dict) or set(file_hashes) != names:
            raise ConfigurationError('Incomplete prepared split artifact file list')
        if {path.relative_to(folder).as_posix() for path in folder.rglob('*') if path.is_file()} != names:
            raise ConfigurationError('Prepared split directory has unexpected files')
        if any(path.is_symlink() for path in folder.rglob('*')):
            raise ConfigurationError('Prepared split artifact contains a symlink')
        for name, digest in file_hashes.items():
            path = folder / name
            if path.is_symlink() or not path.is_file() or _file_sha256(path) != digest:
                raise ConfigurationError(f'Prepared split artifact changed: {name}')
        receipt = artifact.get('receipt_sha256')
        if artifact['origin'] == 'additional':
            if receipt != file_hashes['receipt.json']:
                raise ConfigurationError('Prepared additional-seed receipt hash mismatch')
        elif receipt is not None:
            raise ConfigurationError('Qualified split must not invent an additional-seed receipt')
        if record.get('path') != f'splits/seed{seed}.json':
            raise ConfigurationError('Experiment split canonical path mismatch')
        canonical_path = self.root / record['path']
        if (canonical_path.is_symlink() or not canonical_path.is_file() or
                _digest_json(json.loads(canonical_path.read_text(encoding='utf-8'))) != record.get('sha256')):
            raise ConfigurationError('Experiment split canonical membership was modified')
        if int(json.loads(canonical_path.read_text(encoding='utf-8'))['seed']) != seed:
            raise ConfigurationError('Experiment split canonical seed mismatch')
        return dict(artifact)

    def commit_prepared_split(self, manifest: Mapping[str, Any], staged_directory: Path,
                              *, origin: str, dataset_manifest_sha256: str,
                              receipt_sha256: str | None) -> dict[str, Any]:
        """Atomically publish an already validated artifact directory under the registry lock.

        A crash after publication but before manifest registration produces an
        explicit unregistered directory HOLD on the next attempt.
        """
        canonical = self._canonical_split(manifest)
        seed = int(canonical['seed'])
        key = str(seed)
        if origin not in {'qualified', 'additional'}:
            raise ConfigurationError('Unknown split artifact origin')
        if not isinstance(dataset_manifest_sha256, str) or not re.fullmatch(r'[0-9a-f]{64}', dataset_manifest_sha256):
            raise ConfigurationError('Invalid split artifact dataset identity')
        relative_dir = f'splits/artifacts/{dataset_manifest_sha256}/seed-{seed}'
        destination = self.root / relative_dir
        staged_directory = Path(staged_directory).resolve(strict=True)
        if (not staged_directory.is_relative_to(self.root) or
                staged_directory.is_relative_to(destination) or
                not staged_directory.is_dir()):
            raise ConfigurationError('Split staging directory must be within its experiment')
        file_names = ('flat/split_manifest.json', 'flat/normalization.json',
                      'sequence/split_manifest.json', 'sequence/normalization.json',
                      'receipt.json' if origin == 'additional' else 'qualified_origin.json')
        if {path.relative_to(staged_directory).as_posix() for path in staged_directory.rglob('*') if path.is_file()} != set(file_names):
            raise ConfigurationError('Incomplete or unexpected staged split artifacts')
        hashes = {}
        for name in file_names:
            artifact = staged_directory / name
            if artifact.is_symlink() or not artifact.is_file():
                raise ConfigurationError('Incomplete or symlinked staged split artifact')
            hashes[name] = _file_sha256(artifact)
        if origin == 'additional' and hashes['receipt.json'] != receipt_sha256:
            raise ConfigurationError('Staged receipt digest differs from preparation')
        if origin == 'qualified' and receipt_sha256 is not None:
            raise ConfigurationError('Qualified seed cannot carry additional-seed receipt')
        prepared = {'origin': origin, 'dataset_manifest_sha256': dataset_manifest_sha256,
                    'directory': relative_dir, 'file_sha256': hashes,
                    'receipt_sha256': receipt_sha256}
        canonical_rel = f'splits/seed{seed}.json'
        with self._locked():
            data = self.read()
            existing = data['splits'].get(key)
            if existing is not None:
                if existing.get('sha256') != _digest_json(canonical):
                    raise ConfigurationError('Same-seed split membership conflicts with registered experiment')
                if existing.get('prepared') != prepared:
                    raise ConfigurationError('Same-seed prepared artifact provenance differs from registration')
                # Identical artifact bytes may have been committed by a concurrent worker.
                return self.require_prepared_split(seed)
            if destination.exists() or (self.root / canonical_rel).exists():
                raise ConfigurationError('Unregistered or incomplete split artifact already exists; preserve evidence')
            destination.parent.mkdir(parents=True, exist_ok=True)
            staged_directory.replace(destination)
            _write_json(self.root / canonical_rel, canonical)
            data['splits'][key] = {'path': canonical_rel,
                                   'sha256': _digest_json(canonical), 'prepared': prepared}
            _write_json(self.manifest_file, data)
            return self.require_prepared_split(seed)

    def publish_model(self, staged: Path, final_path: Path, split_manifest: Mapping[str, Any],
                      *, state_sha256: str, seed: int, split_hash: str,
                      defense_mode: str | None = None) -> None:
        """Publish a fully trained directory, then register it under a short lock."""
        final_directory = final_path.parent
        if not (staged / 'nids.pt').is_file() or not (staged / 'split_manifest.json').is_file():
            raise ConfigurationError('Incomplete staged model; refusing to publish')
        canonical = self._canonical_split(split_manifest)
        eat_checkpoint = staged / 'empirical_at_surrogate' / 'nids.pt'
        eat_receipt = staged / 'empirical_at_provenance.json'
        has_eat = (defense_mode in EMPIRICAL_MODES or eat_checkpoint.exists()
                   or eat_receipt.exists())
        eat_seed: int | None = None
        if has_eat:
            if defense_mode not in {None, *EMPIRICAL_MODES}:
                raise ConfigurationError('Unexpected EAT evidence in a non-EAT model')
            if (eat_checkpoint.is_symlink() or eat_receipt.is_symlink()
                    or not eat_checkpoint.is_file() or not eat_receipt.is_file()):
                raise ConfigurationError('EAT model requires its independent surrogate and provenance')
            try:
                eat_evidence = json.loads(eat_receipt.read_text(encoding='utf-8'))
                roles = eat_evidence['seed_roles']
                eat_seed = int(roles['surrogate'])
                if (int(roles['target']) != int(seed)
                        or int(roles['split']) != int(canonical['seed'])
                        or eat_evidence['split_manifest_sha256'] != split_hash
                        or eat_evidence['training_sample_ids'] != canonical['train_ids']
                        or eat_evidence['validation_sample_ids'] != canonical['validation_ids']
                        or eat_evidence['surrogate_checkpoint_sha256'] != _file_sha256(eat_checkpoint)):
                    raise ConfigurationError('EAT surrogate identity or registered split differs')
                if defense_mode in RF_EMPIRICAL_GENERATORS:
                    if (final_path.parent.parent.name != defense_mode
                            or eat_evidence.get('defense_mode') != defense_mode
                            or eat_evidence.get('generator_attack_name')
                            != RF_EMPIRICAL_GENERATORS[defense_mode]
                            or eat_evidence.get('surrogate_model_state_sha256') == str(state_sha256)):
                        raise ConfigurationError('RF variant, surrogate identity or artifact namespace mismatch')
                train_members = set(map(str, canonical['train_ids']))
                if (not set(map(str, eat_evidence['selected_sample_ids'])) <= train_members
                        or not set(map(str, eat_evidence['accepted_sample_ids'])) <= train_members):
                    raise ConfigurationError('EAT augmentation IDs must belong to TRAIN')
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise ConfigurationError('Invalid EAT surrogate provenance') from exc
        split_seed = str(canonical['seed'])
        split_relative = f'splits/seed{split_seed}.json'
        key = self.record_key('model', final_path)
        with self._locked():
            data = self.read()
            if key in data['artifacts'] or final_directory.exists():
                raise ConfigurationError(f'Immutable model path already occupied: {final_path}')
            stored = data['splits'].get(split_seed)
            if stored is not None:
                existing = json.loads((self.root / stored['path']).read_text(encoding='utf-8'))
                if existing != canonical or stored['sha256'] != _digest_json(existing):
                    raise ConfigurationError('Incompatible split IDs/source/physical schema for this experiment seed')
            else:
                _write_json(self.root / split_relative, canonical)
                data['splits'][split_seed] = {'path': split_relative, 'sha256': _digest_json(canonical)}
            staged.replace(final_directory)  # same filesystem; never expose partial weights
            data['artifacts'][key] = {
                'kind': 'model', 'path': self.relative(final_path),
                'sha256': _file_sha256(final_path),
                'model_state_sha256': str(state_sha256),
                'seed': int(seed), 'split_seed': int(split_seed),
                'split_manifest_sha256': str(split_hash),
                'split_membership_sha256': data['splits'][split_seed]['sha256'],
                'training_provenance_sha256': _file_sha256(final_directory / 'training_provenance.json'),
                'model_split_file_sha256': _file_sha256(final_directory / 'split_manifest.json'),
            }
            detector = final_directory / 'detector.pt'
            if detector.is_file():
                data['artifacts'][self.record_key('detector', detector)] = {
                    'kind': 'detector', 'path': self.relative(detector),
                    'sha256': _file_sha256(detector), 'seed': int(seed),
                    'target_model_state_sha256': str(state_sha256),
                    'split_manifest_sha256': str(split_hash),
                }
            if has_eat:
                published_eat = final_directory / 'empirical_at_surrogate' / 'nids.pt'
                published_receipt = final_directory / 'empirical_at_provenance.json'
                eat_key = self.record_key('eat_surrogate', published_eat)
                data['artifacts'][eat_key] = {
                    'kind': 'eat_surrogate', 'path': self.relative(published_eat),
                    'sha256': _file_sha256(published_eat), 'seed': int(eat_seed),
                    'role': 'independent_train_only_surrogate',
                    'parent_model_path': self.relative(final_path),
                    'split_manifest_sha256': split_hash,
                    'provenance_sha256': _file_sha256(published_receipt),
                }
                data['artifacts'][key]['eat_surrogate_path'] = self.relative(published_eat)
            _write_json(self.manifest_file, data)

    @contextmanager
    def claim_generator(self, path: Path) -> Iterator[None]:
        """Prevent two generator workers writing the same seed/variant artifact."""
        self.preflight_new('generator', path)
        path.parent.mkdir(parents=True, exist_ok=True)
        claim = path.with_suffix(path.suffix + '.claim')
        try:
            fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise ConfigurationError(f'Generator checkpoint has another writer: {path}') from exc
        os.close(fd)
        try:
            # The first preflight may predate another writer's publication.
            # Recheck under the exclusive claim, before the trainer can overwrite bytes.
            self.preflight_new('generator', path)
            yield
        finally:
            claim.unlink(missing_ok=True)

    def publish_generator(self, path: Path, *, seed: int, configuration: Mapping[str, Any]) -> None:
        key = self.record_key('generator', path)
        if not path.is_file():
            raise ConfigurationError(f'Generator training did not produce configured artifact: {path}')
        entry = {'kind': 'generator', 'path': self.relative(path),
                 'sha256': _file_sha256(path), 'seed': int(seed),
                 'configuration_sha256': _digest_json(_generator_configuration_identity(configuration))}
        with self._locked():
            data = self.read()
            if key in data['artifacts']:
                raise ConfigurationError(f'Generator already registered: {path}')
            data['artifacts'][key] = entry
            _write_json(self.manifest_file, data)

    def require(self, kind: str, path: Path, *, seed: int,
                configuration: Mapping[str, Any] | None = None) -> dict[str, Any]:
        entry = self.read()['artifacts'].get(self.record_key(kind, path))
        if entry is None:
            raise ConfigurationError(f'Unregistered {kind} checkpoint: {path}; complete training in this experiment first')
        if entry['kind'] != kind or int(entry['seed']) != int(seed) or not path.is_file():
            raise ConfigurationError(f'{kind} checkpoint missing or seed mismatch: {path}')
        if _file_sha256(path) != entry['sha256']:
            raise ConfigurationError(f'{kind} checkpoint bytes changed after registration: {path}')
        if kind == 'model':
            variant = path.parent.parent.name
            if variant in RF_EMPIRICAL_GENERATORS:
                try:
                    training = json.loads((path.parent / 'training_provenance.json').read_text())
                    receipt = json.loads((path.parent / 'empirical_at_provenance.json').read_text())
                except (OSError, ValueError) as exc:
                    raise ConfigurationError('RF empirical variant provenance is unreadable') from exc
                if (training.get('defense_mode') != variant
                        or training.get('empirical_generator') != RF_EMPIRICAL_GENERATORS[variant]
                        or receipt.get('defense_mode') != variant
                        or receipt.get('generator_attack_name') != RF_EMPIRICAL_GENERATORS[variant]
                        or entry.get('eat_surrogate_path') is None):
                    raise ConfigurationError('RF empirical variant differs from registered artifact')
            if _file_sha256(path.parent / 'training_provenance.json') != entry.get('training_provenance_sha256'):
                raise ConfigurationError('Model provenance sidecar changed after registration')
            if _file_sha256(path.parent / 'split_manifest.json') != entry.get('model_split_file_sha256'):
                raise ConfigurationError('Model split-manifest bytes changed after registration')
            split = self.read()['splits'].get(str(entry.get('split_seed')))
            if split is None or not (self.root / split['path']).is_file():
                raise ConfigurationError('Registered model has no canonical split record')
            canonical = json.loads((self.root / split['path']).read_text(encoding='utf-8'))
            if _digest_json(canonical) != split['sha256'] or split['sha256'] != entry.get('split_membership_sha256'):
                raise ConfigurationError('Canonical experiment split was modified or does not match registered model')
            if entry.get('eat_surrogate_path') is not None:
                eat_path = self.root / str(entry['eat_surrogate_path'])
                eat_entry = self.read()['artifacts'].get(self.record_key('eat_surrogate', eat_path))
                if (not isinstance(eat_entry, dict)
                        or eat_entry.get('parent_model_path') != self.relative(path)
                        or eat_entry.get('split_manifest_sha256') != entry.get('split_manifest_sha256')):
                    raise ConfigurationError('EAT surrogate registration does not match its target')
                self.require('eat_surrogate', eat_path, seed=int(eat_entry['seed']))
        if kind == 'eat_surrogate':
            evidence = path.parent.parent / 'empirical_at_provenance.json'
            if (_file_sha256(evidence) != entry.get('provenance_sha256')
                    or entry.get('role') != 'independent_train_only_surrogate'):
                raise ConfigurationError('EAT surrogate provenance changed after registration')
            try:
                receipt = json.loads(evidence.read_text(encoding='utf-8'))
            except (OSError, ValueError) as exc:
                raise ConfigurationError('EAT surrogate provenance is unreadable') from exc
            if (receipt.get('surrogate_checkpoint_sha256') != entry['sha256']
                    or int(receipt['seed_roles']['surrogate']) != int(seed)):
                raise ConfigurationError('EAT surrogate receipt disagrees with registration')
        if configuration is not None and entry.get('configuration_sha256') != _digest_json(_generator_configuration_identity(configuration)):
            raise ConfigurationError(f'{kind} checkpoint configuration differs from training: {path}')
        return dict(entry)

    def record_execution(self, execution_id: str, *, action: str, seeds: list[int],
                         output_dir: Path) -> None:
        with self._locked():
            data = self.read()
            if execution_id in data['executions']:
                raise ConfigurationError(f'Duplicate execution ID: {execution_id}')
            data['executions'][execution_id] = {
                'action': str(action), 'seeds': list(map(int, seeds)),
                'path': self.relative(output_dir), 'status': 'running',
            }
            _write_json(self.manifest_file, data)

    def finish_execution(self, execution_id: str, *, success: bool) -> None:
        with self._locked():
            data = self.read()
            if execution_id not in data['executions']:
                raise ConfigurationError(f'Execution ID not registered: {execution_id}')
            entry = data['executions'][execution_id]
            entry['status'] = 'completed' if success else 'failed'
            if success:
                execution_dir = self.root / entry['path']
                output_files = [execution_dir / name for name in
                                ('resolved_config.json', 'summary.json', 'seed_metrics.csv',
                                 'prepared_splits.json')]
                for pattern in ('per_seed/*.json', 'per_seed/*.npz', 'reports/*.csv'):
                    output_files.extend(sorted(execution_dir.glob(pattern)))
                entry['output_sha256'] = {
                    path.relative_to(execution_dir).as_posix(): _file_sha256(path)
                    for path in output_files if path.is_file()
                }
            _write_json(self.manifest_file, data)
