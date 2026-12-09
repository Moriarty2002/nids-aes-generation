"""Bind generator fitting and artifacts to their registered training source."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from core.exceptions import ConfigurationError
from ciciomt_evidence.barrier import require_scoring_release
from core.provenance import (
    _digest_strings,
    _file_sha256,
    load_split_manifest,
    manifest_hash,
    split_indices,
    validate_registered_split_protocol,
    validate_research_split_manifest,
)
from core.seed_roles import role_seed

from .budget_mode import training_configuration


def authorized_attack_training_indices(dataset: Any, labels: np.ndarray,
                                       config: Mapping[str, Any], seed: int,
                                       *, role: str = 'model') -> np.ndarray:
    """Bind offline generator fitting to the *trained classifier's* partition.

    In particular, a generator MUST NOT independently split a full dataset;
    this is the enforcement boundary for standalone train_attack workers.
    """
    require_scoring_release(dataset_name=(config.get('dataset') or {}).get('name'),
                            feature_names=getattr(dataset, 'feature_names', ()))
    config_block = config.get(role)
    if not isinstance(config_block, Mapping) or not config_block.get('checkpoint'):
        raise ConfigurationError(f'{role}.checkpoint is required for train_attack provenance')
    source_seed = role_seed(config, 'surrogate' if role == 'surrogate_model' else 'target', seed)
    checkpoint = Path(str(config_block['checkpoint']).format(seed=int(source_seed)))
    if not checkpoint.is_file():
        raise ConfigurationError(f'Missing fitted classifier checkpoint: {checkpoint}')
    # The classifier checkpoint's small metadata sidecar binds attack fitting
    # to the exact split selected for model training. Loading the checkpoint
    # itself here would waste large estimator/optimizer allocations.
    sidecar = checkpoint.parent / 'training_provenance.json'
    if not sidecar.is_file():
        raise ConfigurationError(f'Missing classifier training provenance: {sidecar}; retrain classifier')
    metadata = json.loads(sidecar.read_text(encoding='utf-8'))
    if metadata.get('seed') != int(source_seed) or metadata.get('benchmark_protocol_version') != 2:
        raise ConfigurationError('Classifier training provenance version/seed mismatch')
    expected = metadata.get('split_manifest_sha256')
    if not isinstance(expected, str) or len(expected) != 64:
        raise ConfigurationError('Classifier training provenance has no valid split digest')
    split_seed = int((metadata.get('seed_roles') or {}).get('split', seed))
    manifest = load_split_manifest(
        checkpoint.parent / 'split_manifest.json', dataset, labels, split_seed,
        expected_hash=expected,
    )
    if metadata.get('dataset_identity') != manifest['identity']:
        raise ConfigurationError('Classifier training provenance dataset identity mismatch')
    validate_registered_split_protocol(manifest, config, seed)
    if manifest['split_policy']['policy'] == 'research':
        validate_research_split_manifest(manifest, labels, dataset)
    return split_indices(manifest, dataset, 'train')


def generator_artifact_provenance(
    *, manifest: Mapping[str, Any], source_state_sha256: str,
    source_role: str, attack_config: Mapping[str, Any], seed: int,
    source_checkpoint_sha256: str | None = None,
    input_shape: Sequence[int], feature_names: Sequence[str],
    class_mapping: Mapping[str, int], access_mode: str,
) -> dict[str, Any]:
    """Small immutable generator contract, independent of log directories.

    `source_state_sha256` refers only to the *authorized surrogate* when
    source_role=surrogate_model. A model-independent generator may use its
    permitted partition's manifest but never receives target model weights.
    """
    if source_role not in {'surrogate_model', 'model'} or access_mode not in {'transfer', 'model_independent'}:
        raise ConfigurationError('Unsupported generator provenance source/access mode')
    if (source_role == 'model') != (access_mode == 'model_independent'):
        raise ConfigurationError('Generator source role and model-access policy contradict')
    if source_role == 'surrogate_model' and (not isinstance(source_state_sha256, str) or len(source_state_sha256) != 64):
        raise ConfigurationError('Generator requires exact authorized surrogate-state fingerprint')
    if not manifest.get('train_ids'):
        raise ConfigurationError('Generator provenance requires explicit nonempty training IDs')
    attack = training_configuration(attack_config)
    attack.pop('checkpoint', None)
    attack.pop('output_dir', None)  # relocatable raw-PCAP output, not an algorithm input
    attack.pop('variant', None)
    params = attack.get('params')
    if isinstance(params, Mapping):
        params = dict(params)
        params.pop('checkpoint', None)
        attack['params'] = params
    algorithm_json = json.dumps(attack, sort_keys=True, separators=(',', ':'), default=str)
    identity = manifest.get('identity')
    if not isinstance(identity, dict):
        raise ConfigurationError('Generator provenance requires verified dataset transformation identity')
    return {
        'contract_version': 1,
        'seed': int(seed),
        'attack_name': str(attack.get('name', '')),
        'access_mode': access_mode,
        'source_role': source_role,
        'authorized_source_state_sha256': source_state_sha256 if source_role == 'surrogate_model' else None,
        'authorized_source_checkpoint_sha256': source_checkpoint_sha256 if source_role == 'surrogate_model' else None,
        'split_manifest_sha256': manifest_hash(manifest),
        'training_ids_sha256': _digest_strings(tuple(str(v) for v in manifest['train_ids'])),
        'dataset_identity': identity,
        'class_mapping': dict(class_mapping),
        'feature_names': list(feature_names),
        'input_shape': [int(v) for v in input_shape],
        'algorithm_config_sha256': hashlib.sha256(algorithm_json.encode('utf-8')).hexdigest(),
    }


def verify_generator_artifact_provenance(payload: Mapping[str, Any], expected: Mapping[str, Any] | None) -> None:
    """Missing metadata is invalid: incompatible generators require retraining."""
    if expected is None:
        raise ConfigurationError('Generator has no independently verified runtime provenance; use evaluate_attack workflow')
    actual = payload.get('artifact_provenance')
    if not isinstance(actual, Mapping) or dict(actual) != dict(expected):
        raise ConfigurationError('Generator artifact provenance differs from permitted training IDs, source, schema, hyperparameters or seed; retrain generator')


def trained_generator_provenance(
    dataset: Any, labels: np.ndarray, config: Mapping[str, Any], seed: int,
    *, source_role: str, input_shape: Sequence[int], feature_names: Sequence[str],
) -> dict[str, Any]:
    """Derive training contract from the already-authorized classifier sidecar."""
    # Performs a fresh manifest/source and membership audit before writing.
    authorized_attack_training_indices(dataset, labels, config, seed, role=source_role)
    source_cfg = config[source_role]
    checkpoint = Path(str(source_cfg['checkpoint']).format(seed=int(seed)))
    metadata = json.loads((checkpoint.parent / 'training_provenance.json').read_text(encoding='utf-8'))
    manifest = json.loads((checkpoint.parent / 'split_manifest.json').read_text(encoding='utf-8'))
    source_hash = metadata.get('model_state_sha256') if source_role == 'surrogate_model' else ''
    if source_role == 'surrogate_model' and (not isinstance(source_hash, str) or len(source_hash) != 64):
        raise ConfigurationError('Authorized surrogate missing final-state fingerprint; retrain surrogate')
    return generator_artifact_provenance(
        manifest=manifest, source_state_sha256=source_hash, source_role=source_role,
        source_checkpoint_sha256=(_file_sha256(checkpoint) if source_role == 'surrogate_model' else None),
        attack_config=config['attack'], seed=seed, input_shape=input_shape,
        feature_names=feature_names, class_mapping=dict(dataset.class_mapping),
        access_mode='transfer' if source_role == 'surrogate_model' else 'model_independent',
    )
