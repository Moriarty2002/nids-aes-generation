"""Independent verification and publication of registered Lee v3 detectors."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

import torch
import pandas as pd

from core.exceptions import ConfigurationError
from core.packet_schema import CICIOMT2024_FIELDS
from core.provenance import (
    _digest_strings,
    _file_sha256,
    frozen_model_state_sha256,
    manifest_hash,
    source_revision_sha256,
    validate_registered_split_protocol,
)
from core.seed_roles import role_seed
from data.ciciomt2024_source import RegisteredData
from defenses.lee_contract import RF_LEE, RF_REPRESENTATION, PRODUCER, digest, logistic_fit_contract, validate_config
from defenses.multilayer_mahalanobis import calibrated_detector_class
from models.wrapper import PyTorchModelWrapper
from runtime.checkpoints import _load_checkpoint, _load_checkpoint_metadata, _normalization_from_checkpoint
from runtime.experiment import ExperimentStore, _write_json
from runtime.factory import _build_model


_LEE_WORKFLOW_AUTHORITY = object()


class _LeePopulationEvidence:
    """In-process workflow evidence; serialized assertions cannot publish a state.

    This is an internal scientific boundary, not protection against hostile Python
    replacing the trusted workflow or inspecting private module state. Reload uses
    the independent registry binding instead of recreating this ephemeral object.
    """
    def __init__(self, authority, receipt):
        if authority is not _LEE_WORKFLOW_AUTHORITY:
            raise ConfigurationError('Lee publication requires verified workflow population evidence')
        self.receipt_sha256 = digest(receipt)


def _declared_source_path(params: Mapping[str, Any], split_seed: int) -> Path:
    """Use the already registered collection's pinned Parquet as source authority."""
    if params.get('collection_root') is not None:
        source = RegisteredData(params['collection_root'], split_seed,
            params.get('split_artifact_root'), params.get('split_receipts')).parquet
        if params.get('path') is not None and Path(params['path']).resolve() != source:
            raise ConfigurationError('Lee explicit path differs from registered collection')
        return source
    if params.get('path') is None:
        raise ConfigurationError('Lee requires a registered collection_root or dataset path')
    return Path(params['path'])


def _rf_validation_roles(path, full_ids, class_mapping, limit):
    """Fixed class-stratified ID selection using only verified VAL labels.

    No feature scoring, target predictions or candidate admission affects
    selection. Reserve at least 20% per class and never change the split.
    Only ID/label columns of the byte-verified registered Parquet are read.
    """
    frame = pd.read_parquet(path, columns=['Index', 'LABEL'])
    ids = frame['Index'].astype(str)
    if ids.duplicated().any():
        raise ConfigurationError('RF calibration requires unique registered source IDs')
    labels = dict(zip(ids, frame['LABEL'].astype(str).str.strip()))
    groups = {c: [] for c in class_mapping}
    for i in full_ids:
        if i not in labels or labels[i] not in groups:
            raise ConfigurationError('RF calibration validation ID/class differs from source')
        groups[labels[i]].append(i)
    selected = set()
    for members in groups.values():
        n = min(limit, 4*len(members)//5)
        if n < 1:
            raise ConfigurationError('RF calibration requires distinct calibration and held-out class support')
        selected.update(sorted(members, key=lambda i: digest(['rf_val_calibration_v1', i]))[:n])
    return ([i for i in full_ids if i in selected],
            [i for i in full_ids if i not in selected])


def _registered_lee_context(store: ExperimentStore, target_path: Path,
                            config: Mapping[str, Any], seed: int) -> dict[str, Any]:
    """Resolve expected identity from current registered inputs, never detector claims.

    Model construction verifies learned state without a forward, so it supplies
    neither generation feedback nor detector-fit work.
    """
    validate_config(config['detector'])
    detector_cls = calibrated_detector_class(config['detector']['name'])
    rf = config['detector']['name'] == RF_LEE
    source_cfg = dict(config.get('surrogate_model') or {})
    if not source_cfg or not source_cfg.get('enabled', True):
        raise ConfigurationError('Canonical Lee requires explicit registered surrogate_model')
    source_seed = role_seed(config, 'surrogate', seed)
    target_seed = role_seed(config, 'target', seed)
    if role_seed(config, 'detector', target_seed) != target_seed:
        raise ConfigurationError('Lee detector must use the selected target seed')
    source_path = store.model_path(source_cfg['name'], 'none', source_seed, role='surrogates')
    expected_target = store.model_path(config['model']['name'],
        config['model'].get('training', {}).get('defense_mode', 'none'), target_seed)
    if target_path != expected_target or source_path == target_path:
        raise ConfigurationError('Lee target/surrogate locator differs from registered configuration')
    records = {}; manifests = {}
    for role, path, model_cfg, model_seed in (
            ('target', target_path, config['model'], target_seed),
            ('source', source_path, source_cfg, source_seed)):
        store.validate_template(model_cfg.get('checkpoint'), path, model_seed,
                                role='model' if role == 'target' else 'surrogate_model')
        entry = store.require('model', path, seed=model_seed)
        saved = _load_checkpoint_metadata(path)
        manifest = json.loads(path.with_name('split_manifest.json').read_text())
        if (saved.get('experiment_id') != store.read()['experiment_id']
                or manifest_hash(manifest) != saved.get('split_manifest_sha256')
                or saved.get('split_manifest_sha256') != entry['split_manifest_sha256']
                or saved.get('model_state_sha256') != entry['model_state_sha256']
                or saved.get('dataset_identity') != manifest.get('identity')):
            raise ConfigurationError('Lee registered model experiment/split/state identity differs')
        validate_registered_split_protocol(manifest, config, seed)
        names = tuple(saved['feature_names'])
        norm = _normalization_from_checkpoint(saved, names, role='Lee '+role,
                                               require_unfloored_positive_std=True)
        wrapper = _build_model(model_cfg, (1, *saved['input_shape']), device=torch.device('cpu'),
                               num_classes=int(saved['num_classes']), seed=model_seed)
        _load_checkpoint(wrapper, path, checkpoint_data=saved)
        if role == 'target':
            detector_cls._validate_wrapper(wrapper)
        elif not isinstance(wrapper, PyTorchModelWrapper):
            raise ConfigurationError('Lee calibration requires an independent differentiable source')
        if frozen_model_state_sha256(wrapper) != entry['model_state_sha256']:
            raise ConfigurationError('Lee registered learned state is inconsistent with checkpoint content')
        normalizer = dict(mean=norm.mean.tolist(), std=norm.std.tolist(),
                          version=saved.get('normalization_version'))
        records[role] = dict(checkpoint=store.relative(path), checkpoint_sha256=_file_sha256(path),
            model_state_sha256=entry['model_state_sha256'], normalizer=normalizer,
            normalizer_sha256=digest(normalizer), seed=model_seed, seed_roles=saved['seed_roles'],
            feature_names=list(names), input_shape=list(saved['input_shape']),
            split_manifest_sha256=saved['split_manifest_sha256'], class_mapping=saved['class_mapping'])
        if rf and role == 'target':
            records[role].update(representation=RF_REPRESENTATION,
                tree_count=len(wrapper.estimator.estimators_))
        manifests[role] = manifest
    declared = dict(config['dataset'].get('params') or {})
    declared_names = list(declared.get('fields', CICIOMT2024_FIELDS))
    if declared.get('include_padding_indicator', False):
        declared_names.append(declared.get('padding_indicator_name', 'FEAT_PAD_MASK'))
    source_path_for_data = _declared_source_path(declared, role_seed(config, 'split', seed))
    if (declared_names != records['target']['feature_names'] or declared.get('max_length',20) != 20
            or declared.get('truncate',True) is not True
            or _file_sha256(source_path_for_data)
               != manifests['target']['identity']['source_sha256']):
        raise ConfigurationError('Lee dataset bytes/schema differ from registered training identity')
    if (store._canonical_split(manifests['source']) != store._canonical_split(manifests['target'])
            or records['source']['model_state_sha256'] == records['target']['model_state_sha256']
            or records['source']['class_mapping'] != records['target']['class_mapping']
            or records['source']['feature_names'] != records['target']['feature_names']):
        raise ConfigurationError('Lee requires independently trained states on the same registered schema/memberships')
    root = Path(__file__).resolve().parents[1]
    gate_revision = digest({str(p.relative_to(root)): _file_sha256(p) for p in
                            [root/'constraints'/n for n in ('gatekeeper.py','rules.py','budget.py')]})
    dc = config['detector'].get('params') or {}
    context = dict(experiment_id=store.read()['experiment_id'], producer=deepcopy(PRODUCER),
        source_revision_sha256=source_revision_sha256(), gatekeeper_sha256=gate_revision,
        split_manifest_sha256=manifest_hash(manifests['target']),
        logistic_fit=logistic_fit_contract(),
        dataset_identity=manifests['target']['identity'], class_mapping=records['target']['class_mapping'],
        train_ids=manifests['target']['train_ids'], validation_ids=manifests['target']['validation_ids'],
        test_ids=manifests['target']['test_ids'], **records,
        fit_critical=dict(covariance_ridge=float(dc.get('covariance_ridge', 1e-5)),
                          preprocessing_magnitude=float(dc.get('preprocessing_magnitude', 0.))),
        threat_contract=dict(immutable_features=list(config['dataset'].get('immutable_features', ('DIR','FLG'))),
                             clip_ranges=dict(config['dataset'].get('clip_ranges') or {})))
    if rf:
        full_ids = context['validation_ids']
        limit = config['detector']['calibration_per_class']
        cal, held_out = _rf_validation_roles(source_path_for_data, full_ids,
                                              context['class_mapping'], limit)
        context.update(detector_method=RF_LEE, validation_ids=cal,
            full_validation_ids=full_ids, held_out_validation_ids=held_out,
            calibration_per_class=limit, validation_selection='stratified_id_sha256_v1')
    return context


def load_registered_lee_detector(store, target_path, config, seed):
    """Shared evaluator/review loader; membership-only, no feature access."""
    path = store.detector_path(target_path)
    entry = store.require('detector', path, seed=role_seed(config, 'target', seed))
    payload = _load_checkpoint_metadata(path)
    detector_cls = calibrated_detector_class(config['detector']['name'])
    if (payload.get('state_dict') or {}).get('version') != detector_cls.STATE_VERSION:
        raise ConfigurationError(f'Incompatible calibrated detector numerical schema; v{detector_cls.STATE_VERSION} required')
    context = _registered_lee_context(store, target_path, config, seed)
    state = payload.get('state_dict') or {}
    detector = detector_cls(**dict(config['detector'].get('params') or {}))
    detector.load_state_dict(state, expected_context=context,
                             expected_receipt_sha256=entry.get('calibration_receipt_sha256'))
    receipt = state['calibration_receipt']
    if (entry.get('calibration_receipt_sha256') != digest(receipt)
            or entry.get('schema_version') != detector.STATE_VERSION
            or entry.get('context_sha256') != digest(receipt['context'])
            or entry.get('accepted_membership_sha256') != receipt['accepted_membership_sha256']
            or entry.get('validation_membership_sha256') != receipt['calibration_membership_sha256']
            or entry.get('surrogate_checkpoint_sha256') != context['source']['checkpoint_sha256']
            or payload.get('name') != detector.REGISTRY_NAME or payload.get('fit_split') != 'train'
            or payload.get('seed') != role_seed(config,'target',seed)
            or payload.get('validation_membership_sha256') != receipt['calibration_membership_sha256']
            or payload.get('accepted_membership_sha256') != receipt['accepted_membership_sha256']
            or payload.get('train_membership_sha256') != _digest_strings(receipt['train_ids'])
            or payload.get('surrogate_checkpoint_sha256') != context['source']['checkpoint_sha256']
            or payload.get('calibration_epsilon') != .01
            or payload.get('calibration_accepted_count') != len(receipt['accepted_validation_ids'])
            or payload.get('calibration_population_count') != len(receipt['validation_ids'])
            or payload.get('target_model_state_sha256') != context['target']['model_state_sha256']
            or payload.get('split_manifest_sha256') != context['split_manifest_sha256']):
        raise ConfigurationError('Canonical Lee registry/payload/receipt identity mismatch; recalibrate')
    detector.score_batch_size = int((config['detector'].get('params') or {}).get('score_batch_size', 1024))
    return detector


def publish_detector(store: ExperimentStore, path: Path, payload: Mapping[str, Any], *, seed: int,
                     target_state_sha256: str, split_hash: str,
                     configuration: Mapping[str, Any], workflow_seed: int,
                     population_evidence: Any = None) -> None:
    """Atomically register only a *fully calibrated* Lee detector artifact.

    The model checkpoint stays immutable. A new detector is installed only
    after its complete state and target/split binding have been verified.
    """
    state = dict(payload.get('state_dict') or {})
    if (not state.get('layers') or state.get('calibration_coef') is None
            or state.get('calibration_membership_sha256') is None
            or state.get('target_model_state_sha256') != target_state_sha256
            or state.get('split_manifest_sha256') != split_hash):
        raise ConfigurationError('Cannot publish uncalibrated or misbound Lee detector')
    target_path = path.parent / 'nids.pt'
    if path != store.detector_path(target_path):
        raise ConfigurationError('Canonical Lee publication requires detector.pt beside its registered target')
    store.require('model', target_path, seed=seed)
    context = _registered_lee_context(store, target_path, configuration, workflow_seed)
    if not isinstance(population_evidence, _LeePopulationEvidence):
        raise ConfigurationError('Lee publication requires verified workflow population evidence, not JSON claims')
    verified = calibrated_detector_class(configuration['detector']['name'])()
    verified.load_state_dict(state, expected_context=context,
                             expected_receipt_sha256=population_evidence.receipt_sha256)
    receipt = state['calibration_receipt']
    if (payload.get('name') != verified.REGISTRY_NAME or payload.get('seed') != seed
            or payload.get('fit_split') != 'train'
            or payload.get('split_manifest_sha256') != split_hash
            or payload.get('target_model_state_sha256') != target_state_sha256
            or payload.get('validation_membership_sha256') != receipt['calibration_membership_sha256']
            or payload.get('accepted_membership_sha256') != receipt['accepted_membership_sha256']
            or payload.get('train_membership_sha256') != state['train_membership_sha256']
            or payload.get('surrogate_checkpoint_sha256') != context['source']['checkpoint_sha256']
            or payload.get('calibration_epsilon') != .01
            or payload.get('calibration_accepted_count') != len(receipt['accepted_validation_ids'])
            or payload.get('calibration_population_count') != len(receipt['validation_ids'])):
        raise ConfigurationError('Lee publication payload differs from verified registered v3 state')
    store.preflight_new('detector', path)
    temporary = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    try:
        torch.save(dict(payload), temporary)
        with store._locked():
            data = store.read()
            key = store.record_key('detector', path)
            if key in data['artifacts'] or path.exists():
                raise ConfigurationError('Immutable detector checkpoint already registered')
            model_entry = data['artifacts'].get(store.record_key('model', target_path))
            if (model_entry is None
                    or model_entry.get('model_state_sha256') != target_state_sha256
                    or model_entry.get('split_manifest_sha256') != split_hash):
                raise ConfigurationError('Lee checkpoint target/split differs from registered classifier')
            temporary.replace(path)
            data['artifacts'][key] = {
                'kind': 'detector', 'path': store.relative(path), 'sha256': _file_sha256(path),
                'seed': int(seed), 'target_model_state_sha256': target_state_sha256,
                'split_manifest_sha256': split_hash,
                'validation_membership_sha256': payload.get('validation_membership_sha256'),
                'surrogate_checkpoint_sha256': payload.get('surrogate_checkpoint_sha256'),
                'schema_version': verified.STATE_VERSION,
                'calibration_receipt_sha256': digest(receipt),
                'accepted_membership_sha256': receipt['accepted_membership_sha256'],
                'context_sha256': digest(receipt['context']),
            }
            # Registered readers discover the verified file at this manifest replacement.
            _write_json(store.manifest_file, data)
    finally:
        temporary.unlink(missing_ok=True)
