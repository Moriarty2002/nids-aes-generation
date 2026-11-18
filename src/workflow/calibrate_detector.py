"""Registered Lee detector preparation after independently trained target and surrogate.

Lee et al., NeurIPS 2018 Sec. 2.2/Algorithm 1: fit class Gaussian
statistics on clean train embeddings, then combine layer scores on disjoint
validation clean/adversarial examples. The validation attack is constructed
with a registered *independent surrogate*, not the frozen target. The existing
E5B-P physical float64 finalizer and independent gate decide admission. Only
physically changed, source- and target-effective accepted matched VAL pairs
enter logistic calibration. No clean fallback is an adversarial positive.
All-class support is a project descriptive policy, not a Lee sample-size claim.
"""
from __future__ import annotations

import json
import logging
from copy import deepcopy
from dataclasses import asdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from attacks.feature_space.fgsm import FGSMAttack
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.dual_representation import encode_normalized32, _restore_target_physical_protected_inplace
from core.exceptions import ConfigurationError
from core.packet_schema import CICIOMT2024_FIELDS
from core.provenance import (
    _digest_strings, _file_sha256, frozen_model_state_sha256,
    load_split_manifest, manifest_hash, split_indices, validate_research_split_manifest,
    validate_registered_split_protocol, source_revision_sha256,
)
from core.query_meter import ModelQueryMeter
from defenses.multilayer_mahalanobis import LeeMultilayerMahalanobis
from defenses.lee_contract import (
    POLICIES, PRODUCER, PREDICATES, array_digest, batch_content, digest,
    summarize, terminal_reason, validate_config, validate_receipt, logistic_fit_contract,
)
from defenses.empirical_at import _validated_packet_mask
from models.wrapper import PyTorchModelWrapper
from orchestrator.device import configure_process_device
from orchestrator.runner import seed_everything
from .experiment import ExperimentStore
from .factory import _build_model, _cfg, _inject_dynamic_dataset_shape, _instantiate_dataset
from .io import _load_checkpoint, _load_checkpoint_metadata, _normalization_from_checkpoint, _save_json
from .seeds import role_seed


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


class _ObservedRows(Dataset):
    """Return the actual registered row ID alongside target input/occupancy."""
    def __init__(self, x: np.ndarray, labels: np.ndarray, mask: np.ndarray,
                 ids: Sequence[str], allowed: np.ndarray):
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.y = torch.as_tensor(labels, dtype=torch.long)
        self.mask = torch.as_tensor(mask, dtype=torch.bool)
        self.ids = tuple(map(str, ids))
        self.allowed = torch.as_tensor(allowed, dtype=torch.bool)
        if len(self.x) != len(self.y) or len(self.x) != len(self.ids) or len(self.x) != len(self.mask):
            raise ValueError('Observed detector population has mismatched sample lengths')
        if tuple(self.allowed.shape) != tuple(self.x.shape):
            raise ValueError('Detector gradient edit mask must match normalized target input')

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx], self.mask[idx], self.ids[idx], self.allowed[idx]


def _ordered_indices(dataset: Any, ordered_ids: Sequence[str]) -> np.ndarray:
    positions = {str(value): i for i, value in enumerate(dataset.sample_ids)}
    if len(positions) != len(dataset.sample_ids) or any(str(k) not in positions for k in ordered_ids):
        raise ConfigurationError('Detector membership IDs must resolve uniquely in the authoritative dataset')
    return np.asarray([positions[str(k)] for k in ordered_ids], dtype=np.int64)


def _editable_mask(x: np.ndarray, norm: Any, names: tuple[str, ...], valid: np.ndarray,
                   immutable: Sequence[str]) -> np.ndarray:
    # Reuse exactly the attack's directional packet-ownership rules for Lee's
    # optional virtual score perturbation; no physical data is mutated.
    candidate = FGSMAttack(epsilon=0., feature_names=names, immutable_features=tuple(immutable))
    editable = candidate.victim_packet_perturbation_mask(
        torch.as_tensor(x), names, normalization_mean=norm.mean,
        normalization_std=norm.std, valid_mask=valid,
    ).cpu().numpy().astype(bool)
    for idx, name in enumerate(names):
        if name.upper() in {str(v).upper() for v in immutable} | {'DIR', 'FLG'}:
            editable.reshape(len(x), -1, len(names))[:, :, idx] = False
    return editable


def _registered_lee_context(store: ExperimentStore, target_path: Path,
                            config: Mapping[str, Any], seed: int) -> dict[str, Any]:
    """Resolve expected identity from current registered inputs, never detector claims.

    This scoped check deliberately does not rely on the owner's disabled global
    source-revision check. Model construction verifies learned state without a
    forward, so it supplies neither generation feedback nor detector-fit work.
    """
    validate_config(config['detector'])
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
    revision = source_revision_sha256()
    if store.read().get('source_revision_sha256') != revision:
        raise ConfigurationError('Lee experiment source revision differs; recalibrate in a fresh experiment')
    records = {}; manifests = {}
    for role, path, model_cfg, model_seed in (
            ('target', target_path, config['model'], target_seed),
            ('source', source_path, source_cfg, source_seed)):
        store.validate_template(model_cfg.get('checkpoint'), path, model_seed,
                                role='model' if role == 'target' else 'surrogate_model')
        entry = store.require('model', path, seed=model_seed)
        saved = _load_checkpoint_metadata(path)
        manifest = json.loads(path.with_name('split_manifest.json').read_text())
        if (saved.get('source_revision_sha256') != revision
                or saved.get('experiment_id') != store.read()['experiment_id']
                or manifest_hash(manifest) != saved.get('split_manifest_sha256')
                or saved.get('split_manifest_sha256') != entry['split_manifest_sha256']
                or saved.get('model_state_sha256') != entry['model_state_sha256']
                or saved.get('dataset_identity') != manifest.get('identity')):
            raise ConfigurationError('Lee registered model source/split/state identity differs; retrain and recalibrate')
        validate_registered_split_protocol(manifest, config, seed)
        names = tuple(saved['feature_names'])
        norm = _normalization_from_checkpoint(saved, names, role='Lee '+role,
                                               require_unfloored_positive_std=True)
        wrapper = _build_model(model_cfg, (1, *saved['input_shape']), device=torch.device('cpu'),
                               num_classes=int(saved['num_classes']), seed=model_seed)
        _load_checkpoint(wrapper, path, checkpoint_data=saved)
        if not isinstance(wrapper, PyTorchModelWrapper) or frozen_model_state_sha256(wrapper) != entry['model_state_sha256']:
            raise ConfigurationError('Lee registered learned state is inconsistent with checkpoint content')
        normalizer = dict(mean=norm.mean.tolist(), std=norm.std.tolist(),
                          version=saved.get('normalization_version'))
        records[role] = dict(checkpoint=store.relative(path), checkpoint_sha256=_file_sha256(path),
            model_state_sha256=entry['model_state_sha256'], normalizer=normalizer,
            normalizer_sha256=digest(normalizer), seed=model_seed, seed_roles=saved['seed_roles'],
            feature_names=list(names), input_shape=list(saved['input_shape']),
            split_manifest_sha256=saved['split_manifest_sha256'], class_mapping=saved['class_mapping'])
        manifests[role] = manifest
    declared = dict(config['dataset'].get('params') or {})
    declared_names = list(declared.get('fields', CICIOMT2024_FIELDS))
    if declared.get('include_padding_indicator', False):
        declared_names.append(declared.get('padding_indicator_name', 'FEAT_PAD_MASK'))
    if (declared_names != records['target']['feature_names'] or declared.get('max_length',20) != 20
            or declared.get('truncate',True) is not True
            or _file_sha256(Path(declared.get('path',''))) != manifests['target']['identity']['source_sha256']):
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
    return dict(experiment_id=store.read()['experiment_id'], producer=deepcopy(PRODUCER),
        source_revision_sha256=revision, gatekeeper_sha256=gate_revision,
        split_manifest_sha256=manifest_hash(manifests['target']),
        logistic_fit=logistic_fit_contract(),
        dataset_identity=manifests['target']['identity'], class_mapping=records['target']['class_mapping'],
        train_ids=manifests['target']['train_ids'], validation_ids=manifests['target']['validation_ids'],
        test_ids=manifests['target']['test_ids'], **records,
        fit_critical=dict(covariance_ridge=float(dc.get('covariance_ridge', 1e-5)),
                          preprocessing_magnitude=float(dc.get('preprocessing_magnitude', 0.))),
        threat_contract=dict(immutable_features=list(config['dataset'].get('immutable_features', ('DIR','FLG'))),
                             clip_ranges=dict(config['dataset'].get('clip_ranges') or {})))


def _gate(norm, dataset):
    return UniversalConstraintGatekeeper(strict=True, normalization_mean=norm.mean,
        normalization_std=norm.std, padding_values=getattr(dataset, 'pad_values', None),
        padding_indicator_name=(getattr(dataset, 'padding_indicator_name', None)
                               if getattr(dataset, 'include_padding_indicator', False) else None))


def _clean_admission(physical, norm, names, mask, dataset, ranges):
    encoded = encode_normalized32(physical, names, norm.mean, norm.std)
    gate = _gate(norm, dataset).validate(encoded, names, authoritative_physical=physical,
                                       original_physical=physical, valid_mask=mask)
    rules = sorted({v.rule for v in gate.violations})
    view = physical.reshape(len(physical),20,len(names))
    for name, (lo, hi) in ranges.items():
        if np.any(((view[..., names.index(name)] < lo) | (view[..., names.index(name)] > hi)) & mask):
            rules.append('declared_range_'+name)
    return bool(gate.accepted.all() and not rules), sorted(set(rules))


def _structurally_potential(physical, mask, names, immutable, ranges):
    view = physical.reshape(20, len(names))
    owned = mask.reshape(20) & (view[:,names.index('DIR')] == 0.)
    for j, name in enumerate(names):
        if name in {'PL','IAT','WIN','TTL'} - set(immutable):
            lo, hi = ranges[name]
            hi = min(hi, {'PL':1500, 'WIN':65535, 'TTL':255}.get(name, hi))
            if name != 'IAT': lo, hi = np.ceil(lo), np.floor(hi)
            if np.any(owned & ((view[:,j] > lo) | (view[:,j] < hi))):
                return True
    return False


def _validate_target_ownership_domain(norm, names, shape, immutable):
    """Certify virtual-score masks for both legal DIR values at every position.

    This normalizer-domain check uses no dataset observations or model queries.
    Inverse float32 aliasing must never turn a victim packet into an editable
    virtual-score coordinate, including on future held-out records.
    """
    physical = np.zeros((2,*shape),dtype=np.float64)
    physical.reshape(2,20,len(names))[1,:,names.index('DIR')] = 1.
    encoded = encode_normalized32(physical,names,norm.mean,norm.std)
    mask = np.ones((2,20),dtype=bool)
    actual = _editable_mask(encoded,norm,names,mask,immutable).reshape(2,20,len(names))
    expected = np.zeros_like(actual);expected[0] = True
    for name in set(immutable) | {'DIR','FLG'}:
        expected[:,:,names.index(name)] = False
    if not np.array_equal(actual,expected):
        raise ConfigurationError('Lee target normalization cannot preserve authoritative packet ownership')


def _save_receipt(cfg, receipt, status, error=None, defender_work=None):
    evidence = deepcopy(receipt)
    evidence.update(status=status, error=error, defender_model_work=defender_work or {})
    _save_json(Path(cfg['output_dir'])/'lee_calibration_receipt.json', evidence)


def _admit_pair(pristine, proposed, source_shape, source_norm, target_norm, names,
                mask, dataset, immutable, ranges, budget):
    """Independent final admission and numerical P/S/Q; no model/query interface."""
    if proposed.dtype != np.float64 or pristine.dtype != np.float64 or proposed.shape != pristine.shape:
        raise ValueError('Pair admission requires aligned authoritative physical64')
    physical = np.array(proposed, copy=True)
    _restore_target_physical_protected_inplace(physical, pristine, names,
        immutable_features=immutable, valid_mask=mask)
    encoded = encode_normalized32(physical, names, target_norm.mean, target_norm.std)
    clean_target = encode_normalized32(pristine, names, target_norm.mean, target_norm.std)
    final_source = encode_normalized32(physical.reshape(1,*source_shape), names, source_norm.mean, source_norm.std)
    clean_source = encode_normalized32(pristine.reshape(1,*source_shape), names, source_norm.mean, source_norm.std)
    observation = dict(D=True, P=bool(np.any(physical != pristine)),
        S=bool(np.any(final_source != clean_source)), Q=bool(np.any(encoded != clean_target)),
        candidate_physical_sha256=array_digest(physical[0]),
        candidate_source_sha256=array_digest(final_source[0]),
        candidate_target_sha256=array_digest(encoded[0]),
        normalized_linf=float(np.max(np.abs(final_source.astype(np.float64)-clean_source.astype(np.float64)))))
    try:
        gate = _gate(target_norm, dataset).validate(encoded, names,
            authoritative_physical=physical, original_physical=pristine, valid_mask=mask,
            attack_budget=budget, budget_normalization_mean=source_norm.mean,
            budget_normalization_std=source_norm.std)
        _, declared_rules = _clean_admission(physical,target_norm,names,mask,dataset,ranges)
        rules = sorted({v.rule for v in gate.violations} | set(declared_rules))
        observation.update(G=bool(gate.accepted[0] and not rules), gate_rules=rules)
    except (ValueError, TypeError, RuntimeError) as exc:
        observation.update(G=False, gate_rules=['gate_error'], error=f'{type(exc).__name__}: {exc}')
    return observation, physical, encoded


def load_registered_lee_detector(store, target_path, config, seed):
    """Shared evaluator/review loader; membership-only, no feature access."""
    path = store.detector_path(target_path)
    entry = store.require('detector', path, seed=role_seed(config, 'target', seed))
    payload = _load_checkpoint_metadata(path)
    if (payload.get('state_dict') or {}).get('version') != 3:
        raise ConfigurationError('Incompatible Lee detector schema; v3 required, old artifacts invalid after source revision; recalibrate')
    context = _registered_lee_context(store, target_path, config, seed)
    state = payload.get('state_dict') or {}
    detector = LeeMultilayerMahalanobis(**dict(config['detector'].get('params') or {}))
    detector.load_state_dict(state, expected_context=context,
                             expected_receipt_sha256=entry.get('calibration_receipt_sha256'))
    receipt = state['calibration_receipt']
    if (entry.get('calibration_receipt_sha256') != digest(receipt)
            or entry.get('schema_version') != 3
            or entry.get('context_sha256') != digest(context)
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


def calibrate_detector_seed(*, config: Mapping[str, Any], seed: int, gpu: str,
                            logger: logging.Logger | None = None,
                            progress: Any = None) -> Mapping[str, float]:
    """Fit/validate/publish a *complete* Lee state under the existing registry.

    Requires the independently registered target and surrogate beforehand.
    Publication is atomic under ExperimentStore and does not edit either
    classifier checkpoint. This is a detector-only experiment action.
    """
    cfg = _cfg(config)
    detector_cfg = dict(cfg.get('detector') or {})
    if not detector_cfg.get('enabled') or detector_cfg.get('name') != LeeMultilayerMahalanobis.REGISTRY_NAME:
        raise ConfigurationError('calibrate_detector requires enabled Lee multilayer detector')
    validate_config(detector_cfg)
    if str((cfg.get('evaluation') or {}).get('strict_constraints', True)).lower() == 'false':
        raise ConfigurationError('Detector calibration requires strict physical admission')
    dc = dict(detector_cfg.get('params') or {})
    calibration_epsilon = float(detector_cfg['calibration_epsilon'])
    device = configure_process_device(gpu).torch_device
    target_seed = role_seed(cfg, 'target', seed)
    source_seed = role_seed(cfg, 'surrogate', seed)
    seed_everything(role_seed(cfg, 'detector', target_seed))
    _inject_dynamic_dataset_shape(cfg)
    dataset = _instantiate_dataset(cfg)
    x_raw, labels = dataset.raw_arrays()
    if not isinstance(x_raw, np.ndarray):
        raise ConfigurationError('Lee requires an authoritative physical64 NumPy array')
    labels = np.asarray(labels)
    if (labels.ndim != 1 or labels.dtype.kind not in 'iu' or np.any(labels < 0)
            or (labels.dtype.kind == 'u' and np.any(labels > np.iinfo(np.int64).max))):
        raise ConfigurationError('Lee requires integer native labels without coercion or relabeling')
    labels = labels.astype(np.int64,copy=False)
    names = tuple(dataset.feature_names)
    if x_raw.dtype != np.float64:
        raise ConfigurationError('Lee calibration requires authoritative float64 physical inputs')
    # Reject the original bitmap before any checkpoint/model/normalizer access;
    # Boolean coercion here would erase evidence of corrupt authoritative input.
    raw_mask = getattr(dataset, 'valid_mask', None)
    if raw_mask is not None and getattr(raw_mask,'dtype',None) not in (np.dtype('bool'),torch.bool):
        raise ConfigurationError('Lee authoritative valid_mask must be exact binary Boolean, without coercion')
    mask = _validated_packet_mask(raw_mask,
        sample_count=len(labels), input_shape=tuple(x_raw.shape),
        feature_count=len(names)).cpu().numpy()
    store = ExperimentStore(cfg.get('experiment_dir'), dataset=cfg['dataset']['name'])
    model_cfg = dict(cfg['model'])
    target_path = store.model_path(model_cfg['name'], model_cfg.get('training', {}).get('defense_mode', 'none'), target_seed)
    store.validate_template(model_cfg.get('checkpoint'), target_path, target_seed, role='model')
    store.require('model', target_path, seed=target_seed)
    saved_target = _load_checkpoint_metadata(target_path)
    if saved_target.get('experiment_id') != store.read()['experiment_id']:
        raise ConfigurationError('Detector target is outside this experiment')
    split_seed = int(saved_target.get('seed_roles', {}).get('split', target_seed))
    manifest = load_split_manifest(target_path.parent / 'split_manifest.json', dataset, labels, split_seed,
                                   expected_hash=saved_target['split_manifest_sha256'])
    if saved_target.get('dataset_identity') != manifest['identity'] or saved_target.get('class_mapping') != dataset.class_mapping:
        raise ConfigurationError('Detector training dataset/split differs from the target checkpoint')
    if manifest_hash(manifest) != saved_target['split_manifest_sha256']:
        raise ConfigurationError('Detector split hash differs from target checkpoint')
    validate_registered_split_protocol(manifest, cfg, seed)
    if manifest['split_policy']['policy'] == 'research':
        validate_research_split_manifest(manifest, labels, dataset)
    surrogate_cfg = dict(cfg.get('surrogate_model') or {})
    if not surrogate_cfg or not surrogate_cfg.get('enabled', True):
        raise ConfigurationError('Lee calibration needs independently registered surrogate')
    source_path = store.model_path(surrogate_cfg['name'], 'none', source_seed, role='surrogates')
    store.validate_template(surrogate_cfg.get('checkpoint'), source_path, source_seed, role='surrogate_model')
    store.require('model', source_path, seed=source_seed)
    if source_path == target_path:
        raise ConfigurationError('Lee calibration cannot train an attack with its frozen target')
    saved_source = _load_checkpoint_metadata(source_path)
    if saved_source.get('model_state_sha256') == saved_target['model_state_sha256']:
        raise ConfigurationError('Lee calibration source has identical target weights; independent source required')
    # Lee's original TRAIN/VAL roles are unchanged. The mandatory NIDS shape
    # adaptation permits only flattening of the same ordered physical coordinates;
    # each checkpoint retains its own signed layout-specific split manifest.
    source_manifest = json.loads((source_path.parent / 'split_manifest.json').read_text(encoding='utf-8'))
    if (manifest_hash(source_manifest) != saved_source.get('split_manifest_sha256')
            or saved_source.get('dataset_identity') != source_manifest.get('identity')
            or saved_source.get('class_mapping') != saved_target.get('class_mapping')
            or store._canonical_split(source_manifest) != store._canonical_split(manifest)):
        raise ConfigurationError('Surrogate and target memberships/schema must share this registered split')
    validate_registered_split_protocol(source_manifest, cfg, seed)
    target_norm = _normalization_from_checkpoint(saved_target, names, role='Lee target', require_unfloored_positive_std=True)
    source_norm = _normalization_from_checkpoint(saved_source, names, role='Lee surrogate', require_unfloored_positive_std=True)
    target = _build_model(model_cfg, (len(labels), *saved_target['input_shape']),
                          device=device, num_classes=int(saved_target['num_classes']), seed=target_seed)
    _load_checkpoint(target, target_path, checkpoint_data=saved_target)
    if not isinstance(target, PyTorchModelWrapper) or frozen_model_state_sha256(target) != saved_target['model_state_sha256']:
        raise ConfigurationError('Lee requires exact registered PyTorch target state')
    source_model_cfg = {'name': surrogate_cfg['name'], 'params': surrogate_cfg.get('params', {})}
    source = _build_model(source_model_cfg, (len(labels), *saved_source['input_shape']),
                          device=device, num_classes=int(saved_source['num_classes']), seed=source_seed)
    _load_checkpoint(source, source_path, checkpoint_data=saved_source)
    if not isinstance(source, PyTorchModelWrapper) or frozen_model_state_sha256(source) != saved_source['model_state_sha256']:
        raise ConfigurationError('Lee calibration requires independently fitted differentiable surrogate')
    if np.prod(saved_source['input_shape']) != np.prod(saved_target['input_shape']):
        raise ConfigurationError('Surrogate/target input topology cannot be bijectively aligned')
    context = _registered_lee_context(store, target_path, cfg, seed)
    store.preflight_new('detector', store.detector_path(target_path))
    train_ids, val_ids, test_ids = (context[k] for k in ('train_ids', 'validation_ids', 'test_ids'))
    tr = _ordered_indices(dataset, train_ids)
    va = _ordered_indices(dataset, val_ids)
    classes = sorted(context['class_mapping'].values())
    if len(classes) < 2 or classes != list(range(len(classes))):
        raise ConfigurationError('Lee requires the complete registered native class schema')
    immutable = tuple(cfg['dataset'].get('immutable_features', ('DIR', 'FLG')))
    ranges = dict(cfg['dataset'].get('clip_ranges') or {})
    batch_size = int(dc.get('score_batch_size', 1024))
    target_shape, source_shape = tuple(saved_target['input_shape']), tuple(saved_source['input_shape'])
    # The producer is explicit and independent of ordinary evaluation cfg.attack.
    attack = FGSMAttack(epsilon=.01, targeted=True, target_label=0,
        feature_names=names, immutable_features=immutable, clip_ranges=ranges,
        physical_finalizer='hard_linf_budget_aware').bind_model(source)
    def encode(physical, norm, shape):
        return encode_normalized32(physical.reshape(len(physical), *shape), names, norm.mean, norm.std)
    def rows(arr, positions, ids, allowed):
        return DataLoader(_ObservedRows(arr, labels[positions], mask[positions], ids, allowed),
                          batch_size=batch_size, shuffle=False, num_workers=0)
    norm_train = encode(x_raw[tr], target_norm, target_shape)
    norm_val = encode(x_raw[va], target_norm, target_shape)
    allowed_train = _editable_mask(norm_train, target_norm, names, mask[tr], immutable)
    allowed_val = _editable_mask(norm_val, target_norm, names, mask[va], immutable)
    # Retain even invalid TRAIN content in refusal diagnostics; successful core
    # fitting independently checks its finite observed inputs against this list.
    train_content = [dict(id=train_ids[j], label=int(labels[index]),
        encoded_sha256=array_digest(norm_train[j]), mask_sha256=array_digest(mask[index]),
        allowed_sha256=array_digest(allowed_train[j])) for j,index in enumerate(tr)]
    attempts = []
    train_errors = []
    for index in tr:
        try:
            ok, rules = _clean_admission(x_raw[index:index+1], source_norm, names,
                                         mask[index:index+1], dataset, ranges)
        except (ValueError, TypeError, RuntimeError) as exc:
            ok, rules = False, [str(exc)]
        if not ok:
            train_errors.append(dict(id=str(dataset.sample_ids[index]), rules=rules))
    for j, index in enumerate(va):
        pristine = x_raw[index:index+1]
        vm = mask[index:index+1]
        source_clean = encode(pristine, source_norm, source_shape)
        try:
            clean, clean_rules = _clean_admission(pristine, source_norm, names, vm, dataset, ranges)
        except (ValueError, TypeError, RuntimeError) as exc:
            clean, clean_rules = False, [str(exc)]
        attempts.append(dict(id=val_ids[j], label=int(labels[index]),
            C=clean, D=False, G=False, P=False, S=False, Q=False, attempted=False,
            structurally_potential=bool(clean and _structurally_potential(pristine, vm, names, immutable, ranges)),
            reason='not_attempted', error=None, clean_rules=clean_rules, gate_rules=[],
            plugin_queries=None, inference_records=0, gradient_forward_records=0, normalized_linf=None,
            clean_physical_sha256=array_digest(pristine.reshape(1,*target_shape)[0]),
            clean_source_sha256=array_digest(source_clean[0]), clean_target_sha256=array_digest(norm_val[j]),
            candidate_physical_sha256=None, candidate_source_sha256=None, candidate_target_sha256=None,
            mask_sha256=array_digest(vm[0]), allowed_sha256=array_digest(allowed_val[j])))
    receipt = dict(version=3, policies=deepcopy(POLICIES), context=context,
        train_ids=train_ids, validation_ids=val_ids, test_ids=test_ids,
        calibration_membership_sha256=_digest_strings(val_ids),
        accepted_validation_ids=[], accepted_membership_sha256=_digest_strings([]),
        train_content=train_content, attempts=attempts, generation_batch_size=1,
        claim_scope='descriptive_coverage_only_no_efficacy_or_inference')
    def refresh():
        receipt['summary'] = summarize(attempts, classes, train_content)
    refresh()
    impossible = [c for c in classes if not any(r['label'] == c and r['structurally_potential'] for r in attempts)]
    target_errors = []
    try:
        _validate_target_ownership_domain(target_norm,names,target_shape,immutable)
        clean_positions = np.asarray([j for j,r in enumerate(attempts) if r['C']],dtype=np.int64)
        if not np.isfinite(norm_train).all() or not np.isfinite(norm_val[clean_positions]).all():
            raise ConfigurationError('Lee target encoding is nonfinite on clean TRAIN/VAL')
    except (ValueError,TypeError,RuntimeError) as exc:
        target_errors.append(str(exc))
    if train_errors or target_errors or set(labels[tr].tolist()) != set(classes) or impossible:
        receipt['train_errors'] = train_errors
        receipt['target_representation_errors'] = target_errors
        error = f'Lee preflight refused: invalid/missing TRAIN support or VAL clean/structural support for classes {impossible}'
        _save_receipt(cfg, receipt, 'preflight_refused', error)
        raise ConfigurationError(error)
    # Independent target guard covers generation, admission and freezing A.
    # Singleton calls give exact costs even when an individual generation fails.
    selected = []; adversarial = []
    if progress is not None:
        progress('lee_surrogate_validation_generation')
    with ModelQueryMeter(target, forbidden=True) as forbidden_target:
        for j, index in enumerate(va):
            row = attempts[j]
            row['attempted'] = True
            pristine = np.array(x_raw[index:index+1].reshape(1,*source_shape), copy=True)
            pristine.setflags(write=False)
            vm = mask[index:index+1]
            source_input = encode(pristine, source_norm, source_shape)
            pristine_target = pristine.reshape(1,*target_shape)
            with ModelQueryMeter(source) as meter:
                try:
                    with source.attack_mask_context(vm):
                        result = attack.generate(source_input, labels[index:index+1],
                            normalization_mean=source_norm.mean, normalization_std=source_norm.std,
                            valid_mask=vm, _clean_authoritative_physical=pristine)
                    query = np.asarray(result.queries)
                    if query.shape != (1,) or query.dtype.kind not in 'iu' or query[0] < 0:
                        raise ValueError('Malformed per-record plugin query cost')
                    row['plugin_queries'] = int(query[0])
                    raw = result.authoritative_physical
                    raw = raw.detach().cpu().numpy() if isinstance(raw, torch.Tensor) else np.asarray(raw)
                    if raw.dtype != np.float64 or raw.shape != source_input.shape or not np.isfinite(raw).all():
                        raise ValueError('Generation must return aligned finite authoritative physical64')
                    source_candidate = encode(raw, source_norm, source_shape)
                    observed = result.adversarial
                    observed = observed.detach().cpu().numpy() if isinstance(observed, torch.Tensor) else np.asarray(observed)
                    if observed.dtype != np.float32 or not np.array_equal(observed.view('u4'), source_candidate.view('u4')):
                        raise ValueError('Source result differs from canonical forward encoding')
                    observation, physical, encoded = _admit_pair(pristine_target,
                        raw.reshape(1,*target_shape), source_shape, source_norm, target_norm,
                        names, vm, dataset, immutable, ranges, attack.final_budget_contract())
                    row.update(observation)
                    if all(row[k] for k in PREDICATES):
                        selected.append(j)
                        adversarial.append(encoded[0])
                except Exception as exc:
                    row['error'] = f'{type(exc).__name__}: {exc}'
                    if row['D'] and not row['G'] and not row['gate_rules']:
                        row['gate_rules'] = ['gate_error']
                finally:
                    row['inference_records'] = meter.counts.inference_records
                    row['gradient_forward_records'] = meter.counts.gradient_forward_records
                    row['reason'] = terminal_reason(row)
    receipt['target_generation_work'] = asdict(forbidden_target.counts)
    receipt['accepted_validation_ids'] = [val_ids[j] for j in selected]
    receipt['accepted_membership_sha256'] = _digest_strings(receipt['accepted_validation_ids'])
    refresh()
    _save_receipt(cfg, receipt, 'attempts_complete')
    try:
        validate_receipt(receipt)
    except ValueError as exc:
        _save_receipt(cfg, receipt, 'post_attempt_refused', str(exc))
        raise ConfigurationError(str(exc)) from exc
    # A is immutable in meaning before any target feature/score work starts.
    chosen = np.asarray(selected, dtype=np.int64)
    pair_ids = receipt['accepted_validation_ids']
    detector = LeeMultilayerMahalanobis(**dc)
    defender_work = {}
    try:
        if progress is not None:
            progress('lee_clean_train_fit')
        with ModelQueryMeter(target) as fit_meter:
            detector.fit(rows(norm_train, tr, train_ids, allowed_train), target,
                registered_train_ids=train_ids, registered_split_manifest_sha256=manifest_hash(manifest))
        defender_work['gaussian_fit'] = asdict(fit_meter.counts)
        if progress is not None:
            progress('lee_validation_calibration')
        with ModelQueryMeter(target) as calibration_meter:
            detector.calibrate(rows(norm_val[chosen], va[chosen], pair_ids, allowed_val[chosen]),
                rows(np.stack(adversarial), va[chosen], pair_ids, allowed_val[chosen]), target,
                partition='validation', membership_sha256=_digest_strings(val_ids),
                registered_validation_ids=val_ids, registered_split_manifest_sha256=manifest_hash(manifest),
                attack_source=('registered_independent_surrogate:nids.pt:'+_file_sha256(source_path)+':targeted_fgsm_eps0.01'),
                calibration_receipt=receipt)
        defender_work['logistic_calibration_features'] = asdict(calibration_meter.counts)
    except Exception as exc:
        for name, local in [('gaussian_fit', 'fit_meter'), ('logistic_calibration_features', 'calibration_meter')]:
            if local in locals(): defender_work[name] = asdict(locals()[local].counts)
        _save_receipt(cfg, receipt, 'fit_refused', f'{type(exc).__name__}: {exc}', defender_work)
        raise
    detector_path = store.detector_path(target_path)
    payload = dict(name=detector.REGISTRY_NAME, params=dc, state_dict=detector.state_dict(),
        seed=target_seed, fit_split='train', target_model_state_sha256=saved_target['model_state_sha256'],
        split_manifest_sha256=manifest_hash(manifest), train_membership_sha256=_digest_strings(train_ids),
        validation_membership_sha256=_digest_strings(val_ids),
        accepted_membership_sha256=receipt['accepted_membership_sha256'],
        surrogate_checkpoint_sha256=_file_sha256(source_path), calibration_epsilon=.01,
        calibration_accepted_count=len(selected), calibration_population_count=len(va),
        defender_model_work=defender_work, detector_only=True)
    try:
        store.publish_detector(detector_path, payload, seed=target_seed,
            target_state_sha256=saved_target['model_state_sha256'], split_hash=manifest_hash(manifest),
            configuration=cfg, workflow_seed=seed,
            population_evidence=_LeePopulationEvidence(_LEE_WORKFLOW_AUTHORITY, receipt))
    except Exception as exc:
        _save_receipt(cfg, receipt, 'publication_refused', f'{type(exc).__name__}: {exc}', defender_work)
        raise
    _save_receipt(cfg, receipt, 'published', defender_work=defender_work)
    if progress is not None:
        progress('lee_detector_registered', status='completed')
    if logger is not None:
        logger.info('Lee v3 matched calibration seed=%s pairs=%s/%s checkpoint=%s',
                    target_seed, len(selected), len(va), detector_path)
    total = receipt['summary']['total']
    return dict(lee_train_sample_count=float(len(tr)), lee_validation_sample_count=float(len(va)),
        lee_calibration_accepted_count=float(len(selected)), lee_detector_only=1.,
        lee_surrogate_gradient_forward_records=float(total['gradient_forward_records']),
        lee_surrogate_inference_records=float(total['inference_records']))
