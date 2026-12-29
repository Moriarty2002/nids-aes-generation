"""Canonical Lee v3 identity and matched-population checks, not detector equations.

E5C/E5D require independently admitted, physically and encoder-effective pairs.
The workflow verifies physical evidence; the core checks its observed populations;
the existing registry authenticates publication. A self-consistent receipt alone
does not prove that an independent gate or a registered model was used.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping

import numpy as np
import torch
import sklearn
from sklearn.linear_model import LogisticRegression

from core.exceptions import ConfigurationError
from core.provenance import _digest_strings

LEE = 'mahalanobis_multilayer_val_calibrated'
RF_LEE = 'rf_mahalanobis_ensemble_val_calibrated'
CALIBRATED_DETECTORS = frozenset((LEE, RF_LEE))
RF_REPRESENTATION = 'ordered_tree_leaf_class_probabilities_v1'

POLICIES = dict(calibration_population_policy='accepted_pairs_v2',
                calibration_projection_policy='hard_linf_budget_aware_v1',
                calibration_support_policy='all_registered_classes_descriptive_v1',
                calibration_epsilon=0.01)
PRODUCER = dict(name='fgsm', targeted=True, target_label=0, epsilon=0.01,
                norm='linf', source_role='surrogate_model',
                physical_finalizer='hard_linf_budget_aware',
                physical_finalizer_version='hard_linf_budget_aware_v1')
PREDICATES = ('C', 'D', 'G', 'P', 'S', 'Q')
REASONS = ('invalid_clean', 'generation_failed', 'gate_rejected', 'physical_noop',
           'source_encoded_noop', 'target_encoded_noop')


def logistic_fit_contract():
    kwargs = dict(solver='lbfgs', max_iter=500, random_state=0)
    return dict(call=kwargs, effective_parameters=LogisticRegression(**kwargs).get_params(),
                sklearn_version=sklearn.__version__)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def array_digest(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    a = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str((a.dtype.str, a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def validate_config(config):
    rf = config.get('name') == RF_LEE
    allowed = {'enabled', 'name', 'params', 'checkpoint'} | set(POLICIES)
    if rf:
        allowed.add('calibration_per_class')
        limit = config.get('calibration_per_class')
        if type(limit) is not int or limit < 1:
            raise ConfigurationError('RF calibration_per_class must be a positive integer')
    if (set(config) - allowed or any(config.get(k) != v or isinstance(config.get(k), bool)
                                    for k, v in POLICIES.items())
            or config.get('checkpoint') is not None):
        raise ConfigurationError('Canonical Lee policy required; legacy configuration is invalid; recalibrate with detector=lee_multilayer')
    params = dict(config.get('params') or {})
    if set(params) - {'covariance_ridge','score_batch_size','preprocessing_magnitude'}:
        raise ConfigurationError('Unknown canonical Lee fit/scoring parameter')
    try:
        ridge = params.get('covariance_ridge', 1e-5)
        batch = params.get('score_batch_size',1024)
        magnitude = params.get('preprocessing_magnitude',0.)
        if (not np.isfinite(ridge) or ridge <= 0 or isinstance(batch,bool) or int(batch) != batch or batch < 1
                or not np.isfinite(magnitude) or magnitude < 0 or (rf and magnitude != 0)):
            raise ValueError('invalid finite domain')
    except (ValueError,TypeError,OverflowError) as exc:
        raise ConfigurationError('Invalid canonical Lee fit/scoring parameter') from exc


def batch_content(batch):
    if not isinstance(batch, (list, tuple)) or len(batch) < 5:
        raise ValueError('Matched Lee loaders require input, native label, mask, IDs and edit mask')
    def numpy(v):
        return v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
    x, y, mask, ids, allowed = batch[:5]
    x, y, mask, allowed = map(numpy, (x, y, mask, allowed))
    ids = tuple(map(str, ids.detach().cpu().tolist() if isinstance(ids, torch.Tensor) else ids))
    if (x.dtype != np.float32 or y.dtype.kind not in 'iu' or y.shape != (len(x),)
            or mask.dtype != np.bool_ or mask.ndim != 2 or len(mask) != len(x)
            or allowed.dtype != np.bool_ or allowed.shape != x.shape or len(ids) != len(x)
            or not np.isfinite(x).all()):
        raise ValueError('Invalid matched Lee loader types, shapes or finite domain')
    return [dict(id=i, label=int(y[j]), encoded_sha256=array_digest(x[j]),
                 mask_sha256=array_digest(mask[j]), allowed_sha256=array_digest(allowed[j]))
            for j, i in enumerate(ids)]


def terminal_reason(row):
    if not row['attempted']:
        return 'not_attempted'
    return next((reason for key, reason in zip(PREDICATES, REASONS) if not row[key]), 'accepted')


def summarize(attempts, classes, train_content=()):
    def population(rows, train):
        n = len(rows); clean = sum(r['C'] for r in rows); used = sum(all(r[k] for k in PREDICATES) for r in rows)
        rules = Counter(k for r in rows for k in r['gate_rules'])
        return dict(train=train, original_validation=n, clean_admissible=clean,
                    structurally_potential=sum(r['structurally_potential'] for r in rows),
                    generation_attempted=sum(r['attempted'] for r in rows),
                    **{name: sum(r[key] for r in rows) for name, key in
                       [('generation_completed','D'), ('gated','G'), ('physically_changed','P'),
                        ('source_effective','S'), ('target_effective','Q')]},
                    used_pairs=used, terminal_reasons=dict(Counter(terminal_reason(r) for r in rows)),
                    gate_rule_counts=dict(rules), gate_rejection_union=sum(bool(r['gate_rules']) for r in rows),
                    plugin_queries=sum(r['plugin_queries'] or 0 for r in rows),
                    plugin_queries_unavailable=sum(r['plugin_queries'] is None for r in rows),
                    inference_records=sum(r['inference_records'] for r in rows),
                    gradient_forward_records=sum(r['gradient_forward_records'] for r in rows),
                    pairs_per_validation=used/n if n else None,
                    pairs_per_validation_undefined_reason=None if n else 'no_validation_members',
                    pairs_per_clean=used/clean if clean else None,
                    pairs_per_clean_undefined_reason=None if clean else 'no_clean_validation_members')
    return dict(total=population(attempts, len(train_content)), per_class={str(c): population(
        [r for r in attempts if r['label'] == c], sum(r['label'] == c for r in train_content)) for c in classes})


def validate_receipt(receipt):
    """Check full membership and evidence consistency before touching a target."""
    if not isinstance(receipt, Mapping) or receipt.get('version') != 3:
        raise ValueError('Canonical matched Lee v3 provenance receipt required; recalibrate')
    try:
        if receipt['policies'] != POLICIES or receipt['context']['producer'] != PRODUCER:
            raise ValueError('Invalid canonical Lee producer/policy')
        parts = [receipt[k] for k in ('train_ids', 'validation_ids', 'test_ids')]
        if any(type(p) is not list or not p or any(not isinstance(i, str) for i in p) or len(p) != len(set(p)) for p in parts):
            raise ValueError('Full TRAIN/validation/TEST IDs must be nonempty and unique')
        t, v, h = map(set, parts)
        if t & v or t & h or v & h:
            raise ValueError('Lee TRAIN/validation/TEST membership overlap')
        a = receipt['accepted_validation_ids']
        if (type(a) is not list or not a or len(a) != len(set(a)) or a != [i for i in parts[1] if i in set(a)]
                or receipt['calibration_membership_sha256'] != _digest_strings(parts[1])
                or receipt['accepted_membership_sha256'] != _digest_strings(a)):
            raise ValueError('Full validation versus ordered accepted membership mismatch')
        context = receipt['context']
        if context.get('detector_method') == RF_LEE:
            full = context['full_validation_ids']
            held = context['held_out_validation_ids']
            if (not full or not held or len(full) != len(set(full)) or len(held) != len(set(held))
                    or set(full) != v | set(held) or v & set(held)
                    or set(full) & (t | h)
                    or parts[1] != [i for i in full if i in v]
                    or held != [i for i in full if i not in v]
                    or context['validation_selection'] != 'stratified_id_sha256_v1'
                    or context['target']['representation'] != RF_REPRESENTATION
                    or context['fit_critical']['preprocessing_magnitude'] != 0.):
                raise ValueError('RF calibration and held-out validation membership differ')
        if parts != [context[k] for k in ('train_ids', 'validation_ids', 'test_ids')]:
            raise ValueError('Full T/V/H membership differs from registered context')
        if context['source']['model_state_sha256'] == context['target']['model_state_sha256']:
            raise ValueError('Lee requires independent surrogate learned state')
        classes = sorted(context['class_mapping'].values())
        if len(classes) < 2 or any(type(c) is not int for c in classes) or classes != list(range(len(classes))):
            raise ValueError('Lee requires the complete registered native class schema')
        if (context['logistic_fit'] != logistic_fit_contract()
                or receipt['generation_batch_size'] != 1
                or receipt['claim_scope'] != 'descriptive_coverage_only_no_efficacy_or_inference'
                or any(receipt['target_generation_work'].values())):
            raise ValueError('Lee fit/work/claim contract differs from canonical preparation')
        train = receipt['train_content']
        if [r['id'] for r in train] != parts[0] or set(r['label'] for r in train) != set(classes):
            raise ValueError('Observed TRAIN content/class support mismatch')
        rows = receipt['attempts']
        if [r['id'] for r in rows] != parts[1]:
            raise ValueError('Attempt ledger must contain every validation ID exactly once in order')
        for row in rows:
            if (type(row['label']) is not int or row['label'] not in classes or any(type(row[k]) is not bool for k in
                    (*PREDICATES, 'structurally_potential', 'attempted')) or not row['attempted']
                    or row['reason'] != terminal_reason(row)
                    or row['gate_rules'] != sorted(set(row['gate_rules']))):
                raise ValueError('Invalid validation predicate/terminal reason ledger')
            if not row['D'] and any(row[k] for k in ('G','P','S','Q')):
                raise ValueError('Incomplete generation cannot supply final-candidate predicates')
            for key in ('inference_records', 'gradient_forward_records'):
                if type(row[key]) is not int or row[key] < 0:
                    raise ValueError('Invalid per-record surrogate model costs')
            q = row['plugin_queries']
            if q is not None and (type(q) is not int or q < 0):
                raise ValueError('Invalid plugin query costs')
            if row['G'] and (not row['D'] or row['gate_rules'] or row['normalized_linf'] is None
                    or not 0 <= row['normalized_linf'] <= max(.01, float(np.float32(.01)))):
                raise ValueError('Independent gate/budget receipt mismatch')
            for key in ('clean_physical_sha256', 'clean_source_sha256', 'clean_target_sha256',
                        'mask_sha256', 'allowed_sha256'):
                if not valid_sha(row[key]):
                    raise ValueError('Incomplete pair content/mask provenance')
            if row['D'] and any(not valid_sha(row[k]) for k in
                    ('candidate_physical_sha256', 'candidate_source_sha256', 'candidate_target_sha256')):
                raise ValueError('Incomplete final-candidate provenance')
        if a != [r['id'] for r in rows if all(r[k] for k in PREDICATES)]:
            raise ValueError('Accepted A differs from independently recomputed predicates')
        if set(r['label'] for r in rows if r['id'] in set(a)) != set(classes):
            raise ValueError('Missing accepted pairs for a registered class')
        if receipt['summary'] != summarize(rows, classes, train):
            raise ValueError('Class/candidate/cost receipt was changed')
        for key in ('split_manifest_sha256', 'source_revision_sha256', 'gatekeeper_sha256'):
            if not valid_sha(context[key]):
                raise ValueError('Invalid Lee source/split/gate identity')
        for role in ('source', 'target'):
            model = context[role]
            if not all(valid_sha(model[k]) for k in ('checkpoint_sha256', 'model_state_sha256', 'normalizer_sha256')):
                raise ValueError('Invalid model/normalizer provenance')
            if digest(model['normalizer']) != model['normalizer_sha256']:
                raise ValueError('Normalizer content differs from registered identity')
        digest(receipt)  # rejects nonfinite/unsupported JSON values, including rejected rows
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError('Incomplete canonical matched Lee provenance receipt') from exc
    return receipt


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)
