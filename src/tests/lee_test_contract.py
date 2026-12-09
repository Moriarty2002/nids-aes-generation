"""Unregistered receipts for Lee equation fixtures, never physical/workflow evidence.

These abstract low-dimensional inputs preserve historical numerical goldens.
Their invented checkpoint identity cannot pass the registered publisher. Actual
physical admission and independently trained states are tested separately.
"""
from copy import deepcopy
from defenses.lee_contract import POLICIES, PRODUCER, batch_content, digest, summarize, logistic_fit_contract
from core.provenance import _digest_strings


def equation_receipt(detector, clean, adversarial, source_sha='b'*64):
    negative = [r for b in clean for r in batch_content(b)]
    positive = [r for b in adversarial for r in batch_content(b)]
    t = list(detector._registered_train_ids)
    v = [r['id'] for r in positive]
    h = ['equation-only-test-membership']
    normalizer = dict(mean=[0.], std=[1.], version='unregistered-equation-fixture')
    context = dict(producer=deepcopy(PRODUCER), train_ids=t, validation_ids=v, test_ids=h,
        class_mapping={str(int(k)):int(k) for k in detector.class_labels_},
        source_revision_sha256='e'*64, gatekeeper_sha256='f'*64,
        logistic_fit=logistic_fit_contract(),
        split_manifest_sha256=detector.split_manifest_sha256,
        fit_critical=dict(covariance_ridge=detector.covariance_ridge,
                          preprocessing_magnitude=detector.preprocessing_magnitude),
        target=dict(model_state_sha256=detector.target_model_state_sha256,
                    checkpoint_sha256='d'*64, normalizer=normalizer, normalizer_sha256=digest(normalizer)),
        source=dict(model_state_sha256='c'*64, checkpoint_sha256=source_sha,
                    normalizer=normalizer, normalizer_sha256=digest(normalizer)))
    attempts = []
    for clean_row, adv in zip(negative, positive):
        attempts.append(dict(id=adv['id'], label=adv['label'], **{k:True for k in ('C','D','G','P','S','Q')},
            structurally_potential=True, attempted=True, reason='accepted', error=None,
            clean_rules=[], gate_rules=[], plugin_queries=0, inference_records=1,
            gradient_forward_records=1, normalized_linf=.01,
            clean_physical_sha256='1'*64, candidate_physical_sha256='2'*64,
            clean_source_sha256='3'*64, candidate_source_sha256='4'*64,
            clean_target_sha256=clean_row['encoded_sha256'], candidate_target_sha256=adv['encoded_sha256'],
            mask_sha256=adv['mask_sha256'], allowed_sha256=adv['allowed_sha256']))
    receipt = dict(version=3, policies=deepcopy(POLICIES), context=context,
        train_ids=t, validation_ids=v, test_ids=h, accepted_validation_ids=v,
        calibration_membership_sha256=_digest_strings(v), accepted_membership_sha256=_digest_strings(v),
        train_content=deepcopy(detector._train_content), attempts=attempts, generation_batch_size=1,
        target_generation_work=dict(inference_calls=0,inference_records=0,gradient_forward_calls=0,
            gradient_forward_records=0,feature_calls=0,feature_records=0),
        claim_scope='descriptive_coverage_only_no_efficacy_or_inference')
    receipt['summary'] = summarize(attempts, sorted(context['class_mapping'].values()), receipt['train_content'])
    return receipt


def save_synthetic_receipt(name,payload):
    """Optional review artifacts only; no repository product/reporting interface."""
    import json,os
    from pathlib import Path
    import torch
    destination=os.environ.get('E5D_SAVE_SYNTHETIC')
    if destination:
        out=Path(destination)/name;out.mkdir(parents=True,exist_ok=True)
        torch.save(payload,out/'detector.pt')
        (out/'calibration_receipt.json').write_text(json.dumps(payload['state_dict']['calibration_receipt'],indent=2)+'\n')
