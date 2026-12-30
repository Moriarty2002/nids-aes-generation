from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import tempfile
from time import perf_counter
import warnings
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from ciciomt_evidence.barrier import require_problem_space_review
from ciciomt_evidence.registered_candidate import verify_registered_candidate
from ciciomt_evidence.native_candidate import (
    NativeCohortPreflight, verify_native_candidate,
)
from ciciomt_evidence import capture
from ciciomt_evidence.raw_candidate import RawEditPolicy
from data.ciciomt2024_source import SelectedFlow
from data.ciciomt2024_source import RawSourceView, verified_applicability
from ciciomt_evidence.pipeline import observe_result_batch, review_attempts
from attacks._physical_linf_finalizer import prepare
from attacks._linf_utils import immutable_feature_mask
from attacks.base import BaseAttack, FeatureSpaceAttack, ProblemSpaceAttack
from attacks.budget_mode import (
    attack_receipt,
    budget_stage_counts,
    finalizer_receipt,
    normalization_identity,
    validate_attack,
)
from attacks.result import AttackResult
from constraints.budget import check_final_budget
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.exceptions import ConfigurationError
from core.dual_representation import (
    _as_physical_shape,
    _restore_target_physical_protected_inplace,
    encode_normalized32,
    layout,
)
from core.packet_schema import CICIOMT2024_FIELDS
from core.normalization import FeatureNormalization
from core.progress import ProgressCallback
from core.provenance import _file_sha256, frozen_model_state_sha256
from attacks.provenance import verify_generator_artifact_provenance
from core.query_meter import ModelQueryCounts, ModelQueryMeter
from defenses.base import BaseDetector
from models.base import ModelWrapper
from models.wrapper import PyTorchModelWrapper

from .metrics import (
    PhysicalDistanceAccumulator,
    classification_metrics,
    classification_support,
    detection_auroc,
    evaluate_predictions,
    normalized_perturbations,
    perturbation_summary,
)


@dataclass(frozen=True)
class EvaluationOutput:
    metrics: dict[str, float]
    baseline_predictions: np.ndarray
    adversarial_predictions: np.ndarray
    accepted_mask: np.ndarray
    scored_mask: np.ndarray
    attack_result: AttackResult
    detector_clean_scores: np.ndarray | None = None
    detector_adversarial_scores: np.ndarray | None = None
    defended_predictions: np.ndarray | None = None
    normalized_perturbations: dict[str, np.ndarray] | None = None
    physical_noop_mask: np.ndarray | None = None


def _source_outcome_metrics(
    truth: np.ndarray, clean_predictions: np.ndarray, candidate_predictions: np.ndarray,
    accepted: np.ndarray, scored: np.ndarray, *,
    class_labels: Sequence[int] | None, class_names: Sequence[str] | None,
    benign_label: int, target_label: int | None,
) -> dict[str, float]:
    """Feasible outcomes on the unchanged, complete attempted source cohort.

    No adversarial prediction is inferred for an unscored/rejected source.
    Rejected eligible attempts remain in the primary ASR denominator.
    """
    truth = np.asarray(truth, dtype=np.int64)
    clean_predictions = np.asarray(clean_predictions, dtype=np.int64)
    candidate_predictions = np.asarray(candidate_predictions, dtype=np.int64)
    accepted = np.asarray(accepted, dtype=np.bool_)
    scored = np.asarray(scored, dtype=np.bool_)
    if not all(array.shape == truth.shape for array in (
            clean_predictions, candidate_predictions, accepted, scored)):
        raise ValueError('SOURCE_OUTCOME_COHORT_SHAPE_MISMATCH')
    if np.any(accepted & ~scored):
        raise ValueError('INCOMPLETE_ADMITTED_SCORING')
    if np.any(accepted & (candidate_predictions < 0)):
        raise ValueError('MISSING_ADMITTED_PREDICTION')

    desired = benign_label if target_label is None else target_label
    eligible = (clean_predictions == truth) & (truth != desired)
    admitted = accepted & scored
    successes = eligible & admitted & (candidate_predictions == desired)
    any_misclassified = eligible & admitted & (candidate_predictions != truth)
    eligible_count = int(np.count_nonzero(eligible))
    admitted_eligible_count = int(np.count_nonzero(eligible & admitted))
    success_count = int(np.count_nonzero(successes))

    def rate(count: int, denominator: int) -> float:
        return float(count / denominator) if denominator else float('nan')

    result = {
        'attack_outcome_contract_version': 2.0,
        'asr': rate(success_count, eligible_count),
        'asr_conditional_on_feasibility': rate(success_count, admitted_eligible_count),
        'attack_eligible_sample_count': float(eligible_count),
        'feasible_eligible_sample_count': float(admitted_eligible_count),
        'successful_sample_count': float(success_count),
        'realizability_rate_eligible': rate(admitted_eligible_count, eligible_count),
        'any_class_misclassification_count': float(np.count_nonzero(any_misclassified)),
        'any_class_misclassification_rate': rate(int(np.count_nonzero(any_misclassified)), eligible_count),
        'any_class_misclassification_rate_conditional_on_feasibility': rate(
            int(np.count_nonzero(any_misclassified)), admitted_eligible_count),
    }
    # Only for benign-target evaluation can the misclassification outcomes
    # partition cleanly into Benign evasion and another malicious family.
    other_attack = None
    if desired == benign_label:
        other_attack = any_misclassified & (candidate_predictions != benign_label)
        count = int(np.count_nonzero(other_attack))
        result.update(
            other_attack_misclassification_count=float(count),
            other_attack_misclassification_rate=rate(count, eligible_count),
            other_attack_misclassification_rate_conditional_on_feasibility=rate(
                count, admitted_eligible_count),
        )

    labels = (class_labels if class_labels is not None else
              np.unique(np.concatenate((truth, clean_predictions, candidate_predictions[scored]))))
    for label in labels:
        label = int(label)
        name = (class_names[label] if class_names is not None
                and 0 <= label < len(class_names) else f'class_{label}')
        class_eligible = eligible & (truth == label)
        class_admitted = class_eligible & admitted
        denominator = int(np.count_nonzero(class_eligible))
        admitted_denominator = int(np.count_nonzero(class_admitted))
        class_success = int(np.count_nonzero(successes & (truth == label)))
        class_any = int(np.count_nonzero(any_misclassified & (truth == label)))
        result.update({
            f'asr_{name}': rate(class_success, denominator),
            f'asr_eligible_count_class_{label}': float(denominator),
            f'asr_feasible_eligible_count_class_{label}': float(admitted_denominator),
            f'asr_success_count_class_{label}': float(class_success),
            f'any_class_misclassification_count_class_{label}': float(class_any),
            f'any_class_misclassification_rate_class_{label}': rate(class_any, denominator),
        })
        if other_attack is not None:
            count = int(np.count_nonzero(other_attack & (truth == label)))
            result[f'other_attack_misclassification_count_class_{label}'] = float(count)
            result[f'other_attack_misclassification_rate_class_{label}'] = rate(count, denominator)
    return result


@dataclass(frozen=True)
class RegisteredRawDiagnostic:
    """Frozen-model observation only; native-method acceptance remains separate."""

    registered_source_id: str
    source_sha256: str
    candidate_sha256: str
    target_state_sha256: str
    clean_normalized_sha256: str
    candidate_normalized_sha256: str
    clean_prediction: int
    candidate_prediction: int
    changed_raw: bool
    changed_visible: bool
    clean_inference_seconds: float
    candidate_inference_seconds: float
    target_clean_inference_records: int
    target_candidate_inference_records: int
    detector_clean_score: float | None = None
    detector_candidate_score: float | None = None
    qualification: str = 'MODEL_DIAGNOSTIC_ONLY_NO_METHOD_FEASIBILITY_OR_ASR'


def score_registered_raw_diagnostic(
    target_model: ModelWrapper,
    gatekeeper: UniversalConstraintGatekeeper,
    selected: SelectedFlow,
    candidate_path: str | Path,
    expected_sha256: str,
    *,
    scratch_dir: str | Path,
    policy: RawEditPolicy,
    detector: BaseDetector | None = None,
) -> RegisteredRawDiagnostic:
    """Score only independently reconstructed physical bytes, never attack vectors.

    This is a bounded integration check using the same model wrappers, final
    constraint gate and detector scoring helper as the ordinary evaluator.
    Method-specific physical feasibility and whole-cohort Option A accounting
    must be available before these predictions can enter attack metrics.
    """
    if not gatekeeper.strict:
        raise ConfigurationError('EVIDENCE_HOLD: strict raw gatekeeper required')
    # The scorer reopens the bytes and authenticates the bound source itself.
    # A generator-created representation object is never a scoring input.
    verified = verify_registered_candidate(
        selected, candidate_path, expected_sha256,
        scratch_dir=scratch_dir, policy=policy)
    source_model, candidate_model = verified.model_pair()
    source_physical, candidate_physical = verified.physical_pair()
    gate = gatekeeper.validate(
        candidate_model, CICIOMT2024_FIELDS,
        authoritative_physical=candidate_physical,
        original_physical=source_physical,
        valid_mask=verified.candidate_occupied[None],
        candidate_applicable=verified.candidate_applicable[None],
        is_problem_space=True,
    )
    if gate.accepted.shape != (1,) or not bool(gate.accepted[0]):
        raise ConfigurationError('EVIDENCE_HOLD: independent candidate canonical gate rejected')
    if detector is not None and not callable(getattr(target_model, 'extract_features', None)):
        raise TypeError('Configured detector requires a target feature extractor')

    # Keep copies detached from the immutable, independently verified candidate.
    clean_input = np.array(source_model, copy=True)
    changed_input = np.array(candidate_model, copy=True)
    clean_before = hashlib.sha256(clean_input.tobytes()).hexdigest()
    changed_before = hashlib.sha256(changed_input.tobytes()).hexdigest()
    with ModelQueryMeter(target_model) as clean_meter:
        clean_pred, clean_seconds = _timed_predict(
            target_model, clean_input, verified.clean_occupied[None])
    with ModelQueryMeter(target_model) as changed_meter:
        changed_pred, changed_seconds = _timed_predict(
            target_model, changed_input, verified.candidate_occupied[None])
    if clean_pred.shape != (1,) or changed_pred.shape != (1,) or (clean_pred < 0).any() or (changed_pred < 0).any():
        raise ValueError('Target returned an invalid diagnostic prediction')
    clean_score = changed_score = None
    if detector is not None:
        with ModelQueryMeter(target_model):
            clean_score = float(_batched_detector_score(
                detector, target_model, clean_input, 1, verified.clean_occupied[None])[0])
            changed_score = float(_batched_detector_score(
                detector, target_model, changed_input, 1, verified.candidate_occupied[None])[0])
        if not np.isfinite((clean_score, changed_score)).all():
            raise ValueError('Nonfinite detector diagnostic score')
    if (hashlib.sha256(clean_input.tobytes()).hexdigest() != clean_before or
            hashlib.sha256(changed_input.tobytes()).hexdigest() != changed_before):
        raise RuntimeError('Target or detector altered a verified model input')
    return RegisteredRawDiagnostic(
        registered_source_id=verified.source_id,
        source_sha256=verified.evidence.source_sha256,
        candidate_sha256=verified.evidence.candidate_sha256,
        target_state_sha256=frozen_model_state_sha256(target_model),
        clean_normalized_sha256=clean_before,
        candidate_normalized_sha256=changed_before,
        clean_prediction=int(clean_pred[0]),
        candidate_prediction=int(changed_pred[0]),
        changed_raw=verified.evidence.changed_raw,
        changed_visible=verified.evidence.changed_visible,
        clean_inference_seconds=clean_seconds,
        candidate_inference_seconds=changed_seconds,
        target_clean_inference_records=clean_meter.counts.inference_records,
        target_candidate_inference_records=changed_meter.counts.inference_records,
        detector_clean_score=clean_score,
        detector_candidate_score=changed_score,
    )


@dataclass(frozen=True)
class NativeGeneratorQualification:
    """Registered TRAIN and checkpoint evidence established before generation.

    This is derived from the experiment registry and the exact TRAIN manifest,
    never from the attack's returned feasibility or metadata. The evaluator
    reopens the checkpoint before authorizing an effectiveness metric.
    """

    method: str
    checkpoint: Path
    checkpoint_sha256: str
    expected_provenance: Mapping[str, Any]
    authorized_train_ids: frozenset[str]


def _check_native_generator_qualification(qualification: NativeGeneratorQualification | None,
                                          method: str) -> None:
    if not isinstance(qualification, NativeGeneratorQualification):
        raise ValueError('NATIVE_OPERATIONAL_GENERATOR_PROVENANCE_HOLD')
    if (qualification.method != method or not qualification.authorized_train_ids
            or not qualification.checkpoint.is_file()
            or _file_sha256(qualification.checkpoint) != qualification.checkpoint_sha256):
        raise ValueError('NATIVE_REGISTERED_GENERATOR_IDENTITY_HOLD')
    payload = torch.load(qualification.checkpoint, map_location='cpu', weights_only=True)
    verify_generator_artifact_provenance(payload, qualification.expected_provenance)
    ids = payload.get('training_sample_ids')
    if (not isinstance(ids, list) or not ids or not all(type(v) is str for v in ids)
            or len(ids) != len(set(ids))
            or not set(ids).issubset(qualification.authorized_train_ids)):
        raise ValueError('NATIVE_REGISTERED_TRAIN_MEMBERSHIP_HOLD')


@dataclass(frozen=True)
class NativeArtifact:
    """One fixed source's native-generation observation, never its feasibility."""

    source_id: str
    status: str  # READY or NATIVE_FAILED; no post-hoc source replacement.
    path: str | Path | None = None
    sha256: str | None = None
    generator_queries: int | None = None
    reason: str | None = None


@dataclass(frozen=True)
class NativeEvaluationResult:
    """Ordinary evaluator outputs and the complete atomic source ledger."""

    status: str
    rows: tuple[dict, ...]
    output: EvaluationOutput | None
    reason: str | None = None

    def to_dict(self) -> dict:
        metrics = None
        if self.output is not None:
            # Undefined cohort metrics are JSON null, not an invented zero.
            metrics = {key: (float(value) if np.isfinite(value) else None)
                       for key, value in self.output.metrics.items()}
        outcomes = {}
        for row in self.rows:
            outcome = row['outcome']
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
        completed = self.output is not None
        operational = self.status == 'COMPLETED'
        # Eligibility requires a frozen clean prediction. On an atomic HOLD
        # that prediction was not obtained; its denominator is unknown.
        return dict(schema='ciciomt2024-native-evaluation-v1',
                    policy='RUN_ATOMIC_FAIL_CLOSED', status=self.status,
                    reason=self.reason, selected_count=len(self.rows),
                    method_supported=sum(row['preflight'] == 'SUPPORTED' for row in self.rows),
                    preflight_held=sum(row['preflight'] != 'SUPPORTED' for row in self.rows),
                    attempted=sum(bool(row['attempted']) for row in self.rows),
                    accepted=sum(bool(row['accepted']) for row in self.rows),
                    scored=sum(bool(row['scored']) for row in self.rows),
                    changed_raw_accepted=sum(bool(row['accepted']) and bool(row['changed_raw'])
                                             for row in self.rows),
                    model_visible_changed_accepted=sum(
                        bool(row['accepted']) and bool(row['changed_visible'])
                        for row in self.rows),
                    changed_raw_but_model_no_op=sum(
                        row['outcome'] == 'CHANGED_RAW_BUT_MODEL_NO_OP' for row in self.rows),
                    raw_rejected=sum(row['outcome'] in ('RAW_REJECTED', 'CANONICAL_REJECTED')
                                     for row in self.rows),
                    raw_no_op=sum(row['outcome'] == 'RAW_NO_OP' for row in self.rows),
                    native_failed=sum(row['outcome'] == 'NATIVE_FAILED' for row in self.rows),
                    target_eligible=(sum(row['target_eligible'] is True for row in self.rows)
                                     if completed else None),
                    eligible_scored=(sum(row['target_eligible'] is True and row['scored']
                                         for row in self.rows) if completed else None),
                    target_evasions=(sum(row['target_evasion'] is True for row in self.rows)
                                     if operational else None),
                    outcome_counts=dict(sorted(outcomes.items())),
                    metrics=metrics, rows=list(self.rows))


def evaluate_registered_native_artifacts(
    *, target_model: ModelWrapper, gatekeeper: UniversalConstraintGatekeeper,
    preflight: NativeCohortPreflight, artifacts: Sequence[NativeArtifact],
    scratch_dir: str | Path, detector: BaseDetector | None = None,
    benign_label: int = 0, target_label: int | None = None,
    class_labels: Sequence[int] | None = None,
    class_names: Sequence[str] | None = None,
    diagnostic_only: bool = True,
    generator_qualification: NativeGeneratorQualification | None = None,
) -> NativeEvaluationResult:
    """Score only independently admitted PCAPs with the ordinary target/gate.

    Method support is checked before generation by preflight_native_cohort.
    Missing artifact observations invalidate the entire run. A completed
    physical rejection remains an attempted source in the ASR denominator.
    """
    if not isinstance(preflight, NativeCohortPreflight) or not gatekeeper.strict:
        raise ValueError('NATIVE_ATOMIC_PREFLIGHT_AND_STRICT_GATE_REQUIRED')
    if not diagnostic_only:
        # A hash or claimed success from the generator is insufficient. Verify
        # the registered checkpoint and its TRAIN membership again at scoring.
        _check_native_generator_qualification(generator_qualification,
                                              preflight.method.policy.method)
    n = len(preflight.sources)
    rows = [dict(selection_index=i, source_id=sid, label=int(label),
                 preflight='SUPPORTED' if reason is None else 'HOLD',
                 reason=reason, attempted=False, accepted=False, scored=False,
                 outcome='NOT_ATTEMPTED_ATOMIC_PREFLIGHT',
                 candidate_sha256=None, source_sha256=None,
                 changed_raw=False, changed_visible=False,
                 clean_prediction=None, candidate_prediction=None,
                 target_eligible=None, target_evasion=None)
            for i, (sid, label, reason) in
            enumerate(zip(preflight.source_ids, preflight.labels,
                          preflight.reasons, strict=True))]
    if not preflight.ready:
        return NativeEvaluationResult('HOLD', tuple(rows), None, 'RUN_ATOMIC_PREFLIGHT_HOLD')
    if (len(artifacts) != n or any(not isinstance(artifact, NativeArtifact)
                                 or artifact.source_id != preflight.source_ids[i]
                                 or artifact.status not in ('READY', 'NATIVE_FAILED',
                                                            'NOT_ATTEMPTED_INCOMPLETE_RUN',
                                                            'NOT_ATTEMPTED_GENERATOR_HOLD')
                                 or (artifact.generator_queries is not None and
                                     (type(artifact.generator_queries) is not int or
                                      artifact.generator_queries < 0))
                                 for i, artifact in enumerate(artifacts))):
        return NativeEvaluationResult('HOLD', tuple(rows), None,
                                      'NOT_ATTEMPTED_INCOMPLETE_RUN')
    for artifact in artifacts:
        if artifact.status == 'READY' and (
            not isinstance(artifact.path, (str, Path)) or
            not isinstance(artifact.sha256, str) or len(artifact.sha256) != 64 or
            not Path(artifact.path).is_file()):
            return NativeEvaluationResult('HOLD', tuple(rows), None,
                                          'NOT_ATTEMPTED_INCOMPLETE_RUN')
        if artifact.status != 'READY' and (artifact.path is not None
                                           or artifact.sha256 is not None):
            return NativeEvaluationResult('HOLD', tuple(rows), None,
                                          'NOT_ATTEMPTED_INCOMPLETE_RUN')
    if all(artifact.status == 'NOT_ATTEMPTED_GENERATOR_HOLD' for artifact in artifacts):
        for row, artifact in zip(rows, artifacts, strict=True):
            row['outcome'] = 'NOT_ATTEMPTED_GENERATOR_HOLD'
            row['reason'] = artifact.reason
        return NativeEvaluationResult('HOLD', tuple(rows), None,
                                      'NATIVE_REGISTERED_GENERATOR_HOLD')
    if any(artifact.status == 'NOT_ATTEMPTED_GENERATOR_HOLD' for artifact in artifacts):
        raise ValueError('NATIVE_GENERATOR_HOLD_MIXED_WITH_ATTEMPTS')
    # A crashed native producer cannot turn partially generated rows into a
    # completed evaluation. Preserve attempted rows and explicitly identify
    # unfinished ones; do not score or silently replace any source.
    unfinished = [i for i, artifact in enumerate(artifacts)
                  if artifact.status == 'NOT_ATTEMPTED_INCOMPLETE_RUN']
    if unfinished:
        first = unfinished[0]
        if any(artifact.status != 'NOT_ATTEMPTED_INCOMPLETE_RUN'
               for artifact in artifacts[first:]):
            raise ValueError('NATIVE_ATOMIC_INCOMPLETE_SEQUENCE_INVALID')
        for row, artifact in zip(rows, artifacts, strict=True):
            row['attempted'] = artifact.status != 'NOT_ATTEMPTED_INCOMPLETE_RUN'
            row['generator_queries'] = artifact.generator_queries
            row['outcome'] = ('GENERATED_UNSCORED_ATOMIC_HOLD' if artifact.status == 'READY'
                              else artifact.status)
            row['reason'] = artifact.reason
        return NativeEvaluationResult('HOLD', tuple(rows), None,
                                      'NOT_ATTEMPTED_INCOMPLETE_RUN')
    if detector is not None and not callable(getattr(target_model, 'extract_features', None)):
        raise TypeError('Configured detector requires a target feature extractor')
    verified = [None] * n
    # Complete native verification comes before any target query. Attack-owned
    # feature tensors and intrinsic feasibility are never admitted here.
    for i, (selected, artifact) in enumerate(zip(preflight.sources, artifacts, strict=True)):
        row = rows[i]
        row['attempted'] = True
        row['generator_queries'] = artifact.generator_queries
        if artifact.status == 'NATIVE_FAILED':
            row['outcome'] = 'NATIVE_FAILED'
            row['reason'] = artifact.reason
            continue
        try:
            qualified = verify_native_candidate(
                selected, artifact.path, artifact.sha256,
                scratch_dir=scratch_dir, method=preflight.method)
        except (capture.Hold, ValueError) as error:
            row['outcome'] = ('RAW_NO_OP' if 'NO_OP' in str(error)
                              else 'RAW_REJECTED')
            row['reason'] = str(error)
            continue
        registered = qualified.registered
        row.update(source_sha256=registered.evidence.source_sha256,
                   candidate_sha256=registered.evidence.candidate_sha256,
                   changed_raw=registered.evidence.changed_raw,
                   changed_visible=registered.evidence.changed_visible,
                   source_to_candidate_count=len(registered.evidence.source_to_candidate),
                   descendant_count=1, method_evidence=qualified.method_evidence)
        clean_model, candidate_model = registered.model_pair()
        clean_physical, candidate_physical = registered.physical_pair()
        gate = gatekeeper.validate(
            candidate_model, CICIOMT2024_FIELDS,
            authoritative_physical=candidate_physical,
            original_physical=clean_physical,
            valid_mask=registered.candidate_occupied[None],
            candidate_applicable=registered.candidate_applicable[None],
            is_problem_space=True)
        if not bool(np.asarray(gate.accepted)[0]):
            row['outcome'] = 'CANONICAL_REJECTED'
            row['reason'] = ','.join(v.rule for v in gate.violations)
            continue
        row['accepted'] = True
        verified[i] = registered
        row['outcome'] = ('CHANGED_RAW_BUT_MODEL_NO_OP'
                          if not registered.evidence.changed_visible else 'ACCEPTED_PENDING_SCORE')

    shapes = [(1, 120) if item.source.dataset().flatten else (1, 20, 6)
              for item in preflight.sources]
    original_inputs, source_masks = [], []
    for selected, shape in zip(preflight.sources, shapes, strict=True):
        original = selected.canonical_window()
        original_inputs.append(np.array(original.normalized.reshape(shape), copy=True))
        source_masks.append(np.array(original.occupied[None], copy=True))
    if len(set(shapes)) != 1:
        raise ValueError('NATIVE_MIXED_REGISTERED_TARGET_LAYOUTS')
    clean_batch = np.concatenate(original_inputs, axis=0)
    occupied = np.concatenate(source_masks, axis=0)
    with ModelQueryMeter(target_model) as clean_meter:
        baseline, _ = _batched_predict(target_model, clean_batch, min(32, n), occupied)
    if baseline.shape != (n,) or np.any(baseline < 0):
        raise ValueError('NATIVE_CLEAN_PREDICTIONS_INVALID')
    predictions = np.full(n, -1, dtype=np.int64)
    accepted = np.array([item is not None for item in verified], dtype=np.bool_)
    for i in np.flatnonzero(accepted):
        registered = verified[i]
        assert registered is not None
        candidate = np.array(registered.model_pair()[1], copy=True)
        candidate_mask = registered.candidate_occupied[None]
        with ModelQueryMeter(target_model):
            result, _ = _timed_predict(target_model, candidate, candidate_mask)
        if result.shape != (1,) or result[0] < 0:
            raise ValueError('NATIVE_CANDIDATE_PREDICTION_INVALID')
        predictions[i] = int(result[0])
        rows[i]['scored'] = True
        rows[i]['clean_prediction'] = int(baseline[i])
        rows[i]['candidate_prediction'] = int(result[0])
    for i in range(n):
        rows[i]['clean_prediction'] = int(baseline[i])

    truth = np.asarray(preflight.labels, dtype=np.int64)
    desired = benign_label if target_label is None else target_label
    eligible = (truth != desired) & (baseline == truth)
    success = eligible & accepted & (predictions == desired)
    for i, row in enumerate(rows):
        row['target_eligible'] = bool(eligible[i])
        row['target_evasion'] = bool(success[i]) if not diagnostic_only else None
        if row['outcome'] == 'ACCEPTED_PENDING_SCORE' and row['scored']:
            row['outcome'] = 'ACCEPTED_SCORED'
    for i in np.flatnonzero(success):
        rows[i]['outcome'] = ('DIAGNOSTIC_TARGET_LABEL_REACHED'
                              if diagnostic_only else 'TARGET_EVASION')
    # The ordinary classifier metrics apply only to real target predictions.
    # Rejected samples have no invented candidate prediction or perturbation norm.
    scored = np.flatnonzero(accepted)
    metrics = evaluate_predictions(
        truth[scored], predictions[scored], labels=class_labels,
        class_names=class_names, baseline_pred=baseline[scored],
        benign_label=benign_label, target_label=target_label)
    metrics.update(_source_outcome_metrics(
        truth, baseline, predictions, accepted, np.array([row['scored'] for row in rows]),
        class_labels=class_labels, class_names=class_names,
        benign_label=benign_label, target_label=target_label,
    ))
    metrics.update(
        selected_sample_count=float(n),
        attempted_sample_count=float(n),
        accepted_sample_count=float(np.count_nonzero(accepted)),
        scored_sample_count=float(np.count_nonzero(accepted)),
        rejected_sample_count=float(n - np.count_nonzero(accepted)),
        raw_changed_accepted_count=float(sum(r['accepted'] and r['changed_raw'] for r in rows)),
        model_visible_changed_accepted_count=float(
            sum(r['accepted'] and r['changed_visible'] for r in rows)),
        realizability_rate=float(np.count_nonzero(accepted) / n),
    )
    detector_clean = detector_candidate = None
    if detector is not None:
        detector_clean = _batched_detector_score(detector, target_model, clean_batch,
                                                 min(32, n), occupied)
        detector_candidate = np.full(n, np.nan, dtype=np.float64)
        for i in scored:
            registered = verified[i]
            assert registered is not None
            detector_candidate[i] = float(_batched_detector_score(
                detector, target_model, registered.model_pair()[1], 1,
                registered.candidate_occupied[None])[0])
        metrics['detection_auroc'] = (detection_auroc(
            detector_clean[scored], detector_candidate[scored])
            if len(scored) else float('nan'))
    if diagnostic_only:
        # Deterministic and unregistered generator probes are measurement
        # evidence, never attack-effectiveness results or ASR observations.
        metrics['asr'] = float('nan')
        metrics['asr_conditional_on_feasibility'] = float('nan')
        metrics['successful_sample_count'] = float('nan')
        for name in tuple(metrics):
            if (name.startswith('asr_') or
                    name.startswith('other_attack_misclassification_') or
                    name.startswith('any_class_misclassification_')):
                metrics[name] = float('nan')
    output = EvaluationOutput(
        metrics=metrics, baseline_predictions=baseline,
        adversarial_predictions=predictions, accepted_mask=accepted,
        scored_mask=accepted.copy(),
        attack_result=AttackResult(
            adversarial=None,
            metadata=dict(method=preflight.method.policy.method,
                          native_qualified=True,
                          target_clean_records=clean_meter.counts.inference_records,
                          generation_is_separate=True)),
        detector_clean_scores=detector_clean,
        detector_adversarial_scores=detector_candidate,
        physical_noop_mask=np.asarray(
            [not row['changed_visible'] if row['accepted'] else False for row in rows],
            dtype=np.bool_),
    )
    return NativeEvaluationResult(
        'DIAGNOSTIC_COMPLETED' if diagnostic_only else 'COMPLETED',
        tuple(rows), output)


@dataclass(frozen=True)
class BatchContext:
    """Synchronized clean batch views used throughout one evaluation iteration."""

    x_batch: Any
    y_batch: np.ndarray
    clean_physical_batch: np.ndarray
    valid_mask_batch: np.ndarray | torch.Tensor | None


def _as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _sync_if_cuda(model: ModelWrapper) -> None:
    device = getattr(model, "device", None)
    if device is not None and torch.device(device).type == "cuda":
        torch.cuda.synchronize(torch.device(device))


def _timed_predict(model: ModelWrapper, x: Any, valid_mask: Any = None) -> tuple[np.ndarray, float]:
    """Measure full target prediction wall time, including device synchronization."""
    _sync_if_cuda(model)
    start = perf_counter()
    predictions = np.asarray(
        model.predict(x, valid_mask=valid_mask) if isinstance(model, PyTorchModelWrapper)
        else model.predict(x), dtype=np.int64
    )
    _sync_if_cuda(model)
    elapsed = perf_counter() - start
    return predictions, max(elapsed, np.finfo(np.float64).eps)


def _slice_batch(value: Any, start: int, stop: int) -> Any:
    """Slice array-like batch inputs without changing their container type."""
    if isinstance(value, (np.ndarray, torch.Tensor, RawSourceView)):
        return value[start:stop]
    if isinstance(value, (list, tuple)):
        return value[start:stop]
    raise TypeError(f"Cannot batch value of type {type(value).__name__}")


PhysicalSource = np.ndarray | torch.Tensor | Callable[[int, int], np.ndarray | torch.Tensor]


def _slice_physical_source(
    source: PhysicalSource, start: int, stop: int
) -> np.ndarray | torch.Tensor:
    # A callable source permits on-demand packet extraction / memory maps with
    # no mandatory full-dataset float64 physical allocation.
    value = source(start, stop) if callable(source) else _slice_batch(source, start, stop)
    if not isinstance(value, (np.ndarray, torch.Tensor)):
        raise TypeError("physical source must return np.ndarray or torch.Tensor")
    if value.dtype != (torch.float64 if isinstance(value, torch.Tensor) else np.float64):
        raise TypeError("physical source must supply original float64 samples")
    return value


def _batched_predict(
    model: ModelWrapper,
    x: Any,
    batch_size: int,
    valid_mask: Any = None,
    *,
    progress: ProgressCallback | None = None,
) -> tuple[np.ndarray, float]:
    """Predict in bounded batches and return predictions in input order."""
    n_samples = len(x)
    predictions: list[np.ndarray] = []
    elapsed = 0.0
    for start in range(0, n_samples, batch_size):
        batch_predictions, batch_elapsed = _timed_predict(
            model,
            _slice_batch(x, start, min(start + batch_size, n_samples)),
            valid_mask=None if valid_mask is None else _slice_batch(valid_mask, start, min(start + batch_size, n_samples)),
        )
        predictions.append(batch_predictions)
        elapsed += batch_elapsed
        if progress is not None:
            progress('clean_inference', completed=min(start + batch_size, n_samples),
                     total=n_samples, unit='flows')
    if not predictions:
        return np.empty(0, dtype=np.int64), np.finfo(np.float64).eps
    return np.concatenate(predictions), max(elapsed, np.finfo(np.float64).eps)


def _batched_detector_score(
    detector: BaseDetector,
    model: ModelWrapper,
    x: Any,
    batch_size: int,
    valid_mask: Any = None,
    score_perturbation_mask: Any = None,
) -> np.ndarray:
    """Score inputs and source-attested virtual edit masks in aligned batches."""
    n_samples = len(x)
    scores: list[np.ndarray] = []
    for start in range(0, n_samples, batch_size):
        kwargs = {}
        signature = inspect.signature(detector.score).parameters
        if "valid_mask" in signature:
            kwargs["valid_mask"] = (
                None if valid_mask is None else _slice_batch(valid_mask, start, min(start + batch_size, n_samples))
            )
        if score_perturbation_mask is not None:
            if 'score_perturbation_mask' not in signature:
                raise ValueError('Detector cannot consume registered virtual score mask')
            kwargs['score_perturbation_mask'] = _slice_batch(
                score_perturbation_mask, start, min(start + batch_size, n_samples))
        batch_scores = detector.score(
            _slice_batch(x, start, min(start + batch_size, n_samples)), model, **kwargs,
        )
        scores.append(np.asarray(batch_scores, dtype=np.float64).reshape(-1))
    if not scores:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(scores)








def _violation_counts(gate_result: Any) -> dict[str, float]:
    """Count rejected samples per concrete gatekeeper rule."""
    counter: Counter[str] = Counter()
    for violation in tuple(getattr(gate_result, "violations", ())):
        rule = str(getattr(violation, "rule", "unknown"))
        indices = getattr(violation, "indices", ())
        try:
            count = len(np.unique(np.asarray(indices, dtype=np.int64)))
        except (TypeError, ValueError):
            count = 0
        counter[rule] += int(count)
    return {f"violation_{rule}": float(count) for rule, count in sorted(counter.items())}


def _isolated_attack_mask(authoritative_mask: np.ndarray) -> np.ndarray:
    """Keep the independent gate's source masks separate from method inputs."""
    method_mask = np.array(authoritative_mask, dtype=np.bool_, copy=True, order="C")
    method_mask.setflags(write=False)
    return method_mask


@dataclass(frozen=True)
class FeaturePreflightRow:
    selection_index: int
    registered_source_id: str
    method_id: str
    preflight_disposition: str
    reason_code: str | None = None


@dataclass(frozen=True)
class FeaturePreflightLedger:
    method_id: str
    rows: tuple[FeaturePreflightRow, ...]

    def to_dict(self) -> dict[str, Any]:
        counts = dict(sorted(Counter(row.preflight_disposition for row in self.rows).items()))
        return {
            'schema': 'ciciomt2024-feature-preflight-v1',
            'method_id': self.method_id,
            'selected_count': len(self.rows),
            'attempted': 0,
            'scored': 0,
            'feasible_asr': None,
            'counts': counts,
            'rows': [asdict(row) for row in self.rows],
        }


def build_feature_preflight_ledger(
    *, source_ids: Sequence[str], method_id: str,
    unsupported: Mapping[int, str] | None = None,
    no_editable: Mapping[int, str] | None = None,
    canonical_invalid: Mapping[int, str] | None = None,
    evidence_hold: str | None = None,
) -> FeaturePreflightLedger:
    """Record checked preflight knowledge; never count a generation attempt.

    Source IDs are supplied by the registered, ordered source view at the caller.
    This pure report builder cannot authenticate independently supplied IDs.
    """
    ids = tuple(source_ids)
    if (not method_id or not isinstance(method_id, str) or
            any(not isinstance(sid, str) or len(sid) != 64 or
                any(character not in '0123456789abcdef' for character in sid) for sid in ids) or
            len(ids) != len(set(ids))):
        raise ValueError('Valid ordered, unique registered source IDs and method ID are required')
    groups = (
        ('METHOD_UNSUPPORTED', dict(unsupported or {})),
        ('NO_EDITABLE_COORDINATES_NOT_ATTEMPTED', dict(no_editable or {})),
        ('CANONICAL_INVALID', dict(canonical_invalid or {})),
    )
    marked: dict[int, tuple[str, str]] = {}
    for disposition, reasons in groups:
        for index, reason in reasons.items():
            if type(index) is not int or index < 0 or index >= len(ids):
                raise ValueError('Invalid preflight selection index')
            if index in marked:
                raise ValueError('Preflight disposition overlap for one selection index')
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError('Concrete preflight reason required')
            marked[index] = (disposition, reason)
    if evidence_hold is not None and (not isinstance(evidence_hold, str) or
                                     not evidence_hold.strip() or marked):
        raise ValueError('Global evidence HOLD cannot coexist with per-row support claims')
    incomplete = bool(marked or evidence_hold)
    rows = []
    for index, sid in enumerate(ids):
        if evidence_hold is not None:
            status, reason = 'EVIDENCE_HOLD', evidence_hold
        elif index in marked:
            status, reason = marked[index]
        else:
            status, reason = ('NOT_ATTEMPTED_INCOMPLETE_RUN' if incomplete else
                              'PREFLIGHT_SUPPORTED_NOT_ATTEMPTED'), None
        rows.append(FeaturePreflightRow(index, sid, method_id, status, reason))
    return FeaturePreflightLedger(method_id, tuple(rows))


def completed_feature_outcome_columns(
    preflight: FeaturePreflightLedger, *, source_ids: Sequence[str],
    accepted: np.ndarray, scored: np.ndarray, physical_noop: np.ndarray,
    inference_queries: np.ndarray | None, strict_constraints: bool,
) -> dict[str, np.ndarray]:
    """Align *completed* evaluator observations with its original preflight.

    This is a reporting adapter for the existing matched-outcomes NPZ, not a
    scheduler or evidence source. The caller must pass independently observed
    gate/score masks after a successful complete EvaluationEngine.run().
    It must never be invoked on a held preflight or a partial generation run.
    """
    if not isinstance(preflight, FeaturePreflightLedger) or not preflight.rows:
        raise ValueError('Completed execution requires a nonempty bound preflight')
    if any(row.preflight_disposition != 'PREFLIGHT_SUPPORTED_NOT_ATTEMPTED'
           for row in preflight.rows):
        raise ValueError('A held or unsupported preflight cannot claim completed execution')
    ids = tuple(source_ids)
    if ids != tuple(row.registered_source_id for row in preflight.rows):
        raise ValueError('Completed execution source identity/order differs from preflight')
    n = len(ids)
    for name, mask in (('accepted', accepted), ('scored', scored),
                       ('physical_noop', physical_noop)):
        if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != (n,):
            raise ValueError(f'{name} mask must be a boolean array of shape ({n},)')
    if strict_constraints and not np.array_equal(scored, accepted):
        raise ValueError('Strict completed scoring must exactly match independent gate admission')
    if not strict_constraints and not np.all(scored):
        raise ValueError('Non-strict diagnostic completed scoring must cover every generated row')
    if inference_queries is None:
        # Unknown per-record attribution is NOT zero model usage. The separate
        # metered totals in EvaluationOutput remain authoritative.
        queries = np.full(n, -1, dtype=np.int64)
    else:
        if (not isinstance(inference_queries, np.ndarray) or
                inference_queries.shape != (n,) or
                inference_queries.dtype.kind not in 'iu' or
                np.any(inference_queries < 0)):
            raise ValueError('Inference queries must be shape-aligned nonnegative integers')
        queries = np.array(inference_queries, dtype=np.int64, copy=True)
    stages = []
    for gate_ok, was_scored, noop in zip(accepted, scored, physical_noop):
        stage = 'GENERATED_' + ('NOOP_' if noop else '')
        stage += 'GATE_ACCEPTED' if gate_ok else 'GATE_REJECTED'
        stage += ('_DIAGNOSTIC_SCORED' if not gate_ok and was_scored else
                  '_SCORED' if was_scored else '_UNSCORED')
        stages.append(stage)
    return {
        'selection_index': np.arange(n, dtype=np.int64),
        'registered_source_id': np.asarray(ids, dtype='U64'),
        'generation_attempted_mask': np.ones(n, dtype=np.bool_),
        'generation_physical_noop_mask': np.array(physical_noop, copy=True),
        'per_flow_execution_stage': np.asarray(stages, dtype='U64'),
        'surrogate_inference_queries_per_sample': queries,
    }


def _validate_feature_preflight_payload(data: dict[str, Any]) -> None:
    """Reject receipts that imply observations, calls or support never established."""
    if (data.get('schema') != 'ciciomt2024-feature-preflight-v1' or
            type(data.get('selected_count')) is not int or data['selected_count'] < 0 or
            data.get('attempted') != 0 or data.get('scored') != 0 or
            data.get('feasible_asr', False) is not None):
        raise ValueError('Invalid feature preflight receipt contract')
    method = data.get('method_id')
    if not isinstance(method, str) or not method:
        raise ValueError('Invalid feature preflight method')
    if 'registered_context' in data:
        identity = data['registered_context']
        if (not isinstance(identity, dict) or
                set(identity) - {'experiment_id', 'execution_seed', 'split_seed'} or
                any(type(value) not in (str, int) for value in identity.values())):
            raise ValueError('Invalid registered preflight context')
    allowed_keys = {'schema', 'method_id', 'selected_count', 'attempted',
                    'scored', 'feasible_asr', 'counts', 'rows', 'registered_context'}
    if set(data) - allowed_keys:
        raise ValueError('Unexpected feature preflight receipt fields')
    rows = data.get('rows')
    if not isinstance(rows, list) or len(rows) != data['selected_count']:
        raise ValueError('Invalid feature preflight coverage length')
    unsupported, no_editable, canonical_invalid = {}, {}, {}
    global_reasons = set()
    ids = []
    for index, row in enumerate(rows):
        if (not isinstance(row, dict) or type(row.get('selection_index')) is not int or
                row['selection_index'] != index or row.get('method_id') != method):
            raise ValueError('Invalid feature preflight row order')
        ids.append(row.get('registered_source_id'))
        status, reason = row.get('preflight_disposition'), row.get('reason_code')
        if status in ('METHOD_UNSUPPORTED', 'NO_EDITABLE_COORDINATES_NOT_ATTEMPTED',
                      'CANONICAL_INVALID'):
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError('Missing preflight classification reason')
            mapping = {'METHOD_UNSUPPORTED': unsupported,
                       'NO_EDITABLE_COORDINATES_NOT_ATTEMPTED': no_editable,
                       'CANONICAL_INVALID': canonical_invalid}[status]
            mapping[index] = reason
        elif status == 'EVIDENCE_HOLD':
            if not isinstance(reason, str) or not reason.startswith('EVIDENCE_HOLD:'):
                raise ValueError('Invalid source-evidence HOLD')
            global_reasons.add(reason)
        elif status not in ('NOT_ATTEMPTED_INCOMPLETE_RUN',
                            'PREFLIGHT_SUPPORTED_NOT_ATTEMPTED') or reason is not None:
            raise ValueError('Unexecuted preflight cannot claim attack outcome')
    if global_reasons and len(global_reasons) != 1:
        raise ValueError('Conflicting evidence HOLD classifications')
    if global_reasons and any(row['preflight_disposition'] != 'EVIDENCE_HOLD' for row in rows):
        raise ValueError('Global evidence HOLD cannot blame selected individuals')
    rebuilt = build_feature_preflight_ledger(
        source_ids=ids, method_id=method, unsupported=unsupported,
        no_editable=no_editable, canonical_invalid=canonical_invalid,
        evidence_hold=next(iter(global_reasons)) if global_reasons else None).to_dict()
    if any(data.get(key) != rebuilt[key] for key in rebuilt):
        raise ValueError('Feature preflight counts or statuses disagree with ordered rows')


def _preflight_receipt_bytes(payload: dict[str, Any]) -> bytes:
    _validate_feature_preflight_payload(payload)
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'),
                           allow_nan=False).encode('utf-8')
    document = {**payload, 'payload_sha256': hashlib.sha256(canonical).hexdigest()}
    return (json.dumps(document, indent=2, sort_keys=True,
                       allow_nan=False) + '\n').encode('utf-8')


def _write_preflight_bytes(path: str | Path, payload: dict[str, Any]) -> None:
    """Atomically create a new report without overwriting existing evidence."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', prefix='.preflight-',
                                         suffix='.tmp', dir=destination.parent,
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(_preflight_receipt_bytes(payload))
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, destination)  # O_EXCL semantics: do not replace older evidence
        directory_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_feature_preflight_receipt(
    path: str | Path, ledger: FeaturePreflightLedger, *,
    bound_source_view: RawSourceView,
    context: Mapping[str, str | int] | None = None,
) -> None:
    """Persist ordered source-bound preflight knowledge, never an attack result.

    Callers must separately verify source physical64 and applicability. This
    writer checks the bound selection identity, not PCAP source authenticity.
    """
    if not isinstance(bound_source_view, RawSourceView) or bound_source_view.reference_digests is None:
        raise ConfigurationError('EVIDENCE_HOLD: registered bound source IDs required')
    bound_ids = tuple(bound_source_view[index].sample_id for index in range(len(bound_source_view)))
    if bound_ids != tuple(row.registered_source_id for row in ledger.rows):
        raise ValueError('Preflight source ID order disagrees with bound selection')
    payload = ledger.to_dict()
    if context is not None:
        if (not isinstance(context, Mapping) or
                set(context) - {'experiment_id', 'execution_seed', 'split_seed'} or
                any(type(value) not in (str, int) for value in context.values())):
            raise ValueError('Invalid registered preflight context')
        payload['registered_context'] = dict(context)
    _write_preflight_bytes(path, payload)


def read_feature_preflight_receipt(path: str | Path) -> dict[str, Any]:
    """Check receipt bytes, stage semantics and original source order."""
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(payload, dict) or not isinstance(payload.get('payload_sha256'), str):
        raise ValueError('Missing feature preflight receipt checksum')
    checksum = payload.pop('payload_sha256')
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'),
                           allow_nan=False).encode('utf-8')
    if hashlib.sha256(canonical).hexdigest() != checksum:
        raise ValueError('Feature preflight receipt checksum integrity mismatch')
    _validate_feature_preflight_payload(payload)
    payload['payload_sha256'] = checksum
    return payload


def _require_bound_ciciomt_source(
    source_view: RawSourceView | None, *, selected_count: int,
    valid_mask: np.ndarray | None,
) -> None:
    """Existing mandatory ordered-source preflight, without a fallback receipt."""
    if (not isinstance(source_view, RawSourceView) or
            source_view.reference_digests is None or
            len(source_view) != selected_count or valid_mask is None):
        raise ConfigurationError(
            'EVIDENCE_HOLD: bound ordered CICIoMT source and occupancy required'
        )


def preflight_editable_rows(
    original_physical: np.ndarray, occupied: np.ndarray, applicable: np.ndarray,
    feature_names: Sequence[str], immutable_features: Sequence[str],
) -> np.ndarray:
    """Read the existing fixed-coordinate threat mask on pristine physical64.

    This reports a proven empty shared edit set, not optimizer success or an
    independently authenticated packet source.
    """
    values = np.asarray(original_physical)
    real, fields = np.asarray(occupied), np.asarray(applicable)
    if (values.dtype != np.float64 or
            values.shape not in ((len(values), 120), (len(values), 20, 6)) or
            tuple(feature_names) != CICIOMT2024_FIELDS):
        raise ValueError('Canonical six-field physical64 layout required')
    if real.dtype != np.bool_ or real.shape != (len(values), 20):
        raise ValueError('Boolean occupied (N,20) required')
    if fields.dtype != np.bool_ or fields.shape != (len(values), 20, 6):
        raise ValueError('Boolean source-applicable (N,20,6) required')
    packets = values.reshape(len(values), 20, 6)
    tensor = torch.from_numpy(np.array(packets, copy=True, order="C"))
    permitted = FeatureSpaceAttack.victim_packet_perturbation_mask(
        tensor, feature_names, valid_mask=real,
        source_applicable=np.array(fields, copy=True, order='C'))
    permitted *= immutable_feature_mask(tensor, feature_names, immutable_features)
    return permitted.reshape(len(values), 20, 6).any(dim=(1, 2)).numpy()


def verified_feature_preflight_chunk(
    bound_view: RawSourceView, reference_physical: np.ndarray,
    occupied: np.ndarray, feature_names: Sequence[str],
    immutable_features: Sequence[str],
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    """Check one registered fixed-coordinate chunk before method/model access.

    This is also callable by model-free tests. The source view, rather than a
    caller-supplied mask or packet-value heuristic, establishes applicability.
    """
    if not isinstance(bound_view, RawSourceView) or bound_view.reference_digests is None:
        raise ConfigurationError('EVIDENCE_HOLD: bound registered source view required')
    source_ids = tuple(bound_view[index].sample_id for index in range(len(bound_view)))
    applicable = verified_applicability(bound_view, reference_physical, occupied, source_ids)
    editable = preflight_editable_rows(
        reference_physical, occupied, applicable, feature_names, immutable_features)
    return source_ids, applicable, editable


def bound_source_evidence_hold_ledger(
    bound_view: RawSourceView, *, method_id: str, reason: str,
) -> FeaturePreflightLedger:
    """Record a whole-run evidence hold using already-bound selection IDs.

    An unbound view cannot establish ordered identities, so it cannot produce
    a row-level report. This ledger never claims which individual row failed.
    """
    if not isinstance(bound_view, RawSourceView) or bound_view.reference_digests is None:
        raise ConfigurationError('EVIDENCE_HOLD: bound registered source view required')
    if not isinstance(reason, str) or not reason.startswith('EVIDENCE_HOLD:'):
        raise ValueError('EVIDENCE_HOLD reason required for an evidence ledger')
    ids = tuple(bound_view[index].sample_id for index in range(len(bound_view)))
    return build_feature_preflight_ledger(source_ids=ids, method_id=method_id,
                                          evidence_hold=reason)


class EvaluationEngine:
    """Evaluate generated traffic without leaking target-model information to attacks.

    The engine first records clean target predictions, then generates traffic
    through the attack or surrogate, and only afterward applies constraints and
    target scoring. This ordering keeps transferability and realizability
    measurements independent from the attack's internal success estimate.
    """

    def __init__(
        self,
        target_model: ModelWrapper,
        attack: BaseAttack,
        gatekeeper: UniversalConstraintGatekeeper,
        *,
        attack_model: ModelWrapper | None = None,
        attack_normalization: FeatureNormalization | None = None,
        surrogate_input_shape: Sequence[int] | None = None,
        target_normalization: FeatureNormalization | None = None,
        class_labels: Sequence[int] | None = None,
        class_names: Sequence[str] | None = None,
        benign_label: int = 0,
        target_label: int | None = None,
        c_fp: float = 1.0,
        c_fn: float = 1.0,
        strict_constraints: bool | None = None,
        strict_multiclass: bool = True,
        detector: BaseDetector | None = None,
        batch_size: int = 256,
        max_samples: int | None = None,
        logger: logging.Logger | None = None,
        dataset_name: str | None = None,
        preflight_receipt_path: str | Path | None = None,
        preflight_context: Mapping[str, str | int] | None = None,
    ) -> None:
        require_problem_space_review(isinstance(attack, ProblemSpaceAttack))
        self.target_model = target_model
        # Enforce the benchmark-wide target-isolation policy even when the
        # engine is called directly, bypassing workflow configuration.
        if (getattr(attack, 'requires_gradients', False) or (isinstance(attack, FeatureSpaceAttack) and getattr(attack, 'query_based', False))) and attack_model is None:
            raise ValueError('Query- and gradient-based attacks require a separately authorized surrogate')
        if attack_model is target_model:
            raise ValueError('Attack generation may never bind the target model')
        if attack_model is not None:
            # Independent models may have exactly the same architecture and
            # hyperparameters. Only *shared live storage* is forbidden: it
            # would expose target-owned weights to attacker-side autograd.
            target_nn = getattr(target_model, 'model', None)
            surrogate_nn = getattr(attack_model, 'model', None)
            if isinstance(target_nn, torch.nn.Module) and isinstance(surrogate_nn, torch.nn.Module):
                def tensor_storages(module: torch.nn.Module) -> set[tuple[str, int]]:
                    return {
                        (str(t.device), int(t.untyped_storage().data_ptr()))
                        for t in (*module.parameters(), *module.buffers())
                        if t.numel() and t.untyped_storage().data_ptr()
                    }

                if tensor_storages(target_nn) & tensor_storages(surrogate_nn):
                    raise ValueError('Attacker and target share underlying PyTorch parameter or buffer storage')
            for name in ('model', 'estimator'):
                underlying = getattr(target_model, name, None)
                if underlying is not None and underlying is getattr(attack_model, name, None):
                    raise ValueError('Attacker and target share underlying model storage')
            # A distinct wrapper/checkpoint path does not confer independence:
            # reject byte-identical learned states regardless of path or seed.
            if (isinstance(getattr(target_model, 'model', None), torch.nn.Module) or
                    getattr(target_model, 'estimator', None) is not None) and (
                    isinstance(getattr(attack_model, 'model', None), torch.nn.Module) or
                    getattr(attack_model, 'estimator', None) is not None):
                if frozen_model_state_sha256(target_model) == frozen_model_state_sha256(attack_model):
                    raise ValueError('Attack surrogate has exactly the frozen target model state')
        if attack_model is None and getattr(attack, 'model', None) is not None:
            raise ValueError('Model-independent attack must not arrive pre-bound to a model')
        self.attack_model = attack_model
        self.attack = attack.bind_model(attack_model) if attack_model is not None else attack
        self.surrogate_input_shape = tuple(int(dim) for dim in surrogate_input_shape) if surrogate_input_shape else None
        self.gatekeeper = gatekeeper
        self.attack_normalization = attack_normalization
        self.target_normalization = target_normalization
        self.class_labels = None if class_labels is None else tuple(int(value) for value in class_labels)
        self.class_names = None if class_names is None else tuple(str(value) for value in class_names)
        self.benign_label = int(benign_label)
        self.target_label = None if target_label is None else int(target_label)
        self.c_fp = float(c_fp)
        self.c_fn = float(c_fn)
        self.strict_constraints = gatekeeper.strict if strict_constraints is None else bool(strict_constraints)
        if not self.strict_constraints:
            warnings.warn(
                "strict_constraints=false enables NON-STRICT DIAGNOSTIC scoring of "
                "physically rejected adversarial candidates. Its ungated outputs "
                "are not valid SOTA feasible-attack evidence.",
                UserWarning, stacklevel=2,
            )
        self.strict_multiclass = bool(strict_multiclass)
        self.detector = detector
        if max_samples is not None and max_samples < 1:
            raise ValueError("max_samples must be >= 1 or None")
        self.max_samples = max_samples
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.batch_size = int(batch_size)
        self.logger = logger
        self.last_preflight_ledger: FeaturePreflightLedger | None = None
        self.preflight_receipt_path = preflight_receipt_path
        self.preflight_context = preflight_context

    def _record_preflight(self, ledger: FeaturePreflightLedger,
                          source_view: RawSourceView, *, held: bool) -> None:
        self.last_preflight_ledger = ledger
        if self.preflight_receipt_path is not None:
            write_feature_preflight_receipt(
                self.preflight_receipt_path, ledger, bound_source_view=source_view,
                context=self.preflight_context)
        (self.logger or logging.getLogger(__name__)).log(
            logging.WARNING if held else logging.INFO,
            'FEATURE_PREFLIGHT_LEDGER %s',
            json.dumps(ledger.to_dict(), sort_keys=True),
        )


    @staticmethod
    def run_registered_native(**kwargs) -> NativeEvaluationResult:
        """Qualified raw-PCAP entry sharing the engine's target/gate/metrics.

        The unrestricted generate-and-restore feature path remains closed to
        native methods: unaligned packet sequences cannot use its Lp budgets.
        """
        return evaluate_registered_native_artifacts(**kwargs)

    @staticmethod
    def review_ciciomt_attempts(planned, results, independent_registry, *, registered_sources, scratch_dir=None):
        """Model-free evidence route; deliberately not an alternative scoring entry."""
        return review_attempts(planned, results, independent_registry,
                               registered_sources=registered_sources, scratch_dir=scratch_dir)

    @staticmethod
    def review_ciciomt_result_batch(planned, attempt_ids, result, metadata_bundles,
                                   independent_registry, *, registered_sources, scratch_dir=None):
        """Review an already-observed native batch; never execute its producer."""
        observations = observe_result_batch(attempt_ids, result, metadata_bundles)
        return review_attempts(planned, observations, independent_registry,
                               registered_sources=registered_sources, scratch_dir=scratch_dir)

    def run(
        self,
        x: Any,
        y: np.ndarray | torch.Tensor,
        *,
        feature_names: Sequence[str],
        attack_input: Any | None = None,
        attack_input_is_target_normalized: bool = False,
        clean_physical: PhysicalSource | None = None,
        authoritative_physical_output: np.ndarray | None = None,
        raw_traffic: Any | None = None,
        valid_mask: np.ndarray | torch.Tensor | None = None,
        source_view: RawSourceView | None = None,
        attack_kwargs: Mapping[str, Any] | None = None,
        progress: ProgressCallback | None = None,
    ) -> EvaluationOutput:
        """Generate, validate, score, and summarize one evaluation batch.

        ``attack_input_is_target_normalized`` permits transfer attacks to convert
        each target-normalized batch to surrogate-normalized space on demand,
        without retaining a second normalized copy of the entire dataset.
        """
        require_problem_space_review(raw_traffic is not None or isinstance(self.attack, ProblemSpaceAttack))
        y_np = _as_numpy(y).astype(np.int64, copy=False)
        mode_contract = validate_attack(self.attack)
        x_target = x
        if valid_mask is not None:
            valid_mask = _as_numpy(valid_mask)
            if valid_mask.dtype != np.bool_ or valid_mask.ndim != 2 or valid_mask.shape[0] != len(y_np):
                raise ValueError("valid_mask must be a boolean (N,T) packet occupancy array")
        if valid_mask is not None:
            _, clean_t, _ = layout(x_target, feature_names)
            if valid_mask.shape != (len(y_np), clean_t):
                raise ValueError("Clean packet occupancy has the wrong (N,T) shape")
            lengths = valid_mask.sum(axis=1)
            if not np.all(valid_mask == (np.arange(clean_t)[None, :] < lengths[:, None])):
                raise ValueError("Clean valid_mask must contain a contiguous real-packet prefix")
        fixed_ciciomt = tuple(feature_names) == CICIOMT2024_FIELDS
        if fixed_ciciomt:
            try:
                _require_bound_ciciomt_source(
                    source_view, selected_count=len(y_np), valid_mask=valid_mask)
            except ConfigurationError as exc:
                (self.logger or logging.getLogger(__name__)).error('%s', exc)
                raise
            verified_applicable = np.empty((len(y_np), 20, 6), dtype=np.bool_)
        else:
            if source_view is not None:
                raise ValueError('Registered CICIoMT source view requires the canonical six-feature schema')
            verified_applicable = None
        if not self.strict_multiclass:
            raise ValueError("strict_multiclass=false is unsupported: benign-target evasion is always strict")
        if clean_physical is None:
            raise ValueError(
                "Dual-authoritative evaluation requires clean_physical captured BEFORE "
                "normalization/float32 quantization; decoding x cannot recover physical truth"
            )
        if not callable(clean_physical):
            if not isinstance(clean_physical, (np.ndarray, torch.Tensor)):
                raise TypeError("clean_physical must be a float64 batch or a batch supplier")
            if len(clean_physical) != len(x_target):
                raise ValueError("clean_physical and x must have identical batch length")
        if self.max_samples is not None and len(y_np) > self.max_samples:
            raise ValueError(
                "EvaluationEngine received more samples than evaluation.max_samples; "
                "subsample before normalization in evaluate_attack_seed"
            )
        if authoritative_physical_output is not None:
            if (not isinstance(authoritative_physical_output, np.ndarray)
                    or authoritative_physical_output.dtype != np.float64
                    or not authoritative_physical_output.flags.writeable
                    or authoritative_physical_output.shape != tuple(x_target.shape)):
                raise ValueError(
                    "authoritative_physical_output must be a writable float64 "
                    "array or np.memmap with exactly the target batch shape"
                )
        if attack_input_is_target_normalized:
            if self.attack_normalization is None or self.target_normalization is None:
                raise ValueError(
                    "On-demand target-to-attack normalization requires both normalization objects"
                )
        
        effective_attack_kwargs = dict(attack_kwargs or {})
        if self.attack_normalization is not None:
            # Attack kwargs cannot override checkpoint-authorized surrogate normalization.
            for name, correct in (("normalization_mean", self.attack_normalization.mean),
                                  ("normalization_std", self.attack_normalization.std)):
                if name in effective_attack_kwargs and not np.array_equal(
                    np.asarray(effective_attack_kwargs[name]), np.asarray(correct)
                ):
                    raise ValueError(f"Attack-supplied {name} differs from authorized surrogate normalization")
                effective_attack_kwargs[name] = correct

        unsupported_preflight: list[tuple[int, str, str]] = []
        no_editable_preflight: dict[int, str] = {}
        ordered_source_ids: list[str] = []
        # The clean target input is also required to originate from the exact
        # physical baseline; otherwise model and oracle already disagree before
        # the attack runs. The check is chunked, no corpus-sized temporary.
        for verify_start in range(0, len(y_np), self.batch_size):
            verify_stop = min(verify_start + self.batch_size, len(y_np))
            reference = _as_numpy(_slice_batch(x_target, verify_start, verify_stop))
            reference_physical = _as_physical_shape(
                _slice_physical_source(clean_physical, verify_start, verify_stop), reference, feature_names
            )
            if verified_applicable is not None:
                source_batch = source_view[verify_start:verify_stop]
                try:
                    if isinstance(self.attack, FeatureSpaceAttack):
                        source_ids, source_fields, has_editable = verified_feature_preflight_chunk(
                            source_batch, reference_physical,
                            valid_mask[verify_start:verify_stop], feature_names,
                            self.attack.immutable_features,
                        )
                    else:
                        source_ids = tuple(source_batch[index].sample_id
                                           for index in range(len(source_batch)))
                        source_fields = verified_applicability(
                            source_batch, reference_physical,
                            valid_mask[verify_start:verify_stop], source_ids,
                        )
                except ConfigurationError as exc:
                    if str(exc).startswith('EVIDENCE_HOLD:'):
                        # Source IDs were bound before the cache was released;
                        # the failure does not establish per-row method support.
                        self._record_preflight(
                            bound_source_evidence_hold_ledger(
                                source_view,
                                method_id=str(getattr(self.attack, 'attack_name',
                                                      type(self.attack).__name__)),
                                reason=str(exc)),
                            source_view, held=True)
                    raise
                ordered_source_ids.extend(source_ids)
                verified_applicable[verify_start:verify_stop] = source_fields
                if isinstance(self.attack, FeatureSpaceAttack):
                    for row in np.flatnonzero(~has_editable):
                        no_editable_preflight[verify_start + int(row)] = 'NO_PERMITTED_COORDINATE'

            if isinstance(self.attack, FeatureSpaceAttack):
                optimizer_input = (reference.reshape(len(reference), *self.surrogate_input_shape)
                                   if self.surrogate_input_shape is not None else reference)
                self.attack._validate_optimizer_box(optimizer_input)
                if (getattr(self.attack, 'attack_name', None) == 'fgsm'
                        or finalizer_receipt(self.attack)['effective'] == 'hard_linf_budget_aware'):
                    mean = effective_attack_kwargs.get('normalization_mean')
                    std = effective_attack_kwargs.get('normalization_std')
                    if self.attack.operates_on_physical_features:
                        source_input = reference_physical
                    elif attack_input_is_target_normalized:
                        source_input = encode_normalized32(reference_physical, feature_names, mean, std)
                    else:
                        source_input = (reference if attack_input is None else
                                        _as_numpy(_slice_batch(attack_input, verify_start, verify_stop)))
                    if self.surrogate_input_shape is not None:
                        source_input = source_input.reshape(len(reference), *self.surrogate_input_shape)
                    preflight = prepare(self.attack, source_input, reference_physical.reshape(source_input.shape),
                            dict(normalization_mean=mean, normalization_std=std,
                                 valid_mask=None if valid_mask is None else valid_mask[verify_start:verify_stop],
                                 _source_applicable=None if verified_applicable is None else verified_applicable[verify_start:verify_stop]))
                    for row in np.flatnonzero(~preflight.eligible):
                        source_id = (source_batch[int(row)].sample_id
                                     if verified_applicable is not None else f'index:{verify_start + int(row)}')
                        unsupported_preflight.append(
                            (verify_start + int(row), source_id, preflight.support_reasons[int(row)]))
            canonical = encode_normalized32(
                reference_physical, feature_names,
                None if self.target_normalization is None else self.target_normalization.mean,
                None if self.target_normalization is None else self.target_normalization.std,
            )
            if reference.dtype != np.float32 or not np.array_equal(
                np.ascontiguousarray(reference).view(np.uint32),
                np.ascontiguousarray(canonical).view(np.uint32),
            ):
                raise RuntimeError(
                    f"Clean model/physical encoding mismatch in batch "
                    f"{verify_start}:{verify_stop}; re-encode clean inputs "
                    "from pre-normalization float64 physical source"
                )
            if mode_contract['budget_mode_requested'] == 'unbounded':
                # Radius removal is never permission to repair an invalid clean
                # source. Native admission behavior and owner dataset stay intact.
                source_gate = self.gatekeeper.validate(reference, feature_names,
                    authoritative_physical=reference_physical,
                    original_physical=reference_physical,
                    valid_mask=None if valid_mask is None else valid_mask[verify_start:verify_stop],
                    source_applicable=None if verified_applicable is None else verified_applicable[verify_start:verify_stop])
                if not np.all(source_gate.accepted):
                    raise ValueError('Invalid clean physical source for unbounded evaluation')

        # Report the exact selected membership before any model queries. A held
        # batch does not become an attack, even for its otherwise supported rows.
        if verified_applicable is not None:
            unsupported_reasons = {row: reason for row, _, reason in unsupported_preflight}
            # A definite no-edit source is not classified as method unsupported.
            no_editable_reasons = {row: reason for row, reason in no_editable_preflight.items()
                                   if row not in unsupported_reasons}
            ledger = build_feature_preflight_ledger(
                source_ids=ordered_source_ids,
                method_id=str(getattr(self.attack, 'attack_name', type(self.attack).__name__)),
                unsupported=unsupported_reasons,
                no_editable=no_editable_reasons,
            )
            held = bool(unsupported_reasons or no_editable_reasons)
            self._record_preflight(ledger, source_view, held=held)
            preflight_report = ledger.to_dict()
            if held:
                raise ConfigurationError(
                    'INCOMPLETE_RUN: feature-space preflight stopped before generation/query; '
                    f'counts={preflight_report["counts"]}; '
                    'attempted=0 scored=0; no ASR. See FEATURE_PREFLIGHT_LEDGER.'
                )

        # Fail preflight before querying even the clean evaluation target.
        final_attack_budget = (
            self.attack.final_budget_contract()
            if isinstance(self.attack, FeatureSpaceAttack) else None
        )
        if final_attack_budget is not None:
            if self.attack_normalization is None:
                provided = dict(attack_kwargs or {})
                if provided.get("normalization_mean") is None or provided.get("normalization_std") is None:
                    raise ValueError("A bounded attack must declare its authorized normalization")

        if progress is not None:
            progress('clean_inference', completed=0, total=len(y_np), unit='flows')
        with ModelQueryMeter(self.target_model) as clean_meter:
            baseline_pred, baseline_elapsed = _batched_predict(
                self.target_model, x_target, self.batch_size, valid_mask=valid_mask,
                progress=progress,
            )
        target_clean_counts = clean_meter.counts
        target_adv_counts = ModelQueryCounts()
        target_detector_clean_counts = ModelQueryCounts()
        target_detector_adv_counts = ModelQueryCounts()
        surrogate_counts = ModelQueryCounts()
        if len(baseline_pred) != len(y_np):
            raise ValueError("Target baseline predictions and labels have different lengths")

        n_samples = len(y_np)
        if self.logger:
            self.logger.info(
                "evaluation.engine_start samples=%d batch_size=%d attack=%s attack_model=%s "
                "target_model=%s strict_constraints=%s detector=%s",
                n_samples, self.batch_size, type(self.attack).__name__,
                type(self.attack_model).__name__, type(self.target_model).__name__,
                self.strict_constraints, type(self.detector).__name__ if self.detector else "none",
            )
        baseline_latency_ms = baseline_elapsed * 1000.0 / max(n_samples, 1)
        baseline_throughput = n_samples / baseline_elapsed if n_samples else 0.0
        if self.logger:
            self.logger.info(
                "evaluation.baseline_done samples=%d latency_ms_per_sample=%.3f throughput=%.2f",
                n_samples, baseline_latency_ms, baseline_throughput,
            )

        target_input = x if attack_input is None else attack_input

        success_batches: list[np.ndarray] = []
        query_batches: list[np.ndarray] = []
        distance_accumulator: PhysicalDistanceAccumulator | None = (
            PhysicalDistanceAccumulator(feature_names)
            if isinstance(self.attack, FeatureSpaceAttack) else None
        )
        accepted_batches: list[np.ndarray] = []
        perturbation_batches: list[dict[str, np.ndarray]] = []
        scored_batches: list[np.ndarray] = []
        adversarial_prediction_batches: list[np.ndarray] = []
        clean_detector_batches: list[np.ndarray] = []
        adversarial_detector_batches: list[np.ndarray] = []
        y_score_batches: list[np.ndarray] = []
        baseline_score_batches: list[np.ndarray] = []
        query_score_batches: list[np.ndarray] = []
        violation_counts: Counter[str] = Counter()
        first_feature_names: tuple[str, ...] | None = None
        first_feature_shape: tuple[int, ...] | None = None
        x_adv_target: np.ndarray | None = None
        success_available: bool | None = None
        queries_available: bool | None = None
        first_metadata: dict[str, Any] = {}
        # Additive, method-owned diagnostics across atomic source batches.
        method_diagnostic_counts: Counter[str] = Counter()
        projection_metadata: dict[str, Any] | None = None
        physical_noop_count = 0
        physical_noop_batches: list[np.ndarray] = []
        stage_counts: Counter[str] = Counter()
        stage_available = True
        stage_normalizer = None

        if self.detector is not None and not callable(getattr(self.target_model, "extract_features", None)):
            raise TypeError(
                f"Configured detector requires target wrapper {type(self.target_model).__name__} "
                "to implement extract_features(x)"
            )

        if progress is not None:
            progress('generate_and_gate', completed=0, total=n_samples, unit='flows')
        for start in range(0, n_samples, self.batch_size):
            stop = min(start + self.batch_size, n_samples)
            batch_kwargs = dict(effective_attack_kwargs)
            # Source-aligned saved Pointwise seeds are disk-backed arrays. Pass
            # only this batch and never expose provider RF scoring to generation.
            for field in ('_pointwise_starting_candidates', '_pointwise_seed_admitted',
                          '_pointwise_seed_queries'):
                if field in batch_kwargs:
                    batch_kwargs[field] = _slice_batch(batch_kwargs[field], start, stop)
            if verified_applicable is not None:
                batch_kwargs['_source_applicable'] = _isolated_attack_mask(verified_applicable[start:stop])
            if batch_kwargs.get("seed") is not None:
                batch_kwargs["seed"] = int(batch_kwargs["seed"]) + start

            x_batch = _slice_batch(x_target, start, stop)
            y_batch = y_np[start:stop]
            clean_target_physical = _as_physical_shape(
                _slice_physical_source(clean_physical, start, stop),
                x_batch,
                feature_names,
            )
            valid_mask_batch = None if valid_mask is None else _slice_batch(valid_mask, start, stop)
            batch_context = BatchContext(
                x_batch=x_batch,
                y_batch=y_batch,
                clean_physical_batch=clean_target_physical,
                valid_mask_batch=valid_mask_batch,
            )
            
            physical_feature_attack = (
                isinstance(self.attack, FeatureSpaceAttack)
                and bool(getattr(
                    self.attack,
                    "operates_on_physical_features",
                    False,
                ))
            )

            if physical_feature_attack:
                # Give the physical generator its own float64 batch workspace.
                # In-place generator mutations must never corrupt the pristine baseline
                # or a shared/memory-mapped physical dataset.
                attack_batch_input = np.array(
                    batch_context.clean_physical_batch,
                    dtype=np.float64,
                    copy=True,
                    order="C",
                )
            else:
                # Existing normalized-float32 behavior remains unchanged.
                attack_batch_input = _slice_batch(
                    target_input,
                    start,
                    stop,
                )

                if attack_input_is_target_normalized:
                    # Transfer attacks may require surrogate-specific normalization.
                    # Physical generators do not need this intermediate conversion.
                    attack_batch_input = encode_normalized32(
                        batch_context.clean_physical_batch,
                        feature_names,
                        self.attack_normalization.mean,
                        self.attack_normalization.std,
                    )

            # Bijective model-topology adaptation is a view, not re-extraction
            # or a float32->float64 inverse. Attack results are reshaped back
            # to the fixed target topology before final physical validation.
            if (self.surrogate_input_shape is not None
                    and isinstance(self.attack, FeatureSpaceAttack)):
                if int(np.prod(self.surrogate_input_shape)) != int(np.prod(x_batch.shape[1:])):
                    raise ValueError('Target and surrogate input widths do not match')
                attack_batch_input = attack_batch_input.reshape(
                    (stop - start, *self.surrogate_input_shape)
                )
            if '_pointwise_starting_candidates' in batch_kwargs:
                batch_kwargs['_pointwise_starting_candidates'] = np.asarray(
                    batch_kwargs['_pointwise_starting_candidates']).reshape(attack_batch_input.shape)

            expected_batch_size = stop - start
            # The authoritative mask is per-batch, not the entire corpus.
            # Explicitly override a stale mask supplied through attack_kwargs.
            # Padding must be invisible to randomized starts and PGD like updates,
            # in addition to the existing final float64 physical restoration.
            if batch_context.valid_mask_batch is not None:
                _, expected_time_steps, _ = layout(
                    attack_batch_input,
                    feature_names,
                )
                if tuple(batch_context.valid_mask_batch.shape) != (expected_batch_size, expected_time_steps):
                    raise ValueError(
                        f"valid_mask batch shape {tuple(batch_context.valid_mask_batch.shape)} != "
                        f"{(expected_batch_size, expected_time_steps)}"
                    )
                batch_kwargs["valid_mask"] = _isolated_attack_mask(batch_context.valid_mask_batch)
            else:
                # run(valid_mask=None) means no padding mask; never leak one
                # inherited from a different experiment via attack_kwargs.
                batch_kwargs.pop("valid_mask", None)
            if isinstance(self.attack, FeatureSpaceAttack):
                batch_kwargs["_clean_authoritative_physical"] = np.array(
                    batch_context.clean_physical_batch.reshape(attack_batch_input.shape),
                    dtype=np.float64, copy=True)

                batch_kwargs["_discrete_diagnostic_logger"] = self.logger
                batch_kwargs["_discrete_diagnostic_config"] = getattr(self, "discrete_diagnostics", None)
            # Surrogate-only scoped mask: all optimizer forward paths, including
            # direct attack.model.forward_differentiable(), see correct occupancy.
            mask_context = (
                self.attack_model.attack_mask_context(batch_context.valid_mask_batch)
                if isinstance(self.attack_model, PyTorchModelWrapper)
                else nullcontext()
            )
            # Independent metering is scoped strictly to generation. The
            # target guard is active even for an attack retaining a hidden
            # reference to the target; the evaluator does not supply one.
            with ModelQueryMeter(self.target_model, forbidden=True):
                with ModelQueryMeter(self.attack_model) as attack_meter:
                    with mask_context:
                        batch_result = self.attack.generate(
                            attack_batch_input, batch_context.y_batch, **batch_kwargs,
                        )
            surrogate_counts.add(attack_meter.counts)
            # Per-sample plugin counts are *inference record evaluations*.
            # Gradient forwards are separately metered. Every supplied per-record
            # inference attribution must agree with the independent generation meter;
            # query-based methods and TDTCE are required to supply it.
            claimed = batch_result.queries
            mandatory = self.attack.query_based or getattr(self.attack, 'attack_name', '') == 'tdtce'
            if self.attack_model is not None and (mandatory or claimed is not None):
                if claimed is None or np.asarray(claimed).ndim != 1 or (
                    int(np.asarray(claimed).sum()) != attack_meter.counts.inference_records
                ):
                    raise ValueError('Attack query telemetry contradicts independently metered surrogate inference')
            del attack_batch_input
            if self.logger:
                self.logger.debug(
                    "evaluation.attack_batch batch=%d:%d generated=%d success=%s queries=%s",
                    start, stop, expected_batch_size,
                    "yes" if batch_result.success_mask is not None else "no",
                    "yes" if batch_result.queries is not None else "no",
                )

            if not first_metadata:
                first_metadata = dict(batch_result.metadata)
            method_counts = batch_result.metadata.get('method_diagnostics')
            if method_counts is not None:
                if (not isinstance(method_counts, dict) or
                        any(not isinstance(key, str) or type(count) is not int or count < 0
                            for key, count in method_counts.items())):
                    raise ValueError('Method diagnostics require named nonnegative integer counts')
                method_diagnostic_counts.update(method_counts)
            receipt = batch_result.metadata.get('physical_projection')
            if receipt is not None:
                if projection_metadata is None:
                    projection_metadata = {**receipt, 'counts': {key: 0 for key in receipt['counts']},
                        'projected_count': 0, 'reasons': [], 'effective_mask': [],
                        'independent_gate_rejected_count': 0}
                for key in ('policy', 'norm', 'epsilon', 'normalization_sha256'):
                    if receipt[key] != projection_metadata[key]:
                        raise ValueError('Physical projection identity changed between batches')
                for key, count in receipt['counts'].items():
                    projection_metadata['counts'][key] += count
                projection_metadata['projected_count'] += receipt['projected_count']
                projection_metadata['reasons'].extend(receipt['reasons'])
                projection_metadata['effective_mask'].extend(receipt['effective_mask'])

            has_success_mask = batch_result.success_mask is not None
            has_queries = batch_result.queries is not None
            if success_available is None:
                success_available = has_success_mask
            elif has_success_mask != success_available:
                raise RuntimeError("Attack success_mask availability changed between batches")
            if queries_available is None:
                queries_available = has_queries
            elif has_queries != queries_available:
                raise RuntimeError("Attack queries availability changed between batches")

            if batch_result.success_mask is not None:
                success_batch = _as_numpy(batch_result.success_mask).reshape(-1)
                if len(success_batch) != expected_batch_size:
                    raise RuntimeError(
                        "Attack success_mask length changed or does not match its input batch: "
                        f"expected {expected_batch_size}, got {len(success_batch)}"
                    )
                success_batches.append(success_batch)
            if batch_result.queries is not None:
                query_batch = np.asarray(batch_result.queries).reshape(-1)
                if len(query_batch) != expected_batch_size:
                    raise RuntimeError(
                        "Attack queries length changed or does not match its input batch: "
                        f"expected {expected_batch_size}, got {len(query_batch)}"
                    )
                if query_batch.dtype.kind not in "iu" or np.any(query_batch < 0):
                    raise ValueError("Attack queries must be nonnegative integers for every attempt")
                query_batches.append(query_batch.astype(np.int64, copy=False))

            # No raw-to-classifier adapter exists; reject any unexpected raw output.
            require_problem_space_review(batch_result.raw_adversarial is not None)
            gate_valid_mask_batch = batch_context.valid_mask_batch
            if batch_result.adversarial is None or batch_result.authoritative_physical is None:
                raise RuntimeError("Feature attack must return BOTH dual representations")
            batch_feature_names = tuple(batch_result.feature_names or feature_names)
            x_adv_source = _as_numpy(batch_result.adversarial)
            if x_adv_source.dtype != np.float32:
                raise TypeError("Attack model representation must be float32")
            x_adv_physical = _as_physical_shape(
                batch_result.authoritative_physical, x_batch, batch_feature_names
            )
            if not x_adv_physical.flags.writeable or not x_adv_physical.flags.c_contiguous:
                x_adv_physical = np.array(x_adv_physical, dtype=np.float64, copy=True, order="C")

            if tuple(batch_feature_names) != tuple(feature_names):
                raise ValueError("Physical and target feature schemas differ")
            if isinstance(self.attack, FeatureSpaceAttack):
                # Feature-space adversaries must not rewrite protected original DIR=1 rows,
                # immutable metadata, or padding in the physical reference.
                _restore_target_physical_protected_inplace(
                    x_adv_physical, batch_context.clean_physical_batch, batch_feature_names,
                    immutable_features=getattr(self.attack, "immutable_features", ()),
                    valid_mask=batch_context.valid_mask_batch,
                    source_applicable=None if verified_applicable is None else verified_applicable[start:stop],
                )
            else:
                raise TypeError("Evaluation attack must be feature-space")
            same_bits = (
                x_adv_physical.reshape(expected_batch_size, -1).view(np.uint64)
                == batch_context.clean_physical_batch.reshape(expected_batch_size, -1).view(np.uint64)
            )
            batch_noops = np.all(same_bits, axis=1)
            physical_noop_batches.append(batch_noops)
            physical_noop_count += int(np.count_nonzero(batch_noops))

            if final_attack_budget is not None:
                # This is the actual gate input, including evaluator restoration.
                # The gate repeats its own independent budget check below.
                mean, std = batch_kwargs.get('normalization_mean'), batch_kwargs.get('normalization_std')
                final_failure = ~check_final_budget(x_adv_physical, batch_context.clean_physical_batch,
                    batch_feature_names, final_attack_budget, mean, std)
                identity = normalization_identity(batch_context.clean_physical_batch, batch_feature_names, mean, std)
                if stage_normalizer is not None and identity != stage_normalizer:
                    raise ValueError('Budget diagnostic source normalization changed between batches')
                stage_normalizer = identity
                if (finalizer_receipt(self.attack)['effective'] == 'hard_linf_budget_aware'
                        and final_failure.any()):
                    raise RuntimeError('Hard-Linf finalizer exceeded the budget at the actual gate input')
                stages = batch_result.budget_stage_failures
                if stages is None:
                    stage_available = False
                else:
                    stage_counts.update(budget_stage_counts(*stages, final_failure))

            # Encode directly from the resulting float64 physical
            # representation. The Gatekeeper independently checks this encoding.
            x_adv_batch = encode_normalized32(
                x_adv_physical, batch_feature_names,
                None if self.target_normalization is None else self.target_normalization.mean,
                None if self.target_normalization is None else self.target_normalization.std,
            )

            if len(x_adv_batch) != expected_batch_size:
                raise RuntimeError(
                    "Attack output length changed or does not match its input batch: "
                    f"expected {expected_batch_size}, got {len(x_adv_batch)}"
                )
            if first_feature_names is None:
                first_feature_names = batch_feature_names
                first_feature_shape = tuple(x_adv_batch.shape[1:])
                x_adv_target = np.empty(
                    (n_samples, *first_feature_shape),
                    dtype=np.float32,
                )
            else:
                if batch_feature_names != first_feature_names:
                    raise RuntimeError(
                        "Attack feature schema changed between batches: "
                        f"expected {first_feature_names}, got {batch_feature_names}"
                    )
                if tuple(x_adv_batch.shape[1:]) != first_feature_shape:
                    raise RuntimeError(
                        "Attack feature dimensions changed between batches: "
                        f"expected trailing shape {first_feature_shape}, "
                        f"got {tuple(x_adv_batch.shape[1:])}"
                    )
            assert x_adv_target is not None
            # Write each result straight into the final array. Do not retain a list
            # of all batches and then concatenate a second full-size corpus copy.
            x_adv_target[start:stop] = x_adv_batch
            if authoritative_physical_output is not None:
                # Optional disk-backed float64 sink for retaining the entire
                # authoritative physical corpus without using system RAM.
                authoritative_physical_output[start:stop] = x_adv_physical

            x_clean_batch = batch_context.x_batch
            y_batch = batch_context.y_batch
            baseline_batch = baseline_pred[start:stop]
            raw_intrinsic = batch_result.intrinsic_feasible_mask
            intrinsic = None
            if raw_intrinsic is not None:
                intrinsic = _as_numpy(raw_intrinsic)
                if intrinsic.dtype != np.bool_ or intrinsic.shape != (expected_batch_size,):
                    raise ValueError(
                        "Feature-space intrinsic_feasible_mask must be boolean "
                        f"with shape {(expected_batch_size,)}"
                    )

            gate = self.gatekeeper.validate(
                x_adv_batch,
                first_feature_names,
                authoritative_physical=x_adv_physical,
                original_physical=batch_context.clean_physical_batch,
                valid_mask=gate_valid_mask_batch,
                source_applicable=None if verified_applicable is None else verified_applicable[start:stop],
                method_ranges=(getattr(self.attack, 'clip_ranges', None)
                               if verified_applicable is not None else None),
                is_problem_space=False,
                attack_budget=final_attack_budget,
                budget_normalization_mean=batch_kwargs.get("normalization_mean"),
                budget_normalization_std=batch_kwargs.get("normalization_std"),
            )
            accepted_batch = np.asarray(gate.accepted, dtype=bool).reshape(-1)
            if intrinsic is not None:
                # Intrinsic checks are necessary but not sufficient: a flow
                # must also satisfy every independently checkable physical rule.
                accepted_batch &= intrinsic
                n_intrinsic_violations = int(np.count_nonzero(~intrinsic))
                if n_intrinsic_violations:
                    violation_counts["feature_space_intrinsic_feasibility"] += n_intrinsic_violations
            if len(accepted_batch) != expected_batch_size:
                raise RuntimeError(
                    "Gatekeeper accepted mask length does not match the generated batch: "
                    f"expected {expected_batch_size}, got {len(accepted_batch)}"
                )
            accepted_batches.append(accepted_batch)
            if isinstance(self.attack, FeatureSpaceAttack):
                perturbation_batches.append(normalized_perturbations(
                    x_adv_physical, batch_context.clean_physical_batch, first_feature_names,
                    batch_kwargs.get('normalization_mean'), batch_kwargs.get('normalization_std')))
            for violation in gate.violations:
                rule = str(getattr(violation, "rule", "unknown"))
                indices = getattr(violation, "indices", ())
                try:
                    violation_counts[rule] += len(np.unique(np.asarray(indices, dtype=np.int64)))
                except (TypeError, ValueError):
                    continue

            # Gatekeeper admission comes BEFORE target-dependent adversarial
            # detector scoring. Rejected samples retain NaN score placeholders
            # to keep all reporting arrays aligned with the original sample IDs.
            score_mask_batch = (
                accepted_batch if self.strict_constraints else np.ones(expected_batch_size, dtype=bool)
            )
            if self.detector is not None:
                virtual_mask = None
                if getattr(self.detector, 'preprocessing_magnitude', 0):
                    if verified_applicable is not None:
                        if self.detector.scoring_mask_builder is None:
                            raise ValueError('Lee registered scoring policy is unavailable')
                        virtual_mask = self.detector.scoring_mask_builder(
                            x_clean_batch, batch_context.valid_mask_batch,
                            verified_applicable[start:stop])
                    elif getattr(self.detector, 'REGISTRY_NAME', '') == 'mahalanobis_multilayer_val_calibrated':
                        raise ValueError('EVIDENCE_HOLD: Lee gradient scores require source applicability')
                with ModelQueryMeter(self.target_model) as detector_clean_meter:
                    clean_scores = _batched_detector_score(
                        self.detector, self.target_model, x_clean_batch, self.batch_size,
                        valid_mask=batch_context.valid_mask_batch,
                        score_perturbation_mask=virtual_mask,
                    )
                target_detector_clean_counts.add(detector_clean_meter.counts)
                adversarial_scores = np.full(expected_batch_size, np.nan, dtype=np.float64)
                if np.any(score_mask_batch):
                    with ModelQueryMeter(self.target_model) as detector_adv_meter:
                        adversarial_scores[score_mask_batch] = _batched_detector_score(
                            self.detector, self.target_model,
                            x_adv_batch[score_mask_batch], self.batch_size,
                            valid_mask=(None if gate_valid_mask_batch is None
                                        else gate_valid_mask_batch[score_mask_batch]),
                            score_perturbation_mask=(None if virtual_mask is None
                                                     else virtual_mask[score_mask_batch]),
                        )
                    target_detector_adv_counts.add(detector_adv_meter.counts)
                if len(clean_scores) != expected_batch_size:
                    raise RuntimeError('Detector must score every clean evaluation example')
                clean_detector_batches.append(clean_scores)
                adversarial_detector_batches.append(adversarial_scores)
            scored_batches.append(score_mask_batch)
            if queries_available:
                query_score_batches.append(query_batch[score_mask_batch])
            if np.any(score_mask_batch):
                with ModelQueryMeter(self.target_model) as target_adv_meter:
                    adversarial_predictions_batch = _batched_predict(
                        self.target_model,
                        x_adv_batch[score_mask_batch],
                        self.batch_size,
                        valid_mask=(None if gate_valid_mask_batch is None
                                    else gate_valid_mask_batch[score_mask_batch]),
                    )[0]
                target_adv_counts.add(target_adv_meter.counts)
                adversarial_prediction_batches.append(adversarial_predictions_batch)
                y_score_batches.append(y_batch[score_mask_batch])
                baseline_score_batches.append(baseline_batch[score_mask_batch])

            if distance_accumulator is not None:
                # A rejected sample has no target prediction. It still counts
                # as an eligible generation attempt, but never as a success.
                batch_adv_pred = np.full(expected_batch_size, -1, dtype=np.int64)
                if np.any(score_mask_batch):
                    batch_adv_pred[score_mask_batch] = adversarial_predictions_batch
                desired = self.benign_label if self.target_label is None else self.target_label
                batch_eligible = (baseline_batch == y_batch) & (y_batch != desired)
                batch_success = batch_eligible & accepted_batch & (batch_adv_pred == desired)
                distance_accumulator.update(
                    batch_context.clean_physical_batch, x_adv_physical,
                    batch_context.valid_mask_batch,
                    eligible=batch_eligible, accepted=accepted_batch,
                    successful=batch_success,
                )

            del batch_result, x_adv_batch, x_adv_physical, batch_context
            del x_clean_batch, y_batch, baseline_batch
            if x_adv_source is not None:
                del x_adv_source
            # Only count fully generated, independently gated, permissibly scored batches.
            if progress is not None:
                progress('generate_and_gate', completed=stop, total=n_samples, unit='flows')

        if x_adv_target is None or first_feature_names is None or first_feature_shape is None:
            raise ValueError("Evaluation requires at least one generated sample")

        accepted = np.concatenate(accepted_batches)
        score_mask = np.concatenate(scored_batches)
        adversarial_pred_full = np.full(n_samples, -1, dtype=np.int64)
        scored_predictions = (
            np.concatenate(adversarial_prediction_batches)
            if adversarial_prediction_batches
            else np.empty(0, dtype=np.int64)
        )
        adversarial_pred_full[score_mask] = scored_predictions
        y_score = np.concatenate(y_score_batches) if y_score_batches else np.empty(0, dtype=np.int64)
        base_score = (
            np.concatenate(baseline_score_batches)
            if baseline_score_batches
            else np.empty(0, dtype=np.int64)
        )
        adv_score = scored_predictions
        queries = np.concatenate(query_score_batches) if query_score_batches else None
        detector_clean_scores = (
            np.concatenate(clean_detector_batches) if clean_detector_batches else None
        )
        detector_adversarial_scores = (
            np.concatenate(adversarial_detector_batches) if adversarial_detector_batches else None
        )
        actual_feature_names = first_feature_names
        perturbations = ({key: np.concatenate([batch[key] for batch in perturbation_batches])
                          for key in perturbation_batches[0]} if perturbation_batches else None)
        if perturbations is not None:
            first_metadata['normalized_perturbation_summary'] = perturbation_summary(perturbations, accepted)
            first_metadata['budget_contract'] = attack_receipt(
                self.attack, seed_provider=first_metadata.get('seed_provider'))
        if projection_metadata is not None:
            projection_metadata['independent_gate_rejected_count'] = int(np.count_nonzero(~accepted))
            first_metadata['physical_projection'] = projection_metadata
        if method_diagnostic_counts:
            first_metadata['method_diagnostics'] = dict(method_diagnostic_counts)
        stage_diagnostics = dict(applicable=final_attack_budget is not None, attempted_count=n_samples)
        if final_attack_budget is not None:
            stage_diagnostics.update(available=stage_available, norm=final_attack_budget.norm,
                epsilon=final_attack_budget.epsilon, normalization_sha256=stage_normalizer,
                normalization_owner='authorized_attack_or_surrogate',
                comparator='exact_forward32_widen64_max_declared_float32_v1')
            if stage_available:
                stage_diagnostics.update(stage_counts)
            else:
                stage_diagnostics['reason'] = 'optimizer_stages_unavailable'
        else:
            stage_diagnostics['reason'] = 'no_registered_final_hard_budget'
        first_metadata['budget_stage_diagnostics'] = stage_diagnostics
        attack_result = AttackResult(
            adversarial=x_adv_target,
            success_mask=np.concatenate(success_batches) if success_available else None,
            queries=np.concatenate(query_batches) if queries_available else None,
            feature_names=actual_feature_names,
            metadata={**first_metadata, "final_budget": (
                None if final_attack_budget is None else {
                    "epsilon": final_attack_budget.epsilon,
                    "norm": final_attack_budget.norm,
                    "domain": final_attack_budget.domain,
                    "normalization_owner": "authorized_attack_or_surrogate",
                }
            ), "physical_authority": (
                "retained_in_caller_sink" if authoritative_physical_output is not None
                else "batch_local_not_retained"
            )},
            authoritative_physical=authoritative_physical_output,
        )

        if len(x_adv_target) != n_samples or len(accepted) != n_samples:
            raise ValueError(f"Attack produced an invalid sample count for a batch of {n_samples} labels")

        desired_label = self.benign_label if self.target_label is None else self.target_label
        successful = (base_score == y_score) & (y_score != desired_label) & (adv_score == desired_label)
        eligible_full = (baseline_pred == y_np) & (y_np != desired_label)
        # Independent physical admission is necessary for benchmark success.
        # Rejected attempts remain in the denominator as unsuccessful attempts.
        successful_full = eligible_full & accepted & (adversarial_pred_full == desired_label)

        metric_labels = self.class_labels
        if metric_labels is None:
            # Direct engine users without a declared schema still require a
            # valid universe when every candidate is rejected. Use the clean
            # full-test population, never only the scored accepted subset.
            observed = np.unique(np.concatenate((y_np, baseline_pred, adv_score)))
            metric_labels = tuple(int(value) for value in observed)

        # Avoid full-size x_score/x_adv_score Boolean-indexed copies. Distances
        # are calculated directly from the two full arrays in bounded chunks.
        metrics = evaluate_predictions(
            y_score,
            adv_score,
            labels=metric_labels,
            class_names=self.class_names,
            queries=queries,
            success_mask=successful,
            query_budget=(
                int(attack_result.metadata["query_budget"])
                if "query_budget" in attack_result.metadata
                else None
            ),
            accepted_mask=accepted[score_mask] if self.strict_constraints else accepted,
            baseline_pred=base_score,
            benign_label=self.benign_label,
            target_label=self.target_label,
            c_fp=self.c_fp,
            c_fn=self.c_fn,
        )
        if distance_accumulator is not None:
            metrics.update(distance_accumulator.summary())
            metrics["distance_domain_physical_aligned"] = 1.0
        else:
            metrics["distance_domain_physical_aligned"] = 0.0
            for key in ("mean_l0", "mean_l2", "mean_linf"):
                metrics[key] = float("nan")


        # Gated full-test defended outcomes use *clean* target predictions for
        # rejected candidates. They are NOT adversarial predictions.
        defended_predictions = baseline_pred.copy()
        defended_predictions[accepted & score_mask] = adversarial_pred_full[accepted & score_mask]
        groups = {
            "full_test_clean": (y_np, baseline_pred),
            "full_test_constraint_gated_defended": (y_np, defended_predictions),
            "accepted_subset_clean": (y_np[accepted], baseline_pred[accepted]),
            "accepted_subset_adversarial": (
                y_np[accepted], adversarial_pred_full[accepted]
            ),
        }
        for prefix, (true_subset, pred_subset) in groups.items():
            if len(true_subset) and np.any(pred_subset < 0):
                raise RuntimeError("Accepted population lacks target predictions")
            summary = classification_metrics(true_subset, pred_subset, metric_labels).as_dict()
            for key, value in summary.items():
                metrics[f"{prefix}_{key}"] = float(value)
            # Persist all schema class counts for this exact metric population,
            # including an empty accepted-only subset. These are descriptive
            # counts, never alternative ASR denominators.
            support = classification_support(true_subset, pred_subset, metric_labels)
            metrics[f"{prefix}_schema_complete"] = float(support['schema_complete'])
            metrics[f"{prefix}_predicted_only_class_count"] = float(len(support['predicted_only_classes']))
            for label, count in support['ground_truth_support'].items():
                metrics[f"{prefix}_support_class_{label}"] = float(count)
            for label, count in support['predicted_counts'].items():
                metrics[f"{prefix}_predicted_count_class_{label}"] = float(count)
        metrics["full_test_sample_count"] = float(n_samples)
        metrics["physical_noop_sample_count"] = float(physical_noop_count)
        metrics["method_unsupported_sample_count"] = float(
            projection_metadata['counts'].get('method_unsupported', 0)
            if projection_metadata is not None else 0
        )
        metrics["accepted_subset_sample_count"] = float(accepted.sum())
        # Independent oracle metering is authoritative for model operations;
        # attack-provided per-record counts are separately validated where
        # exact attribution is available (Square/A2PM/TDTCE).
        metrics.update(surrogate_counts.metrics('surrogate_generation'))
        metrics.update(target_clean_counts.metrics('target_clean'))
        metrics.update(target_adv_counts.metrics('target_adversarial_scored'))
        metrics.update(target_detector_clean_counts.metrics('target_detector_clean'))
        metrics.update(target_detector_adv_counts.metrics('target_detector_adversarial_scored'))
        metrics['query_accounting_contract_version'] = 2.0
        # The authoritative scalar query denominator is ALL generated records.
        # A batch of B forward-evaluated records costs B example queries, while
        # one call remains one invocation. Gradient-bearing forwards are never
        # silently added to black-box score queries.
        metrics['all_attempts_total_queries'] = float(surrogate_counts.inference_records)
        metrics['all_attempts_mean_queries'] = float(
            surrogate_counts.inference_records / n_samples if n_samples else float('nan')
        )
        metrics['query_telemetry_available'] = float(queries_available is True)
        metrics['per_sample_inference_query_attribution_available'] = float(queries_available is True)
        if queries_available:
            all_queries = np.asarray(attack_result.queries, dtype=np.int64)
            metrics['all_attempts_plugin_reported_inference_records'] = float(all_queries.sum(dtype=np.int64))
        else:
            metrics['all_attempts_plugin_reported_inference_records'] = float('nan')
        # The lower-level evaluator's legacy fields describe *plugin* arrays,
        # not independently metered model operations; keep their population
        # explicit instead of presenting them as authoritative generic queries.
        for old, new in (
            ('mean_queries', 'scored_subset_plugin_reported_mean_inference_queries'),
            ('mean_queries_to_evasion', 'scored_subset_plugin_reported_mean_inference_queries_to_evasion'),
        ):
            if old in metrics:
                metrics[new] = metrics.pop(old)
        metrics["final_hard_budget_checked"] = float(final_attack_budget is not None)
        metrics['budget_stage_diagnostics_applicable'] = float(stage_diagnostics['applicable'])
        if final_attack_budget is not None and stage_available:
            metrics.update({f'budget_stage_{key}':float(value) for key,value in stage_counts.items()})
        if final_attack_budget is not None:
            metrics["final_hard_budget_epsilon"] = float(final_attack_budget.epsilon)
            metrics["final_hard_budget_failure_count"] = float(
                violation_counts.get(
                    f"attack_budget_{final_attack_budget.norm}_{final_attack_budget.domain}", 0
                )
            )
        metrics["strict_constraints"] = float(self.strict_constraints)
        metrics["strict_feasible_benchmark"] = float(self.strict_constraints)
        metrics["strict_multiclass"] = float(self.strict_multiclass)
        metrics["scored_sample_count"] = float(score_mask.sum())
        metrics["rejected_sample_count"] = float((~accepted).sum())
        metrics["realizability_rate"] = float(accepted.mean()) if len(accepted) else 1.0
        metrics["inference_latency_ms_per_sample"] = float(baseline_latency_ms)
        metrics["throughput_flows_per_second"] = float(baseline_throughput)
        violation_metrics = {
            f"violation_{rule}": float(count)
            for rule, count in sorted(violation_counts.items())
        }
        metrics.update(violation_metrics)
        # Class-specific ASR and identification failures use the same attempted
        # source denominators as overall feasible ASR (not the scored subset).
        if not self.strict_constraints:
            metrics['asr_unconstrained_diagnostic'] = float(metrics.get('asr', float('nan')))
        metrics.update(_source_outcome_metrics(
            y_np, baseline_pred, adversarial_pred_full, accepted, score_mask,
            class_labels=metric_labels, class_names=self.class_names,
            benign_label=self.benign_label, target_label=self.target_label,
        ))
        metrics["gatekeeper_violation_total"] = float(sum(violation_metrics.values()))
        if self.detector is not None:
            assert detector_clean_scores is not None and detector_adversarial_scores is not None
            metrics["detector_enabled"] = 1.0
            # Matched pairs are the only defensible detector comparison.
            metrics["detection_auroc"] = detection_auroc(
                detector_clean_scores[accepted], detector_adversarial_scores[accepted]
            ) if np.any(accepted) else float('nan')
            metrics['detection_auroc_realizable'] = metrics['detection_auroc']
            metrics["detector_clean_score_mean"] = float(np.mean(detector_clean_scores))
            metrics["detector_adversarial_score_mean"] = (
                float(np.mean(detector_adversarial_scores[accepted])) if np.any(accepted) else float('nan')
            )
            metrics['detector_scored_adversarial_count'] = float(np.count_nonzero(score_mask))
            metrics["detector_adversarial_score_mean_realizable"] = (
                float(np.mean(detector_adversarial_scores[accepted])) if np.any(accepted) else float("nan")
            )
        else:
            metrics["detector_enabled"] = 0.0
        if self.attack_model is not None and self.attack_model is not self.target_model:
            metrics["transfer_attack"] = 1.0
        if self.logger:
            self.logger.info(
                "evaluation.done samples=%d scored=%d accepted=%d successful=%d asr=%.2f%% "
                "realizability=%.2f%% rejected=%d",
                n_samples, int(metrics["scored_sample_count"]),
                int(np.sum(accepted)), int(metrics["successful_sample_count"]),
                100.0 * metrics.get("asr", 0.0),
                100.0 * metrics["realizability_rate"],
                int(metrics["rejected_sample_count"]),
            )

        return EvaluationOutput(
            metrics=metrics,
            baseline_predictions=np.asarray(baseline_pred, dtype=np.int64),
            adversarial_predictions=adversarial_pred_full,
            accepted_mask=accepted,
            scored_mask=score_mask,
            attack_result=attack_result,
            detector_clean_scores=detector_clean_scores,
            detector_adversarial_scores=detector_adversarial_scores,
            defended_predictions=defended_predictions,
            normalized_perturbations=perturbations,
            physical_noop_mask=np.concatenate(physical_noop_batches),
        )
