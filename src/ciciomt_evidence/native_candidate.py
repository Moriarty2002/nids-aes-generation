"""Shared admission boundary for native PCAP-producing attack methods.

The attack provides an artifact path only. Registered source facts, canonical
features, packet correspondence and method semantics are checked by framework
code before any candidate is eligible for ordinary model scoring.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from data.ciciomt2024_source import SelectedFlow

from . import capture
from .clean_input import selected_capture, prepare_clean_representation
from .raw_candidate import RawCandidateEvidence, RawEditPolicy
from .registered_candidate import RegisteredRawCandidate, verify_registered_candidate


MethodChecker = Callable[[capture.Capture, capture.Capture, RawCandidateEvidence], dict]


@dataclass(frozen=True)
class NativeMethodSpec:
    """Framework-owned method declaration and independent semantic checker."""

    policy: RawEditPolicy
    check: MethodChecker


@dataclass(frozen=True)
class QualifiedNativeCandidate:
    registered: RegisteredRawCandidate
    method_evidence: dict
    qualification: str = 'INDEPENDENT_PCAPHYSICAL_AND_METHOD_SEMANTICS'


def verify_native_candidate(
    selected: SelectedFlow,
    candidate_path: str | Path,
    expected_sha256: str,
    *,
    scratch_dir: str | Path,
    method: NativeMethodSpec,
) -> QualifiedNativeCandidate:
    """Require both registered physical proof and a separate method check.

    A method checker is implementation-side code, not an attack result callback.
    No attack-declared feature vector, membership map or intrinsic feasibility
    flag reaches this interface.
    """
    if not isinstance(method, NativeMethodSpec) or not callable(method.check):
        raise ValueError('NATIVE_METHOD_SPEC_REQUIRED')
    registered = verify_registered_candidate(
        selected, candidate_path, expected_sha256,
        scratch_dir=scratch_dir, policy=method.policy,
        method_checker_pending=method.policy.operation == 'rewrite')
    if not registered.evidence.changed_raw:
        raise capture.Hold('NATIVE_RAW_NO_OP')
    clean = selected_capture(selected, scratch_dir=scratch_dir)
    collection = selected.source.open()
    scratch = capture.external_scratch(scratch_dir, registered_roots=(collection.prod,))
    path = Path(candidate_path).resolve()
    capture.require(path.is_relative_to(scratch), 'NATIVE_CANDIDATE_OUTSIDE_SCRATCH')
    observed = capture.read_authorized(
        path, expected_sha256, 'native-verified:' + selected.sample_id, 'candidate')
    physical = method.check(clean.observed, observed, registered.evidence)
    if not isinstance(physical, dict) or not physical:
        raise ValueError('NATIVE_METHOD_CHECKER_EVIDENCE_REQUIRED')
    return QualifiedNativeCandidate(registered, physical)


@dataclass(frozen=True)
class NativeCohortPreflight:
    """Fixed ordered TEST population; no model query or generation has occurred."""

    method: NativeMethodSpec
    sources: tuple[SelectedFlow, ...]
    source_ids: tuple[str, ...]
    labels: tuple[int, ...]
    reasons: tuple[str | None, ...]

    @property
    def ready(self) -> bool:
        return bool(self.sources) and all(reason is None for reason in self.reasons)

    def to_dict(self) -> dict:
        return dict(schema='ciciomt2024-native-preflight-v1',
                    method=self.method.policy.method,
                    policy='RUN_ATOMIC_FAIL_CLOSED',
                    selected_count=len(self.sources),
                    method_supported=sum(reason is None for reason in self.reasons),
                    attempted=0, scored=0, attack_asr=None,
                    status='READY' if self.ready else 'HOLD',
                    rows=[dict(selection_index=i, source_id=source_id,
                               label=label, disposition='PREFLIGHT_SUPPORTED_NOT_ATTEMPTED'
                               if reason is None else 'METHOD_UNSUPPORTED_OR_EVIDENCE_HOLD',
                               reason=reason)
                          for i, (source_id, label, reason) in
                          enumerate(zip(self.source_ids, self.labels, self.reasons, strict=True))])


def preflight_native_cohort(
    sources: tuple[SelectedFlow, ...], method: NativeMethodSpec,
    *, scratch_dir: str | Path,
) -> NativeCohortPreflight:
    """Check every predeclared source before any native generation or target query.

    Clean-format support is method-specific; source identity, split membership,
    endpoints and full original occurrences remain framework-owned.
    """
    if not isinstance(sources, tuple) or not sources or not isinstance(method, NativeMethodSpec):
        raise ValueError('NATIVE_FIXED_COHORT_AND_METHOD_REQUIRED')
    ids, labels, reasons = [], [], []
    for selected in sources:
        if not isinstance(selected, SelectedFlow) or selected.reference_digest is None:
            raise ValueError('NATIVE_UNBOUND_COHORT_SOURCE')
        ids.append(selected.sample_id)
        dataset = selected.source.dataset()
        if dataset is None:
            raise ValueError('NATIVE_REGISTERED_DATASET_RELEASED')
        labels.append(int(dataset._labels[selected.row]))
        try:
            _, binding = selected.normalization_binding()
            capture.require(binding['partition'] == 'test', 'NATIVE_SOURCE_NOT_REGISTERED_TEST')
            selected.canonical_window()
            clean = selected_capture(selected, scratch_dir=scratch_dir)
            endpoint = tuple(clean.ledger['flows'][0]['anchor'])
            prepare_clean_representation(clean, method.policy.method, endpoint)
            if method.policy.method == 'tantra':
                capture.require(len(clean.observed.records) > method.policy.fixed_prefix,
                                'TANTRA_INSUFFICIENT_HISTORY')
            reasons.append(None)
        except (capture.Hold, ValueError) as error:
            reasons.append(f'{type(error).__name__}:{error}')
    if len(set(ids)) != len(ids):
        raise ValueError('NATIVE_DUPLICATED_SOURCE_ID')
    return NativeCohortPreflight(method, sources, tuple(ids), tuple(labels), tuple(reasons))
