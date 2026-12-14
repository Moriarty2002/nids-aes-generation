"""Model-free orchestration of independently bound occurrence evidence.

Only bounded fixtures can reach the final positive *engineering* outcome. The
independent registry must be populated outside the candidate-producing boundary;
this process does not authenticate its custodian or expose a scoring capability.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any, Mapping, Sequence

import numpy as np

from attacks.result import AttackResult
from constraints.ciciomt2024_numerical import canonical, qualify_numerical_contract
from core.exceptions import ConfigurationError
from . import capture, interfaces, byte_auditor
from .authority_contract import assess_evidence_authority
from .source_view import build_source_view, canonical_window
from .clean_input import selected_capture
from data.ciciomt2024_source import SelectedFlow

METHODS = frozenset(('DeepRed', 'Mirage', 'TANTRA', 'DummyPCAPMutator'))
OUTCOMES = ('NATIVE_FAILED', 'UNAUTHORIZED', 'NUMERICAL_INVALID', 'EVIDENCE_HOLD',
            'NO_OP', 'VALID_BUT_UNSCORABLE', 'ELIGIBLE_BUT_UNSCORED')
# This receipt covers postponed native/PCAP evidence, not feature-space model training.
HOLDS = dict(real_admission='REAL_ADMISSION_HOLD', cnn_scoring='CNN_SCORING_NOT_AUTHORIZED',
             native_T30='NOT_RUN', physical='HOLD', actual_context='HOLD',
             production_authentication='NOT_CERTIFIED',
             production_numerical='COMPATIBILITY_HOLD', aggregate='DEFERRED_ORCHESTRATOR',
             per_flow_labels_verified=False, actual_packet_roles_verified=False)


def digest(raw: bytes) -> str:
    return sha256(raw).hexdigest()


@dataclass(frozen=True)
class AttemptPlan:
    attempt_id: str
    method: str
    source_namespace: str
    source_sha256: str
    target_first_ordinal: int
    endpoint: tuple[str, int] | None  # Declared fixture convention, not owner identity.


@dataclass(frozen=True)
class ObservedResult:
    """One preexisting AttackResult slot; no call to generate or model methods."""
    attack_result: Any
    metadata_bundle: bytes | None


def observe_result_batch(attempt_ids: Sequence[str], result: AttackResult,
                         metadata_bundles: Mapping[str, bytes]) -> list[tuple[str, ObservedResult]]:
    """Map the existing native batch contract to explicit attempt IDs.

    No success telemetry or normalized attack tensor is authority. A missing
    envelope remains a missing envelope; no implicit filesystem access occurs.
    Reject a malformed batch rather than guessing its slot correspondence.
    """
    ids = tuple(attempt_ids)
    if (not ids or any(type(i) is not str or not i.startswith('fixture:') for i in ids)
            or len(set(ids)) != len(ids) or not set(metadata_bundles) <= set(ids)):
        raise ValueError('INVALID_NATIVE_BATCH_IDS')
    if not isinstance(result, AttackResult):
        raise ValueError('NATIVE_BATCH_RESULT_TYPE')
    raw, feasible = result.raw_adversarial, result.intrinsic_feasible_mask
    if (not isinstance(raw, (list, tuple, np.ndarray))
            or isinstance(raw, np.ndarray) and raw.ndim != 1
            or len(raw) != len(ids)):
        raise ValueError('NATIVE_BATCH_SLOT_ALIGNMENT')
    if (not isinstance(feasible, np.ndarray) or feasible.dtype != np.bool_
            or feasible.shape != (len(ids),)):
        raise ValueError('NATIVE_BATCH_STATUS_ALIGNMENT')
    return [(attempt_id, ObservedResult(
        AttackResult(adversarial=None, raw_adversarial=[raw[index]],
                     intrinsic_feasible_mask=feasible[index:index+1].copy()),
        metadata_bundles.get(attempt_id))) for index, attempt_id in enumerate(ids)]


@dataclass(frozen=True)
class IndependentEvidence:
    """Separate owner/reviewer inputs, not fields on AttackResult.

    A bounded test can supply these as fabricated controls. Hashes alone never
    prove production authenticity. Full candidate context is separately observed,
    not fabricated from a target-only native result.
    """
    source: bytes
    candidate: bytes
    native_source: bytes
    native_candidate: bytes
    policy_bytes: bytes
    policy_sha256: str
    relation_bytes: bytes
    relation_sha256: str
    independent_receipt: bytes
    registration_bytes: bytes
    registration_sha256: str
    expected_context: Mapping[str, Any]


def _json_pinned(raw, pin):
    capture.require(type(raw) is bytes and digest(raw) == pin, 'INDEPENDENT_PIN_MISMATCH')
    parsed = json.loads(raw)
    capture.require(canonical(parsed) == raw, 'INDEPENDENT_NONCANONICAL_JSON')
    return parsed


def _receipt(plan):
    return dict(attempt_id=plan.attempt_id, method=plan.method, source_id=plan.source_namespace,
                source_sha256=plan.source_sha256, target_first_ordinal=plan.target_first_ordinal,
                candidate_sha256=None, outcome='EVIDENCE_HOLD', no_op=None, reasons=[],
                source=None, candidate=None, source_audit=None, candidate_audit=None,
                source_view=None, source_numerical=None,
                native_feasible=None, authorization=None, authority=None,
                selected=None, descendants=[], nonselected=[], numerical=None, gates=dict(HOLDS))


def _clock_check(cap):
    # The frozen decoder uses canonical microsecond quantization. Hold unresolved raw clock
    # precision rather than silently changing frozen grouping at a boundary.
    capture.require(all(r.ticks * 10**6 % r.resolution == 0 for r in cap.records),
                    'SUBMICROSECOND_RAW_CLOCK_HOLD')
    capture.require(sorted(cap.records, key=lambda r: (r.ticks, r.ordinal)) ==
                    sorted(cap.records, key=lambda r: (r.canonical_us, r.ordinal)),
                    'RAW_CANONICAL_ORDER_CONTRADICTION')


def _review(plan, observed, independent, fixture_statistics, consumed, registered_flow,
            scratch_dir, registered_roots):
    row = _receipt(plan)
    try:
        scratch = capture.external_scratch(scratch_dir, registered_roots=registered_roots)
        if registered_flow is not None:
            try:
                statistics_bytes, registration = registered_flow.normalization_binding()
                statistics_pin = registration['normalization_sha256']
                selected = selected_capture(registered_flow, scratch_dir=scratch)
                reference = registered_flow.canonical_window()
            except ConfigurationError as exc:
                row['reasons'].append(str(exc) or type(exc).__name__)
                return row
            row['registered_source'] = dict(registration, selected_capture_sha256=selected.observed.artifact,
                                             original_occurrences=selected.occurrences,
                                             context_authority='HOLD')
            if independent is not None:
                capture.require(independent.native_source == selected.raw,
                                'REGISTERED_SOURCE_SLICE_MISMATCH')
                expected = independent.expected_context
                capture.require(expected.get('scope') == 'fixture:registered-source:' + registered_flow.sample_id and
                                expected.get('split_sha256') == registration['split_manifest_hash'] and
                                expected.get('normalization_sha256') == statistics_pin,
                                'REGISTERED_EXPERIMENT_BINDING_MISMATCH')
        else:
            statistics_bytes, statistics_pin = fixture_statistics
        if independent is not None:
            capture.require(digest(independent.source) == plan.source_sha256, 'SOURCE_IDENTITY_MISMATCH')
            source = capture.parse(independent.source, plan.source_namespace, 'source')
            row['source'] = capture.reconstruct(source)
            _clock_check(source)
            capture.compare_frozen(source, row['source'], scratch_dir=scratch)
            row['source_audit'] = byte_auditor.audit_ledger(json.loads(canonical(row['source'])))
        if observed is None:
            row['reasons'].append('MISSING_ATTEMPT_RESULT')
            return row
        # Failure telemetry may exclude, but success telemetry cannot authorize.
        result = observed.attack_result
        feasible = result.intrinsic_feasible_mask
        capture.require(isinstance(feasible, np.ndarray) and feasible.dtype == np.bool_ and
                        feasible.shape == (1,), 'NATIVE_STATUS_MISSING_OR_MISALIGNED')
        row['native_feasible'] = bool(feasible[0])
        if independent is None and not feasible[0]:
            row.update(outcome='NATIVE_FAILED', reasons=['NATIVE_INTRINSIC_FAILURE'])
            return row
        if independent is None:
            row['reasons'].append('MISSING_INDEPENDENT_REGISTRY_ENTRY')
            return row
        candidate = capture.parse(independent.candidate, plan.attempt_id, 'candidate')
        row['candidate_sha256'] = candidate.artifact
        row['candidate'] = capture.reconstruct(candidate)
        row['no_op'] = independent.source == independent.candidate
        _clock_check(candidate)
        capture.compare_frozen(candidate, row['candidate'], scratch_dir=scratch)
        row['candidate_audit'] = byte_auditor.audit_ledger(json.loads(canonical(row['candidate'])))
        policy = _json_pinned(independent.policy_bytes, independent.policy_sha256)
        relation = _json_pinned(independent.relation_bytes, independent.relation_sha256)
        capture.require(policy['method'] == plan.method and policy['F'][0] == plan.target_first_ordinal,
                        'PLANNED_TARGET_OR_METHOD_MISMATCH')
        # Bind complete lineage before inspecting method-specific proof. Retain
        # chronological target choice and all descendants even on method HOLD.
        try:
            bound = interfaces.bind(source, candidate, row['source'], row['candidate'], policy,
                                    independent.policy_sha256, relation, independent.relation_sha256)
        except capture.Hold as exc:
            row.update(outcome='UNAUTHORIZED', reasons=[str(exc)])
            return row
        row.update(authorization=bound, selected=bound['selected'], descendants=bound['descendants'],
                   nonselected=bound['nonselected'])
        if not feasible[0]:
            row.update(outcome='NATIVE_FAILED', reasons=['NATIVE_INTRINSIC_FAILURE'])
            return row
        # Protected order across context and protected target, not only within
        # each partition. Do not infer protection from DIR.
        protected = set(policy['Vp']) | set(policy['K'])
        links = dict(relation['pairs'])
        before = [links[i] for i in row['source']['order'] if i in protected]
        after = [i for i in row['candidate']['order'] if i in set(before)]
        if before != after:
            row.update(outcome='UNAUTHORIZED', reasons=['PROTECTED_UNION_CANONICAL_ORDER'])
            return row
        source_view = build_source_view(source, row['source'], policy,
                                        independent.policy_sha256, independent.native_source,
                                        statistics_bytes, statistics_pin)
        row['source_view'] = source_view.receipt()
        if registered_flow is not None:
            capture.require(source_view.window.receipt() == reference.receipt(),
                            'REGISTERED_SOURCE_NUMERICAL_MISMATCH')
            links = source_view.provenance['native_slice']['slots']
            capture.require(len(links) == len(selected.occurrences), 'REGISTERED_SOURCE_OCCURRENCE_COUNT')
            row['registered_source']['source_slot_links'] = [
                dict(original=occurrence, full=link['full'], native=link['native'])
                for occurrence, link in zip(selected.occurrences, links)]
            # This route qualifies clean/no-op controls only. Independent production
            # context authority is not established by matching a selected slice.
            if not row['no_op']:
                row['reasons'].append('PROSPECTIVE_CHANGED_CANDIDATE_HOLD')
                return row
        raw = result.raw_adversarial
        capture.require(isinstance(raw, (list, tuple, np.ndarray)) and len(raw) == 1,
                        'NATIVE_RESULT_SLOT_MISSING')
        native = raw[0]
        # No implicit file reads and no mapping-to-PCAP invention. The accepted
        # PcapFlow record interface is observed without invoking the writer.
        if type(native) is not bytes and not (hasattr(native, 'global_header') and hasattr(native, 'records')):
            row['reasons'].append('NATIVE_MAPPING_OR_PATH_ONLY_PHYSICAL_HOLD')
            return row
        native_observation = interfaces.observe_capture(native, plan.attempt_id+'/native', 'candidate')
        capture.require(native_observation.artifact == digest(independent.native_candidate),
                        'NATIVE_OBSERVATION_MISMATCH')
        qualification = interfaces.qualify_capture_pair(
            independent.source, independent.candidate, source_namespace=plan.source_namespace,
            attempt_namespace=plan.attempt_id, root=policy, root_pin=independent.policy_sha256,
            relation=relation, relation_pin=independent.relation_sha256, method=plan.method,
            endpoint=plan.endpoint, native_source=independent.native_source,
            native_candidate=independent.native_candidate)
        row['authorization'] = qualification
        capture.require(canonical(qualification) == independent.independent_receipt,
                        'CONTRADICTORY_OR_MISSING_INDEPENDENT_RECEIPT')
        # Metadata authority is strictly fixture-scoped. Bind its digest context to
        # the actual independent evidence bytes; code/config/schema/split commitments are
        # separately supplied by the caller and remain production custody HOLD.
        expected = dict(independent.expected_context)
        required = dict(attempt_id=plan.attempt_id, source_sha256=source.artifact,
                        artifact_sha256=candidate.artifact, normalization_sha256=statistics_pin,
                        provenance_sha256=digest(independent.independent_receipt),
                        occurrence_relation_sha256=independent.relation_sha256,
                        protection_policy_sha256=independent.policy_sha256)
        capture.require(all(expected.get(k) == v for k, v in required.items()), 'AUTHORITY_EVIDENCE_CONTEXT_MISMATCH')
        authority = assess_evidence_authority(observed.metadata_bundle,
            approved_registration_bytes=independent.registration_bytes,
            approved_registration_sha256=independent.registration_sha256,
            expected_context=expected, consumed_attempt_ids=consumed)
        row['authority'] = authority
        if authority['decision'] != 'PASS_CONTROLLED_BINDINGS':
            row.update(outcome='UNAUTHORIZED' if authority['decision'] == 'INVALID' else 'EVIDENCE_HOLD',
                       reasons=authority['reasons'])
            return row
        consumed.append(authority['review_token'])
        # Select only the original-source-linked chronological descendant. No
        # user index, no best-valid fallback, no use of native success_mask.
        capture.require(qualification.get('selected') == row['selected'], 'SELECTED_DESCENDANT_CONTRADICTION')
        flow_index = next(i for i, flow in enumerate(row['candidate']['flows']) if flow['id'] == row['selected'])
        independent_observation = json.loads(independent.independent_receipt)
        source_window = source_view.window
        row['source_numerical'] = qualify_numerical_contract(
            source_window.physical, source_window.normalized, source_window.occupied,
            statistics_bytes=statistics_bytes, statistics_pin=statistics_pin, evidence=row['source'],
            independent_evidence=canonical(independent_observation['source']),
            applicability=source_window.applicable, flow_index=source_view.flow_index)
        window = canonical_window(row['candidate']['flows'][flow_index], statistics_bytes, statistics_pin)
        numerical = qualify_numerical_contract(window.physical, window.normalized, window.occupied,
            statistics_bytes=statistics_bytes, statistics_pin=statistics_pin, evidence=row['candidate'],
            independent_evidence=canonical(independent_observation['candidate']),
            applicability=window.applicable, flow_index=flow_index, delegation=qualification,
            independent_delegation=independent.independent_receipt)
        row['numerical'] = numerical
        row['window'] = window.receipt()
        decisions = numerical['decisions']
        row['reasons'] = qualification['reasons'] + [r['code'] for r in numerical['reasons']]
        if row['source_numerical']['decisions']['representation'] != 'PASS':
            row['reasons'].append('SOURCE_REPRESENTATION_NOT_QUALIFIED')
        source_decision = row['source_numerical']['decisions']['representation']
        if source_decision == 'INVALID' or decisions['representation'] == 'INVALID':
            row['outcome'] = 'NUMERICAL_INVALID'
        elif source_decision != 'PASS' or decisions['representation'] != 'PASS':
            row['outcome'] = 'EVIDENCE_HOLD'
        elif qualification['qualification'] != 'BOUNDED_FIXTURE_FORMAT_PASS' or decisions['method_feasibility'] != 'PASS_BOUNDED_FIXTURE':
            row['outcome'] = 'VALID_BUT_UNSCORABLE'
        else:
            row['outcome'] = 'NO_OP' if row['no_op'] else 'ELIGIBLE_BUT_UNSCORED'
        return row
    except (capture.Hold, ValueError, TypeError, KeyError, AttributeError, IndexError,
            StopIteration, AssertionError, OverflowError) as exc:
        row['reasons'].append(str(exc) or type(exc).__name__)
        return row


def review_attempts(planned, results, independent_registry, *, registered_sources=None,
                    fixture_statistics=None, scratch_dir=None):
    """Review planned attempts exactly once; no inference, metrics, or native runs.

    `results` is a sequence of (attempt ID, ObservedResult) pairs, not a dict,
    so duplicate submissions cannot silently overwrite earlier attempts.
    A malformed batch is rejected before any review. Missing results remain rows.
    Current evaluator calls require registered sources. Explicit independently
    pinned fabricated statistics are only for low-level bounded fixture controls.
    All frozen sorts use external scratch checked against every registered root
    in the batch; unsafe scratch leaves the affected attempts held.
    """
    planned = list(planned)
    ids = [p.attempt_id for p in planned]
    if (any(type(i) is not str or not i.startswith('fixture:') for i in ids) or
            len(set(ids)) != len(ids) or any(p.method not in METHODS for p in planned)):
        raise ValueError('INVALID_OR_DUPLICATE_FIXTURE_PLAN')
    if (fixture_statistics is None) == (registered_sources is None):
        raise ValueError('EXACTLY_ONE_STATISTICS_AUTHORITY_REQUIRED')
    if registered_sources is not None and (set(registered_sources) != set(ids) or
            any(not isinstance(flow, SelectedFlow) for flow in registered_sources.values())):
        raise ValueError('REGISTERED_ATTEMPT_SOURCE_ALIGNMENT')
    by_id = {}
    for key, result in results:
        if key not in ids or key in by_id:
            raise ValueError('UNEXPECTED_OR_DUPLICATE_RESULT')
        by_id[key] = result
    if not set(independent_registry) <= set(ids):
        raise ValueError('UNEXPECTED_REGISTRY_ENTRY')
    registered_roots = () if registered_sources is None else tuple(
        flow.source.registration.root for flow in registered_sources.values())
    consumed = []  # Bounded, in-process only; no durable replay assurance.
    rows = [_review(p, by_id.get(p.attempt_id), independent_registry.get(p.attempt_id),
                    fixture_statistics, consumed, None if registered_sources is None else registered_sources[p.attempt_id],
                    scratch_dir, registered_roots)
            for p in planned]
    counts = {key: sum(r['outcome'] == key for r in rows) for key in OUTCOMES}
    assert sum(counts.values()) == len(planned)
    return dict(attempted=len(planned), outcomes=counts,
                no_op_identity_count=sum(r['no_op'] is True for r in rows),
                actual_eligible=0, scored=0, rows=rows, gates=dict(HOLDS))
