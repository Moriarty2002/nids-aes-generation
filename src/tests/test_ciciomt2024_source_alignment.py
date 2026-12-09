"""Model-free source and native-result contracts using accepted B4 controls."""
from dataclasses import replace
import json

import numpy as np
import pytest

from attacks.problem_space.deepred import CaptureRecord, PcapFlow
from attacks.problem_space.dummy_pcap import DummyPCAPMutator
from attacks.problem_space.mirage import MirageProblemSpaceAttack
from attacks.problem_space.tantra import TantraProblemSpaceAttack
from attacks.result import AttackResult
from ciciomt_evidence import capture, pipeline
from ciciomt_evidence.source_view import build_source_view
from core.registry import ATTACKS
from test_ciciomt2024_evidence_pipeline import STATS, STATS_PIN, f, make_fixture, run, sha


def review_fixture_batch(planned, ids, result, envelopes, registry, *, fixture_statistics):
    return pipeline.review_attempts(planned, pipeline.observe_result_batch(ids, result, envelopes),
                                    registry, fixture_statistics=fixture_statistics)


def source_view(case, *, source_slice=None, policy=None, policy_pin=None, stats=STATS):
    plan, _, independent = case
    source = capture.parse(independent.source, plan.source_namespace, 'source')
    ledger = capture.reconstruct(source)
    return build_source_view(
        source, ledger, json.loads(independent.policy_bytes) if policy is None else policy,
        independent.policy_sha256 if policy_pin is None else policy_pin,
        independent.native_source if source_slice is None else source_slice, stats, STATS_PIN)


def accepted_changed_fixture(label='accepted-b4-insert'):
    # Reuse the previously accepted DEEPRED_CONTROLLED_INSERT, not a native run.
    rows = [(0, f.udp()),
            (1_000_000, f.udp(src=f.B, dst=f.A, sport=80, dport=1234)),
            (2_000_000, f.udp()), (3_000_000, f.udp(src=f.C, dst=f.D))]
    case = make_fixture(label=label, rows=rows,
                        changed=rows + [(2_000_001, f.udp(b'\0'*3, ident=11))],
                        insert=True)
    assert sha(case[2].source) == '250a9dc3d9ee4aa6a56886ab76ffbaccd4d4c62f94f713a61ac11dbc30593254'
    assert sha(case[2].candidate) == '397f6651f6a2ddc8fca4faad2848d0df83277db390e93ed80037c6a0e3be2a49'
    return case


def native_object(raw):
    observed = capture.parse(raw, 'fixture:object', 'candidate')
    return PcapFlow(observed.header, tuple(CaptureRecord(
        record.seconds, record.fraction, record.frame, record.origlen)
        for record in observed.records))


def test_accepted_changed_fixture_through_native_batch():
    plan, observed, independent = accepted_changed_fixture()
    result = AttackResult(adversarial=None, raw_adversarial=[native_object(independent.native_candidate)],
                          intrinsic_feasible_mask=np.array([True]), success_mask=np.array([False]))
    ledger = review_fixture_batch(
        [plan], [plan.attempt_id], result, {plan.attempt_id: observed.metadata_bundle},
        {plan.attempt_id: independent}, fixture_statistics=(STATS, STATS_PIN))
    row = ledger['rows'][0]
    assert ledger['attempted'] == 1 and ledger['actual_eligible'] == ledger['scored'] == 0
    assert row['outcome'] == 'ELIGIBLE_BUT_UNSCORED', row['reasons']
    assert row['no_op'] is False
    assert row['authorization']['counts'] == dict(RETAINED=4, EDITED=0, NEW=1, DELETED=0, REPLACED=0)
    assert row['source_numerical']['decisions']['representation'] == 'PASS'
    assert row['numerical']['decisions']['method_feasibility'] == 'PASS_BOUNDED_FIXTURE'
    assert row['source_view']['visible_members'] == [0, 1, 2]
    assert row['descendants'][0]['members'] == [0, 1, 2, 4]
    assert row['source_view']['context'][0][-1] == 3
    assert ledger['gates']['native_T30'] == 'NOT_RUN'


def test_source_scope_does_not_infer_ownership_and_keeps_suffix():
    rows = [(i*1_000_000, f.udp()) for i in range(102)]
    rows[1] = (rows[1][0], f.udp(src=f.B, dst=f.A, sport=80, dport=1234))
    rows.append((103_000_000, f.udp(src=f.C, dst=f.D)))
    case = make_fixture(rows=rows, editable=[1, 101])
    view = source_view(case)
    assert view.window.physical.dtype == np.float64 and view.window.normalized.dtype == np.float32
    assert view.window.physical.shape == view.window.normalized.shape == (20, 6)
    assert view.window.occupied.all() and not view.window.applicable[:, 3:5].any()
    assert view.window.physical[1, 2] == 1
    assert view.native_source == case[2].native_source
    proof = view.provenance
    assert [i[-1] for i in proof['editable']] == [1, 101]
    assert proof['protected'][0][-1] == 0 and proof['context'][0][-1] == 102
    assert proof['stored_only'] == list(range(20, 100)) and proof['overflow'] == [100, 101]
    assert len(proof['members']) == len(proof['native_slice']['slots']) == 102
    assert proof['label_verified'] is proof['role_verified'] is False
    for array in (view.window.physical, view.window.normalized, view.window.occupied, view.window.applicable):
        assert not array.flags.writeable


@pytest.mark.parametrize('case_name, reason', [
    ('truncated', 'NATIVE_SLICE_HEADER_OR_CARDINALITY'),
    ('changed', 'NATIVE_SLICE_RECORD_MISMATCH'),
    ('reordered', 'NATIVE_SLICE_RECORD_MISMATCH'),
    ('context', 'NATIVE_SLICE_HEADER_OR_CARDINALITY'),
    ('policy', 'ROOT_MISMATCH'),
    ('repinned_policy', 'ROOT_MISMATCH'),
    ('normalization', 'STATISTICS_IDENTITY_MISMATCH'),
])
def test_source_bridge_rejects_independent_alignment_errors(case_name, reason):
    rows = [(0, f.udp(ident=10)), (1, f.udp(ident=11)), (2, f.udp(src=f.C, dst=f.D))]
    case = make_fixture(rows=rows)
    kwargs = {}
    if case_name == 'truncated':
        kwargs['source_slice'] = f.pcap(rows[:1])
    elif case_name == 'changed':
        kwargs['source_slice'] = f.pcap([(0, f.udp(b'other')), rows[1]])
    elif case_name == 'reordered':
        kwargs['source_slice'] = f.pcap(rows[:2][::-1])
    elif case_name == 'context':
        kwargs['source_slice'] = f.pcap(rows)
    elif case_name in ('policy', 'repinned_policy'):
        policy = json.loads(case[2].policy_bytes)
        policy['Vp'] = []
        kwargs['policy'] = policy
        if case_name == 'repinned_policy':
            kwargs['policy_pin'] = capture.pin(policy)
    else:
        kwargs['stats'] = STATS + b'\n'
    with pytest.raises(capture.Hold, match=reason):
        source_view(case, **kwargs)


def test_source_numerical_mismatch_prevents_positive_fixture(monkeypatch):
    original = pipeline.qualify_numerical_contract
    def corrupt_source(physical, normalized, occupied, **kwargs):
        if kwargs['evidence']['capture']['role'] == 'source':
            physical = physical.copy()
            physical[0, 0] += 1
        return original(physical, normalized, occupied, **kwargs)
    monkeypatch.setattr(pipeline, 'qualify_numerical_contract', corrupt_source)
    row = run(accepted_changed_fixture())
    assert row['source_numerical']['decisions']['representation'] == 'INVALID'
    assert row['numerical']['decisions']['representation'] == 'PASS'
    assert row['outcome'] == 'NUMERICAL_INVALID'


@pytest.mark.parametrize('container', ['list', 'tuple', 'object_array'])
def test_native_batch_order_and_missing_planned_result(container):
    a = accepted_changed_fixture('batch-a')
    b = make_fixture(label='batch-b', native_failed=True)
    absent = make_fixture(label='batch-absent')
    raw = [native_object(b[2].native_candidate), native_object(a[2].native_candidate)]
    if container == 'tuple':
        raw = tuple(raw)
    elif container == 'object_array':
        array = np.empty(2, dtype=object)
        array[:] = raw
        raw = array
    result = AttackResult(adversarial=None, raw_adversarial=raw,
                          intrinsic_feasible_mask=np.array([False, True]),
                          success_mask=np.array([True, False]), metadata={'attack_admitted': True})
    ledger = review_fixture_batch(
        [a[0], b[0], absent[0]], [b[0].attempt_id, a[0].attempt_id], result,
        {p.attempt_id: observed.metadata_bundle for p, observed, _ in (a, b)},
        {p.attempt_id: evidence for p, _, evidence in (a, b, absent)}, fixture_statistics=(STATS, STATS_PIN))
    assert [row['attempt_id'] for row in ledger['rows']] == [a[0].attempt_id, b[0].attempt_id, absent[0].attempt_id]
    assert [row['outcome'] for row in ledger['rows']] == ['ELIGIBLE_BUT_UNSCORED', 'NATIVE_FAILED', 'EVIDENCE_HOLD']
    assert ledger['attempted'] == 3 and ledger['scored'] == ledger['actual_eligible'] == 0


@pytest.mark.parametrize('mode, reason', [
    ('duplicate', 'INVALID_NATIVE_BATCH_IDS'), ('real', 'INVALID_NATIVE_BATCH_IDS'),
    ('extra_metadata', 'INVALID_NATIVE_BATCH_IDS'), ('missing_raw', 'NATIVE_BATCH_SLOT_ALIGNMENT'),
    ('extra_raw', 'NATIVE_BATCH_SLOT_ALIGNMENT'), ('array_2d', 'NATIVE_BATCH_SLOT_ALIGNMENT'),
    ('numeric_mask', 'NATIVE_BATCH_STATUS_ALIGNMENT'), ('short_mask', 'NATIVE_BATCH_STATUS_ALIGNMENT'),
    ('fake_result', 'NATIVE_BATCH_RESULT_TYPE'),
])
def test_malformed_batch_is_not_silently_truncated(mode, reason):
    plan, observed, independent = make_fixture()
    ids, metadata = [plan.attempt_id], {plan.attempt_id: observed.metadata_bundle}
    result = observed.attack_result
    if mode == 'duplicate': ids *= 2
    elif mode == 'real': ids = ['real:attempt']
    elif mode == 'extra_metadata': metadata['fixture:unexpected'] = b'{}'
    elif mode == 'missing_raw': result.raw_adversarial = []
    elif mode == 'extra_raw': result.raw_adversarial *= 2
    elif mode == 'array_2d': result.raw_adversarial = np.empty((1, 1), dtype=object)
    elif mode == 'numeric_mask': result.intrinsic_feasible_mask = np.array([1])
    elif mode == 'short_mask': result.intrinsic_feasible_mask = np.array([], dtype=np.bool_)
    elif mode == 'fake_result': result = object()
    with pytest.raises(ValueError, match=reason):
        pipeline.observe_result_batch(ids, result, metadata)


def test_missing_envelope_and_wrong_native_slot_stay_held():
    plan, observed, independent = accepted_changed_fixture()
    result = observed.attack_result
    for raw, envelopes, reason in [
        (result.raw_adversarial, {}, 'MISSING_EVIDENCE_BUNDLE'),
        ([native_object(independent.native_source)], {plan.attempt_id: observed.metadata_bundle}, 'NATIVE_OBSERVATION_MISMATCH'),
    ]:
        result.raw_adversarial = raw
        ledger = review_fixture_batch(
            [plan], [plan.attempt_id], result, envelopes, {plan.attempt_id: independent}, fixture_statistics=(STATS, STATS_PIN))
        assert ledger['rows'][0]['outcome'] == 'EVIDENCE_HOLD'
        assert reason in ledger['rows'][0]['reasons']
        assert ledger['actual_eligible'] == ledger['scored'] == 0


@pytest.mark.parametrize('method', ['TANTRA', 'DummyPCAPMutator', 'Mirage'])
def test_mapping_result_retains_source_view_but_never_physical_candidate_proof(method):
    rows = f.ack_flow()
    case = make_fixture(method, rows=rows, native_override=[{'timestamp': 0., 'direction': 0, 'payload': b'ab',
                                                            'seq': 100, 'ack': 0, 'flags': 'AP'}])
    row = run(case)
    assert row['outcome'] == 'EVIDENCE_HOLD'
    assert row['source_view']['visible_members'] == [0, 1, 2]
    assert row['numerical'] is None
    assert 'NATIVE_MAPPING_OR_PATH_ONLY_PHYSICAL_HOLD' in row['reasons']


def test_existing_native_registrations_are_not_replaced():
    assert ATTACKS.get('deepred').__module__ == 'attacks.problem_space.deepred'
    assert ATTACKS.get('mirage') is MirageProblemSpaceAttack
    assert ATTACKS.get('tantra') is TantraProblemSpaceAttack
    assert ATTACKS.get('problem_space_dummy') is DummyPCAPMutator
    assert callable(ATTACKS.get('deepred').train)
    assert callable(ATTACKS.get('mirage').train)
    assert callable(ATTACKS.get('tantra').train)
    assert not hasattr(DummyPCAPMutator, 'train')
