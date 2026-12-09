"""Read-only registered clean input and cache-lifecycle controls."""
from dataclasses import replace
import importlib.util

import numpy as np
import pytest

from attacks.problem_space.deepred import PcapFlow
from ciciomt_evidence import capture
from ciciomt_evidence.clean_input import selected_capture
from core.exceptions import ConfigurationError
from evaluator.engine import EvaluationEngine, _slice_batch
from test_ciciomt2024_evidence_pipeline import make_fixture, envelope, sha, STATS
from fixtures.ciciomt2024 import fixtures as f
from test_ciciomt2024_curated_source import miniature, dataset_for, make_miniature


@pytest.fixture(scope='module', params=['parquet'] if importlib.util.find_spec('pyarrow') else ['frame_control'])
def miniature_tcp(tmp_path_factory, request):
    yield from make_miniature(tmp_path_factory.mktemp('curated-tcp'), request.param, tcp_control=True)


@pytest.mark.parametrize('flatten', [False, True])
def test_bound_selection_after_cache_release(miniature, flatten):
    with dataset_for(miniature, flatten=flatten) as dataset:
        indices = [7, 0, 3]
        raw = dataset.raw_traffic.select(indices)
        physical = dataset.raw_arrays()[0][indices]
        occupied = dataset.valid_mask[indices]
        ids = tuple(dataset.sample_ids[i] for i in indices)
        with pytest.raises(ValueError, match='ordered IDs'):
            raw.bind_reference(physical, occupied, ids[::-1])
        wrong = physical.copy()
        wrong.flat[0] += 1
        with pytest.raises(ValueError, match='physical64/occupancy mismatch'):
            raw.bind_reference(wrong, occupied, ids)
        wrong_mask = occupied.copy(); wrong_mask[0, 0] = False
        with pytest.raises(ValueError, match='physical64/occupancy mismatch'):
            raw.bind_reference(physical, wrong_mask, ids)
        bound = raw.bind_reference(physical, occupied, ids)
        before = [bound[i].canonical_window().receipt() for i in range(len(bound))]
        assert len(bound.reference_digests) == 3
        dataset.release_raw_features()
        assert dataset._canonical is dataset._raw_cache is dataset._normalized_cache is None
        assert [bound[i].canonical_window().receipt() for i in range(len(bound))] == before
        assert _slice_batch(bound, 1, 3)[0].canonical_window().receipt() == before[1]
        assert bound.select([2, 0])[1].canonical_window().receipt() == before[0]
        assert bound.by_id(ids[1]).canonical_window().receipt() == before[1]
        assert len(list(bound[1].iter_records())) == 105
        with pytest.raises(ValueError, match='clean feature row unavailable'):
            raw[0].canonical_window()
        with pytest.raises(ValueError, match='clean feature row unavailable'):
            raw.bind_reference(physical, occupied, ids)
        with pytest.raises(ValueError, match='physical64/occupancy parity'):
            replace(bound[0], reference_digest=bound[1].reference_digest).canonical_window()


def test_clean_udp_capture_preserves_all_original_occurrences(miniature):
    with dataset_for(miniature) as dataset:
        flow = dataset.raw_traffic[0]
        clean = flow.clean_input('deepred', endpoint=('192.0.2.1', 1000))
        assert isinstance(clean.native, PcapFlow)
        assert len(clean.native.records) == 105
        original = list(flow.iter_records())
        assert [r.frame for r in clean.native.records] == [r[-1] for r in original]
        assert clean.evidence['occurrence_count'] == 105
        assert clean.evidence['registered_source']['sample_id'] == flow.sample_id
        assert clean.evidence['clean_window'] == flow.canonical_window().receipt()
        assert [o['shard'] for o in clean.evidence['original_occurrences']] == [0]*60 + [1]*45
        assert clean.evidence['context_authority'] == 'HOLD'
        assert clean.evidence['role_verified'] is False
        assert clean.evidence['operational_permission'] == 'REAL_ADMISSION_HOLD'
        for method in ('mirage', 'tantra', 'problem_space_dummy'):
            with pytest.raises((ValueError, capture.Hold)):
                flow.clean_input(method, endpoint=('192.0.2.1', 1000))
        with pytest.raises(ValueError, match='ENDPOINT'):
            flow.clean_input('deepred', endpoint=('192.0.2.1', 1001))
        with pytest.raises(ValueError, match='UNKNOWN_NATIVE_METHOD'):
            flow.clean_input('unknown', endpoint=('192.0.2.1', 1000))
        with pytest.raises(ConfigurationError, match='REAL_ADMISSION_HOLD'):
            flow.native_input('deepred')


@pytest.mark.parametrize('method', ['mirage', 'tantra', 'problem_space_dummy'])
def test_clean_tcp_native_formats(miniature_tcp, method):
    with dataset_for(miniature_tcp) as dataset:
        flow = dataset.raw_traffic[0]
        clean = flow.clean_input(method, endpoint=('192.0.2.1', 1000))
        assert clean.evidence['occurrence_count'] == 105
        assert len(clean.evidence['mapping_slot_identities']) == 105
        if method == 'mirage':
            assert isinstance(clean.native, PcapFlow)
            assert len(clean.native.records) == 105
        else:
            assert len(clean.native) == 105
            assert [r['payload'] for r in clean.native[:3]] == [b'ab', b'cd', b'']
            assert [r['direction'] for r in clean.native[:3]] == [0, 0, 1]
        assert clean.evidence['context_authority'] == 'HOLD'
        with pytest.raises(ValueError, match='ENDPOINT|SENDER'):
            flow.clean_input(method, endpoint=('192.0.2.2', 81))
        if method != 'mirage':
            reverse = flow.clean_input(method, endpoint=('192.0.2.2', 80))
            assert [r['direction'] for r in reverse.native[:3]] == [1, 1, 0]
            assert reverse.evidence['role_verified'] is False
        with pytest.raises(ConfigurationError, match='REAL_ADMISSION_HOLD'):
            flow.native_input(method)


@pytest.mark.parametrize('flatten', [False, True])
def test_registered_noop_evidence_uses_actual_split_statistics(miniature, flatten):
    with dataset_for(miniature, flatten=flatten) as dataset:
        view = dataset.raw_traffic.select([0]).bind_reference(
            dataset.raw_arrays()[0][[0]], dataset.valid_mask[[0]], [dataset.sample_ids[0]])
        flow = view[0]
        registered_bytes, binding = flow.normalization_binding()
        rows = [(r[3], r[-1]) for r in flow.iter_records()]
        # An independently designated extra context flow is supplied by the
        # fixture authority. The selected slice is never the whole context.
        rows.append((rows[-1][0] + 1, f.udp(src=f.C, dst=f.D)))
        plan, observed, independent = make_fixture(rows=rows, endpoint=(f.A, 1000))
        context = dict(independent.expected_context,
                       scope='fixture:registered-source:' + flow.sample_id,
                       normalization_sha256=binding['normalization_sha256'],
                       split_sha256=binding['split_manifest_hash'])
        reg, bundle = envelope(context)
        independent = replace(independent, registration_bytes=reg, registration_sha256=sha(reg),
                              expected_context=context)
        observed = replace(observed, metadata_bundle=bundle)
        assert sha(registered_bytes) != sha(STATS)
        reference = flow.canonical_window().receipt()
        dataset.release_raw_features()
        ledger = EvaluationEngine.review_ciciomt_result_batch(
            [plan], [plan.attempt_id], observed.attack_result,
            {plan.attempt_id: observed.metadata_bundle}, {plan.attempt_id: independent},
            registered_sources={plan.attempt_id: flow})
        row = ledger['rows'][0]
        assert row['outcome'] == 'NO_OP', row['reasons']
        assert row['source_view']['window'] == row['window'] == reference
        assert row['registered_source']['training_ids_sha256'] == binding['training_ids_sha256']
        assert row['registered_source']['context_authority'] == 'HOLD'
        assert len(row['registered_source']['source_slot_links']) == 105
        assert len(row['source_view']['context']) == 1
        assert row['source_numerical']['decisions']['representation'] == 'PASS'
        assert row['numerical']['decisions']['representation'] == 'PASS'
        assert ledger['actual_eligible'] == ledger['scored'] == 0
        assert ledger['gates']['real_admission'] == 'REAL_ADMISSION_HOLD'
        with pytest.raises(TypeError, match='statistics_bytes'):
            EvaluationEngine.review_ciciomt_attempts(
                [plan], [(plan.attempt_id, observed)], {plan.attempt_id: independent},
                statistics_bytes=STATS, registered_sources={plan.attempt_id: flow})
        bad = replace(independent, expected_context=dict(context, split_sha256='0'*64))
        held = EvaluationEngine.review_ciciomt_attempts(
            [plan], [(plan.attempt_id, observed)], {plan.attempt_id: bad},
            registered_sources={plan.attempt_id: flow})['rows'][0]
        assert held['outcome'] == 'EVIDENCE_HOLD'
        assert 'REGISTERED_EXPERIMENT_BINDING_MISMATCH' in held['reasons']
        bad = replace(independent, native_source=independent.native_source[:-1])
        held = EvaluationEngine.review_ciciomt_attempts(
            [plan], [(plan.attempt_id, observed)], {plan.attempt_id: bad},
            registered_sources={plan.attempt_id: flow})['rows'][0]
        assert held['outcome'] == 'EVIDENCE_HOLD'
        assert 'REGISTERED_SOURCE_SLICE_MISMATCH' in held['reasons']


@pytest.mark.parametrize('defect,reason', [
    ('header', 'INCOMPATIBLE_CAPTURE_HEADERS'),
    ('duplicate', 'DUPLICATE_ORIGINAL_OCCURRENCE'),
    ('truncated', 'SELECTED_CAPTURE_MEMBERSHIP'),
])
def test_clean_capture_rejects_malformed_membership(miniature, monkeypatch, defect, reason):
    with dataset_for(miniature) as dataset:
        flow = dataset.raw_traffic[0]
        records = list(flow.iter_records())
        if defect == 'header':
            record = records[60]
            header = record[4][:8] + bytes([record[4][8] ^ 1]) + record[4][9:]
            records[60] = (*record[:4], header, *record[5:])
        elif defect == 'duplicate':
            records[1] = (*records[0][:3], *records[1][3:])
        else:
            records = records[:-1]
        monkeypatch.setattr(type(flow), 'iter_records', lambda self: iter(records))
        with pytest.raises(ValueError, match=reason):
            selected_capture(flow)


def test_clean_capture_never_expands_audit_limits(miniature, monkeypatch):
    with dataset_for(miniature) as dataset:
        flow = dataset.raw_traffic[0]
        collection, metadata = flow._metadata()
        monkeypatch.setattr(type(flow), '_metadata', lambda self: (
            collection, dict(metadata, observed_count=capture.MAX_PACKETS + 1)))
        with pytest.raises(ValueError, match='SELECTED_CAPTURE_LIMIT'):
            selected_capture(flow)


@pytest.mark.parametrize('defect,reason', [
    ('normalization', 'Registered normalization identity mismatch'),
    ('membership', 'Registered split identity mismatch'),
])
def test_registered_validation_holds_only_affected_attempt(miniature, defect, reason):
    with dataset_for(miniature) as good, dataset_for(miniature) as bad:
        flows = []
        for dataset in (good, bad):
            flow = dataset.raw_traffic.select([0]).bind_reference(
                dataset.raw_arrays()[0][[0]], dataset.valid_mask[[0]], [dataset.sample_ids[0]])[0]
            flows.append(flow)
        good_flow, bad_flow = flows
        _, binding = good_flow.normalization_binding()
        rows = [(r[3], r[-1]) for r in good_flow.iter_records()]
        rows.append((rows[-1][0] + 1, f.udp(src=f.C, dst=f.D)))
        plans, results, registry, sources = [], [], {}, {}
        for label, flow in (('before', good_flow), ('invalid', bad_flow),
                            ('after', good_flow), ('missing', good_flow)):
            plan, observed, independent = make_fixture(rows=rows, endpoint=(f.A, 1000), label=label)
            context = dict(independent.expected_context,
                           scope='fixture:registered-source:' + flow.sample_id,
                           normalization_sha256=binding['normalization_sha256'],
                           split_sha256=binding['split_manifest_hash'])
            reg, bundle = envelope(context)
            plans.append(plan)
            if label != 'missing':
                results.append((plan.attempt_id, replace(observed, metadata_bundle=bundle)))
            registry[plan.attempt_id] = replace(independent, registration_bytes=reg,
                                               registration_sha256=sha(reg), expected_context=context)
            sources[plan.attempt_id] = flow
        good.release_raw_features()
        bad.release_raw_features()
        if defect == 'normalization':
            bad.normalization = replace(bad.registered_normalization())
        else:
            bad.registered_split['train_ids'] = bad.registered_split['train_ids'][1:]
        ledger = EvaluationEngine.review_ciciomt_attempts(
            plans, results, registry, registered_sources=sources)
        assert ledger['attempted'] == sum(ledger['outcomes'].values()) == 4
        assert [row['attempt_id'] for row in ledger['rows']] == [p.attempt_id for p in plans]
        assert [row['outcome'] for row in ledger['rows']] == ['NO_OP', 'EVIDENCE_HOLD', 'NO_OP', 'EVIDENCE_HOLD']
        assert ledger['rows'][1]['reasons'] == [reason]
        assert ledger['rows'][3]['reasons'] == ['MISSING_ATTEMPT_RESULT']
        assert ledger['actual_eligible'] == ledger['scored'] == 0


def test_unexpected_registered_runtime_error_propagates(miniature, monkeypatch):
    with dataset_for(miniature) as dataset:
        flow = dataset.raw_traffic[0]
        plan, _, _ = make_fixture()

        def broken(self):
            raise RuntimeError('unexpected implementation failure')

        monkeypatch.setattr(type(flow), 'normalization_binding', broken)
        with pytest.raises(RuntimeError, match='unexpected implementation failure'):
            EvaluationEngine.review_ciciomt_attempts(
                [plan], [], {}, registered_sources={plan.attempt_id: flow})
