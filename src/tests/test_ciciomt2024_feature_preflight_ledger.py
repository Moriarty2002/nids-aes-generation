"""Pure preflight coverage: no attack, detector, model or PCAP execution."""

import json
import warnings

import numpy as np
import pytest
import torch

from core.packet_schema import CICIOMT2024_FIELDS, CICIOMT2024_PAD_VALUES
from evaluator.engine import build_feature_preflight_ledger, preflight_editable_rows
from test_ciciomt2024_curated_source import miniature, dataset_for


NAMES = CICIOMT2024_FIELDS
IDS = tuple(f'{i:064x}' for i in range(4))


def test_mixed_preflight_is_complete_ordered_and_not_an_attack():
    ledger = build_feature_preflight_ledger(
        source_ids=IDS, method_id='fgsm',
        unsupported={1: 'physical_range:PL:packet0:allowed=0..50'},
        no_editable={3: 'NO_PERMITTED_COORDINATE'},
    )
    assert [row.registered_source_id for row in ledger.rows] == list(IDS)
    assert [row.selection_index for row in ledger.rows] == [0, 1, 2, 3]
    assert [row.preflight_disposition for row in ledger.rows] == [
        'NOT_ATTEMPTED_INCOMPLETE_RUN', 'METHOD_UNSUPPORTED',
        'NOT_ATTEMPTED_INCOMPLETE_RUN', 'NO_EDITABLE_COORDINATES_NOT_ATTEMPTED',
    ]
    payload = ledger.to_dict()
    assert payload['counts'] == {
        'NOT_ATTEMPTED_INCOMPLETE_RUN': 2, 'METHOD_UNSUPPORTED': 1,
        'NO_EDITABLE_COORDINATES_NOT_ATTEMPTED': 1,
    }
    assert payload['attempted'] == payload['scored'] == 0
    assert payload['feasible_asr'] is None
    assert json.loads(json.dumps(payload))['rows'][1]['registered_source_id'] == IDS[1]


def test_full_support_is_still_not_attempted():
    ledger = build_feature_preflight_ledger(source_ids=IDS, method_id='pgd')
    assert len(ledger.rows) == 4
    assert {row.preflight_disposition for row in ledger.rows} == {
        'PREFLIGHT_SUPPORTED_NOT_ATTEMPTED'}
    assert ledger.to_dict()['attempted'] == 0


def test_global_evidence_hold_never_invents_row_eligibility():
    ledger = build_feature_preflight_ledger(
        source_ids=IDS, method_id='cw',
        evidence_hold='EVIDENCE_HOLD: unbound registered source')
    assert all(row.preflight_disposition == 'EVIDENCE_HOLD' for row in ledger.rows)
    assert ledger.to_dict()['counts'] == {'EVIDENCE_HOLD': 4}
    assert not any('SUPPORTED' in row.preflight_disposition for row in ledger.rows)


def test_canonical_invalid_and_missing_evidence_are_distinct():
    ledger = build_feature_preflight_ledger(source_ids=IDS, method_id='bim',
        canonical_invalid={2: 'INVALID_PL: occupied position 0'})
    assert ledger.rows[2].preflight_disposition == 'CANONICAL_INVALID'
    assert ledger.rows[0].preflight_disposition == 'NOT_ATTEMPTED_INCOMPLETE_RUN'
    assert ledger.rows[2].reason_code == 'INVALID_PL: occupied position 0'


@pytest.mark.parametrize('bad_ids', [IDS[:2]+(IDS[0],), IDS[:3]+('unknown',)])
def test_rejects_duplicate_or_invalid_ids(bad_ids):
    with pytest.raises(ValueError, match='registered source ID'):
        build_feature_preflight_ledger(source_ids=bad_ids, method_id='fgsm')


def test_rejects_conflicting_or_out_of_range_dispositions():
    with pytest.raises(ValueError, match='overlap'):
        build_feature_preflight_ledger(source_ids=IDS, method_id='pgd',
            unsupported={0: 'box'}, no_editable={0: 'nothing'})
    with pytest.raises(ValueError, match='selection index'):
        build_feature_preflight_ledger(source_ids=IDS, method_id='pgd',
            unsupported={7: 'box'})


def test_chunk_partition_does_not_change_preflight_ledger():
    rows = [(0, None), (1, 'out-of-range'), (2, None), (3, None)]
    def ledger(chunks):
        unsupported = {}
        for chunk in chunks:
            for i, reason in chunk:
                if reason:
                    unsupported[i] = reason
        return build_feature_preflight_ledger(source_ids=IDS, method_id='fgsm',
                                             unsupported=unsupported).to_dict()
    assert ledger([rows]) == ledger([rows[:1], rows[1:3], rows[3:]])


def test_shared_physical_edit_preflight_observes_applicability_and_immutability():
    pad = np.array([CICIOMT2024_PAD_VALUES[n] for n in NAMES], dtype=np.float64)
    physical = np.broadcast_to(pad, (3, 20, 6)).copy()
    physical[0, 0] = [100., 0., 0., -1., -1., 64.]
    physical[1, 0] = [100., 0., 1., 0., 0., 64.]
    physical[2, 0] = [100., 0., 0., 0., 0., 64.]
    occupied = np.zeros((3, 20), dtype=np.bool_)
    occupied[:, 0] = True
    applicable = np.zeros((3, 20, 6), dtype=np.bool_)
    applicable[:, 0, :3] = True
    applicable[0, 0, 5] = True
    applicable[1:, 0, :] = True
    allowed = preflight_editable_rows(physical, occupied, applicable, NAMES,
                                     immutable_features=('DIR', 'FLG', 'PL', 'IAT', 'WIN', 'TTL'))
    assert allowed.tolist() == [False, False, False]
    allowed = preflight_editable_rows(physical.reshape(3, 120), occupied, applicable, NAMES,
                                     immutable_features=('DIR', 'FLG'))
    assert allowed.tolist() == [True, False, True]
    with pytest.raises(ValueError, match='Boolean'):
        preflight_editable_rows(physical, occupied, applicable.astype(np.int8), NAMES, ())


def test_preflight_rejects_noncanonical_physical_shape_even_with_same_element_count():
    physical = np.zeros((1, 10, 12), dtype=np.float64)
    occupied = np.zeros((1, 20), dtype=np.bool_)
    applicable = np.zeros((1, 20, 6), dtype=np.bool_)
    with pytest.raises(ValueError, match='Canonical six-field physical64 layout'):
        preflight_editable_rows(physical, occupied, applicable, NAMES, ())


def test_preflight_support_check_does_not_alias_readonly_registered_reference():
    physical = np.zeros((1, 20, 6), dtype=np.float64)
    physical[0, 0] = [100., 0., 0., -1., -1., 64.]
    physical.setflags(write=False)
    original_bits = physical.view(np.uint64).copy()
    occupied = np.zeros((1, 20), dtype=np.bool_)
    occupied[0, 0] = True
    applicable = np.zeros((1, 20, 6), dtype=np.bool_)
    applicable[0, 0, :3] = True
    applicable[0, 0, 5] = True
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        result = preflight_editable_rows(physical, occupied, applicable, NAMES, ('DIR', 'FLG'))
    assert result.tolist() == [True]
    assert np.array_equal(physical.view(np.uint64), original_bits)


def test_bound_source_to_preflight_ledger_uses_registered_order_after_cache_release(miniature):
    """The miniature source is independent of detached synthetic ledger IDs."""
    from data.ciciomt2024_source import verified_applicability
    from evaluator.engine import verified_feature_preflight_chunk

    with dataset_for(miniature, flatten=False) as dataset:
        positions = [0, 7, 3]
        physical = dataset.raw_arrays()[0][positions].copy()
        occupied = dataset.valid_mask[positions].copy()
        ids = tuple(dataset.sample_ids[i] for i in positions)
        bound = dataset.raw_traffic.select(positions).bind_reference(physical, occupied, ids)
        dataset.release_raw_features()
        with warnings.catch_warnings():
            warnings.simplefilter('error', UserWarning)
            names, fields, has_editable = verified_feature_preflight_chunk(
                bound, physical, occupied, NAMES, ('DIR', 'FLG'))
        assert names == ids
        np.testing.assert_array_equal(fields, verified_applicability(bound, physical, occupied, ids))
        assert has_editable.tolist() == [True, True, True]
        complete = build_feature_preflight_ledger(source_ids=names, method_id='pgd')
        assert [row.registered_source_id for row in complete.rows] == list(ids)
        assert [row.selection_index for row in complete.rows] == [0, 1, 2]
        assert set(complete.to_dict()['counts']) == {'PREFLIGHT_SUPPORTED_NOT_ATTEMPTED'}

        chunks = []
        for start, stop in ((0, 1), (1, 3)):
            part = verified_feature_preflight_chunk(bound[start:stop], physical[start:stop],
                occupied[start:stop], NAMES, ('DIR', 'FLG'))
            chunks.extend(part[0])
        assert tuple(chunks) == names
        with pytest.raises(Exception, match='EVIDENCE_HOLD'):
            verified_feature_preflight_chunk(bound, physical[::-1], occupied, NAMES,
                                            ('DIR', 'FLG'))
        altered = physical.copy()
        altered[0, 0, 0] = -1.
        # A detached invalid number is not an independently attested invalid source.
        with pytest.raises(Exception, match='EVIDENCE_HOLD'):
            verified_feature_preflight_chunk(bound, altered, occupied, NAMES,
                                            ('DIR', 'FLG'))


def test_bound_source_evidence_hold_uses_ids_without_inventing_support(miniature):
    from evaluator.engine import bound_source_evidence_hold_ledger

    with dataset_for(miniature) as dataset:
        positions = [9, 0, 5]
        physical = dataset.raw_arrays()[0][positions].copy()
        occupied = dataset.valid_mask[positions].copy()
        ids = tuple(dataset.sample_ids[i] for i in positions)
        bound = dataset.raw_traffic.select(positions).bind_reference(physical, occupied, ids)
        dataset.release_raw_features()
        ledger = bound_source_evidence_hold_ledger(bound, method_id='pgd',
                                                  reason='EVIDENCE_HOLD: contradictory source row')
        assert [row.registered_source_id for row in ledger.rows] == list(ids)
        assert ledger.to_dict()['counts'] == {'EVIDENCE_HOLD': 3}
        assert ledger.to_dict()['attempted'] == ledger.to_dict()['scored'] == 0
        with pytest.raises(Exception, match='EVIDENCE_HOLD'):
            bound_source_evidence_hold_ledger(dataset.raw_traffic, method_id='pgd',
                                              reason='EVIDENCE_HOLD: unbound source')
        with pytest.raises(ValueError, match='EVIDENCE_HOLD reason'):
            bound_source_evidence_hold_ledger(bound, method_id='pgd',
                                              reason='INVALID_PL: occupied position 0')


def test_attested_mixed_tcp_udp_preflight_has_exact_unsupported_row(tmp_path):
    """Use a declared numerical box and the real preflight kernel, not a generator."""
    from attacks._physical_linf_finalizer import prepare
    from core.dual_representation import encode_normalized32
    from evaluator.engine import verified_feature_preflight_chunk
    from test_ciciomt2024_curated_source import make_miniature, dataset_for
    from test_ciciomt2024_non_tcp_complete import _hard_linf_adapter

    root = tmp_path / 'mixed-source'
    root.mkdir()
    generated = make_miniature(root, 'frame_control', tcp_control=True)
    synthetic = next(generated)
    try:
        with dataset_for(synthetic) as dataset:
            positions = [0, 7, 3]
            physical = dataset.raw_arrays()[0][positions].copy()
            occupied = dataset.valid_mask[positions].copy()
            ids = tuple(dataset.sample_ids[i] for i in positions)
            view = dataset.raw_traffic.select(positions).bind_reference(physical, occupied, ids)
            dataset.release_raw_features()
            checked_ids, applicable, editable = verified_feature_preflight_chunk(
                view, physical, occupied, NAMES, ('DIR', 'FLG'))
            assert checked_ids == ids and editable.tolist() == [True, True, True]
            assert physical[0, 0, 3] == 1024. and (physical[1:, 0, 3] == -1.).all()
            assert applicable[0, 0, 3] and not applicable[1:, 0, 3].any()

            # The controlled WIN box is intentionally narrower than TCP=1024.
            # Inapplicable UDP=-1 is not a reason to reject either UDP flow.
            method = _hard_linf_adapter(1500.)
            method.clip_ranges = {'PL': (0., 1500.), 'IAT': (0., 1e6),
                                  'WIN': (0., 1000.), 'TTL': (0., 255.)}
            mean, std = np.zeros(6), np.ones(6)
            context = prepare(method, encode_normalized32(physical, NAMES, mean, std),
                              physical, dict(valid_mask=occupied, _source_applicable=applicable,
                                             normalization_mean=mean, normalization_std=std))
            assert context.eligible.tolist() == [False, True, True]
            reasons = {i: context.support_reasons[i] for i in range(len(ids))
                       if not context.eligible[i]}
            ledger = build_feature_preflight_ledger(source_ids=ids, method_id='pgd',
                                                    unsupported=reasons)
            assert [r.preflight_disposition for r in ledger.rows] == [
                'METHOD_UNSUPPORTED', 'NOT_ATTEMPTED_INCOMPLETE_RUN',
                'NOT_ATTEMPTED_INCOMPLETE_RUN']
            assert ledger.rows[0].reason_code.startswith('physical_range:WIN:')
            assert ledger.to_dict()['attempted'] == ledger.to_dict()['scored'] == 0
    finally:
        try:
            next(generated)
        except StopIteration:
            pass
