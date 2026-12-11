"""Bounded model-free coverage receipts; no attack, training or model access."""

import json
from pathlib import Path

import numpy as np
import pytest

from core.packet_schema import CICIOMT2024_FIELDS
from evaluator.engine import (
    bound_source_evidence_hold_ledger,
    build_feature_preflight_ledger,
    read_feature_preflight_receipt,
    verified_feature_preflight_chunk,
    write_feature_preflight_receipt,
)
from test_ciciomt2024_curated_source import dataset_for, make_miniature


def _bound_test_source(tmp_path):
    root = tmp_path / 'sources'
    root.mkdir()
    generated = make_miniature(root, 'frame_control', tcp_control=True)
    files = next(generated)
    return generated, files


def test_source_bound_ordered_receipt_roundtrip_and_two_chunks(tmp_path):
    generator, source = _bound_test_source(tmp_path)
    try:
        with dataset_for(source) as dataset:
            indices = [7, 0, 3]
            physical = dataset.raw_arrays()[0][indices].copy()
            occupied = dataset.valid_mask[indices].copy()
            ids = tuple(dataset.sample_ids[i] for i in indices)
            view = dataset.raw_traffic.select(indices).bind_reference(physical, occupied, ids)
            dataset.release_raw_features()
            for spans in [[(0, 3)], [(0, 1), (1, 3)]]:
                observed = []
                for start, stop in spans:
                    verified_ids, fields, editable = verified_feature_preflight_chunk(
                        view[start:stop], physical[start:stop], occupied[start:stop],
                        CICIOMT2024_FIELDS, ('DIR', 'FLG'))
                    assert fields.shape == (stop-start, 20, 6)
                    assert editable.shape == (stop-start,)
                    observed.extend(verified_ids)
                assert tuple(observed) == ids
            ledger = build_feature_preflight_ledger(
                source_ids=ids, method_id='pgd', unsupported={0: 'physical_range:WIN'},
                no_editable={2: 'NO_PERMITTED_COORDINATE'})
            target = tmp_path / 'receipt.json'
            write_feature_preflight_receipt(target, ledger, bound_source_view=view)
            loaded = read_feature_preflight_receipt(target)
            assert loaded['rows'] == ledger.to_dict()['rows']
            assert loaded['selected_count'] == 3
            assert loaded['attempted'] == loaded['scored'] == 0
            assert loaded['feasible_asr'] is None
            assert loaded['counts'] == {
                'METHOD_UNSUPPORTED': 1,
                'NOT_ATTEMPTED_INCOMPLETE_RUN': 1,
                'NO_EDITABLE_COORDINATES_NOT_ATTEMPTED': 1,
            }
            assert [r['registered_source_id'] for r in loaded['rows']] == list(ids)
            # serialization must be deterministic and refuse destruction of evidence
            with pytest.raises(FileExistsError):
                write_feature_preflight_receipt(target, ledger, bound_source_view=view)
            alternate = tmp_path / 'alternate.json'
            write_feature_preflight_receipt(alternate, ledger, bound_source_view=view)
            assert target.read_bytes() == alternate.read_bytes()
            wrong = build_feature_preflight_ledger(source_ids=ids[::-1], method_id='pgd')
            with pytest.raises(ValueError, match='source|order|binding'):
                write_feature_preflight_receipt(tmp_path/'wrong.json', wrong,
                                               bound_source_view=view)
            tampered = json.loads(target.read_text())
            tampered['rows'][0]['preflight_disposition'] = 'SCORED'
            target.write_text(json.dumps(tampered))
            with pytest.raises(ValueError, match='checksum|integrity'):
                read_feature_preflight_receipt(target)
    finally:
        try:
            next(generator)
        except StopIteration:
            pass


def test_missing_source_authority_fails_closed_without_a_receipt(tmp_path):
    from core.exceptions import ConfigurationError
    from evaluator.engine import _require_bound_ciciomt_source

    destination = tmp_path / 'no-authority.json'
    for missing, occupancy in ((None, np.ones((3, 20), dtype=np.bool_)),
                               (None, None)):
        with pytest.raises(ConfigurationError, match=r'EVIDENCE_HOLD:.*source'):
            _require_bound_ciciomt_source(missing, selected_count=3,
                                          valid_mask=occupancy)
        assert not destination.exists()


def test_workflow_authority_binding_and_contradiction_fail_closed(tmp_path, caplog):
    from core.exceptions import ConfigurationError
    from workflow.evaluate import _bind_ciciomt_source_selection

    generator, source = _bound_test_source(tmp_path)
    try:
        with dataset_for(source) as dataset:
            indices = np.array([0, 3], dtype=np.int64)
            physical = dataset.raw_arrays()[0][indices].copy()
            bound = _bind_ciciomt_source_selection(dataset, indices, physical, None)
            assert bound.reference_digests is not None
            assert [bound[i].sample_id for i in range(len(bound))] == [
                dataset.sample_ids[int(i)] for i in indices]

            physical[0, 0, 0] += 1.0
            no_receipt = tmp_path / 'not-a-preflight.json'
            import logging
            logger = logging.getLogger('ciciomt-test-source-authority')
            with caplog.at_level(logging.ERROR, logger=logger.name):
                with pytest.raises(ConfigurationError, match='EVIDENCE_HOLD:.*binding'):
                    _bind_ciciomt_source_selection(dataset, indices, physical, logger)
            assert any('EVIDENCE_HOLD: registered source binding failed:' in record.message
                       for record in caplog.records)
            assert not no_receipt.exists()
            physical[0, 0, 0] -= 1.0

            original = dataset.raw_traffic
            try:
                dataset.raw_traffic = None
                with pytest.raises(ConfigurationError, match='EVIDENCE_HOLD:.*unavailable'):
                    _bind_ciciomt_source_selection(dataset, indices, physical, None)
            finally:
                dataset.raw_traffic = original
            assert not no_receipt.exists()
    finally:
        try:
            next(generator)
        except StopIteration:
            pass


def test_old_unattributed_global_receipt_schema_is_not_recognized(tmp_path):
    import hashlib
    import evaluator.engine as engine_module

    assert not hasattr(engine_module, 'write_global_feature_preflight_hold')
    payload = {
        'schema': 'ciciomt2024-feature-preflight-v1',
        'method_id': 'fgsm', 'selected_count': 3,
        'unattributed_selected_count': 3,
        'global_hold_reason': 'EVIDENCE_HOLD: no bound IDs',
        'rows': [], 'counts': {'EVIDENCE_HOLD_UNATTRIBUTED': 3},
        'attempted': 0, 'scored': 0, 'feasible_asr': None,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'),
                           allow_nan=False).encode('utf-8')
    path = tmp_path / 'obsolete-global.json'
    path.write_text(json.dumps({**payload,
             'payload_sha256': hashlib.sha256(canonical).hexdigest()}))
    with pytest.raises(ValueError, match='schema|contract|fields|coverage'):
        read_feature_preflight_receipt(path)


def test_bound_source_hold_receipt_preserves_ids_without_row_blame(tmp_path):
    generator, source = _bound_test_source(tmp_path)
    try:
        with dataset_for(source) as dataset:
            ids = tuple(dataset.sample_ids[i] for i in (0, 3))
            physical = dataset.raw_arrays()[0][[0, 3]].copy()
            valid = dataset.valid_mask[[0, 3]].copy()
            bound = dataset.raw_traffic.select([0, 3]).bind_reference(physical, valid, ids)
            dataset.release_raw_features()
            ledger = bound_source_evidence_hold_ledger(bound, method_id='pgd',
                   reason='EVIDENCE_HOLD: registered original values disagree')
            path = tmp_path / 'hold.json'
            write_feature_preflight_receipt(path, ledger, bound_source_view=bound)
            loaded = read_feature_preflight_receipt(path)
            assert loaded['counts'] == {'EVIDENCE_HOLD': 2}
            assert [row['registered_source_id'] for row in loaded['rows']] == list(ids)
            assert all(row['reason_code'].startswith('EVIDENCE_HOLD:') for row in loaded['rows'])
    finally:
        try:
            next(generator)
        except StopIteration:
            pass


def test_receipt_rejects_recomputed_checksum_with_fake_attempt(tmp_path):
    import hashlib
    generator, source = _bound_test_source(tmp_path)
    try:
        with dataset_for(source) as dataset:
            selected = [0, 3]
            physical = dataset.raw_arrays()[0][selected].copy()
            occupied = dataset.valid_mask[selected].copy()
            ids = tuple(dataset.sample_ids[i] for i in selected)
            bound = dataset.raw_traffic.select(selected).bind_reference(physical, occupied, ids)
            path = tmp_path / 'hold.json'
            ledger = build_feature_preflight_ledger(source_ids=ids, method_id='pgd')
            write_feature_preflight_receipt(path, ledger, bound_source_view=bound)
            content = json.loads(path.read_text())
            content['attempted'] = 1  # hash integrity cannot certify attack semantics
            payload = {key: value for key, value in content.items() if key != 'payload_sha256'}
            canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'),
                                   allow_nan=False).encode('utf-8')
            content['payload_sha256'] = hashlib.sha256(canonical).hexdigest()
            path.write_text(json.dumps(content))
            with pytest.raises(ValueError, match='contract'):
                read_feature_preflight_receipt(path)
    finally:
        try:
            next(generator)
        except StopIteration:
            pass


def test_receipt_rejects_rehashed_fabricated_outcomes_and_global_fields(tmp_path):
    import hashlib
    from copy import deepcopy

    generator, source = _bound_test_source(tmp_path)
    try:
        with dataset_for(source) as dataset:
            index = [0]
            physical = dataset.raw_arrays()[0][index].copy()
            occupied = dataset.valid_mask[index].copy()
            ids = [dataset.sample_ids[0]]
            bound = dataset.raw_traffic.select(index).bind_reference(physical, occupied, ids)
            original = tmp_path / 'original.json'
            write_feature_preflight_receipt(
                original, build_feature_preflight_ledger(source_ids=ids, method_id='pgd'),
                bound_source_view=bound)
            pristine = json.loads(original.read_text())
            for kind in ('status', 'no_op', 'scored', 'asr', 'counts', 'obsolete_global'):
                content = deepcopy(pristine)
                if kind in ('status', 'no_op'):
                    content['rows'][0]['preflight_disposition'] = (
                        'SCORED' if kind == 'status' else 'NO_OP')
                elif kind == 'scored':
                    content['scored'] = 1
                elif kind == 'asr':
                    content['feasible_asr'] = 0.9
                elif kind == 'counts':
                    content['counts']['PREFLIGHT_SUPPORTED_NOT_ATTEMPTED'] = 2
                else:
                    content['global_hold_reason'] = 'EVIDENCE_HOLD: forged'
                payload = {key: value for key, value in content.items()
                           if key != 'payload_sha256'}
                canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'),
                                       allow_nan=False).encode('utf-8')
                content['payload_sha256'] = hashlib.sha256(canonical).hexdigest()
                path = tmp_path / f'invalid-{kind}.json'
                path.write_text(json.dumps(content))
                with pytest.raises(ValueError):
                    read_feature_preflight_receipt(path)
    finally:
        try:
            next(generator)
        except StopIteration:
            pass


def test_receipt_rejects_an_unbound_selection(tmp_path):
    generator, source = _bound_test_source(tmp_path)
    try:
        with dataset_for(source) as dataset:
            ids = (dataset.sample_ids[0],)
            ledger = build_feature_preflight_ledger(source_ids=ids, method_id='pgd')
            target = tmp_path / 'not_source_bound.json'
            with pytest.raises(Exception, match='EVIDENCE_HOLD'):
                write_feature_preflight_receipt(target, ledger,
                                               bound_source_view=dataset.raw_traffic.select([0]))
            assert not target.exists()
    finally:
        try:
            next(generator)
        except StopIteration:
            pass


def test_scoring_release_barrier_still_blocks_engine_creation():
    from evaluator.engine import EvaluationEngine
    from constraints.gatekeeper import UniversalConstraintGatekeeper
    class ForbiddenModel:
        def predict(self, *args, **kwargs):
            raise AssertionError('UNAUTHORIZED_TARGET_QUERY')
    class ForbiddenAttack:
        def generate(self, *args, **kwargs):
            raise AssertionError('UNAUTHORIZED_ATTACK_GENERATION')
    with pytest.raises(Exception, match='HOLD|held|release|authorization|scoring'):
        EvaluationEngine(ForbiddenModel(), ForbiddenAttack(),
                         UniversalConstraintGatekeeper(), dataset_name='ciciomt2024')
