"""Captured IPv4 trailers and independently verified native UDP insertion."""

from ipaddress import IPv4Address
from pathlib import Path
import struct

import numpy as np
import pytest

from attacks.problem_space.deepred import _mutate, _write_pcap
from ciciomt_evidence import capture
from ciciomt_evidence.clean_input import prepare_clean_representation, selected_capture
from ciciomt_evidence.deepred_semantics import DeepRedLimits, deepred_method
from ciciomt_evidence.native_candidate import verify_native_candidate
from ciciomt_evidence.native_formats import ethernet_ipv4_trailing_bytes
from core.provenance import _file_sha256
from test_ciciomt2024_curated_source import dataset_for, make_miniature
import test_ciciomt2024_curated_source as curated
from workflow.native_support import (
    append_can_change_model_window, fixed_nonbenign_test_rows,
)

pytestmark = pytest.mark.held_workstream


@pytest.fixture(scope='module')
def padded_miniature(tmp_path_factory):
    """Produce signed synthetic shards whose original UDP frames have trailers."""
    native_udp = curated.udp
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(curated, 'udp', lambda *args, **kwargs:
                      native_udp(*args, **kwargs) + b'\xa5' * 10)
        yield from make_miniature(tmp_path_factory.mktemp('curated-padded'),
                                  'frame_control')


def _bound_test(dataset):
    candidate_rows = [int(i) for i in dataset.partition_indices['test']
                      if int(dataset._labels[int(i)]) != 0]
    row = next(i for i in candidate_rows if i != 0)
    return dataset.raw_traffic.select((row,)).bind_reference(
        dataset.raw_arrays()[0][[row]], dataset.valid_mask[[row]],
        [dataset.sample_ids[row]])[0]


def _native_change(selected, tmp_path, size=28):
    clean = selected_capture(selected, scratch_dir=tmp_path)
    first = clean.ledger['entries'][0]['decoded']
    native = prepare_clean_representation(
        clean, 'deepred', (first['src'], first['sport']))
    changed, counts = _mutate(
        native.native, IPv4Address(first['src']).packed,
        np.asarray((float(size), 0.0), dtype=np.float64),
        ('src2dst_bytes',), 1500, 4)
    path = tmp_path / 'changed.pcap'
    _write_pcap(path, changed)
    return clean, native, path, counts


def test_original_trailers_preserved_without_changing_canonical_pl(padded_miniature, tmp_path):
    with dataset_for(padded_miniature) as dataset:
        flow = dataset.raw_traffic[0]
        clean = selected_capture(flow, scratch_dir=tmp_path)
        assert len(clean.observed.records) == 105
        first = clean.ledger['entries'][0]['decoded']
        representation = prepare_clean_representation(
            clean, 'deepred', (first['src'], first['sport']))
        assert representation.evidence['original_ipv4_trailer_histogram'] == {'10': 105}
        assert all(ethernet_ipv4_trailing_bytes(r.frame, ihl5=True) == 10
                   for r in clean.observed.records)
        assert all(r.frame[-10:] == b'\xa5' * 10 for r in clean.observed.records)
        # The frozen feature sees captured Ethernet payload, not just IP length.
        assert clean.ledger['entries'][0]['decoded']['pl'] == len(clean.observed.records[0].frame) - 14
        assert clean.ledger['entries'][0]['decoded']['pl'] == (
            struct.unpack_from('!H', clean.observed.records[0].frame, 16)[0] + 10)
        assert not append_can_change_model_window(105)
        assert append_can_change_model_window(3)


def test_padded_registered_source_and_minimum_ethernet_insertion(
    padded_miniature, tmp_path,
):
    with dataset_for(padded_miniature) as dataset:
        flow = _bound_test(dataset)
        clean, native, path, counts = _native_change(flow, tmp_path)
        qualified = verify_native_candidate(
            flow, path, _file_sha256(path), scratch_dir=tmp_path,
            method=deepred_method(DeepRedLimits()))
        assert qualified.registered.source_id == flow.sample_id
        assert qualified.method_evidence['inserted_ip_bytes'] == counts['injected_ip_bytes'] == 28
        assert qualified.registered.evidence.changed_raw
        assert qualified.registered.evidence.changed_visible
        assert qualified.registered.evidence.original_count == len(clean.observed.records)
        original = len(clean.observed.records)
        candidate = capture.parse(path.read_bytes(), 'fixture-padded', 'candidate')
        assert all(candidate.records[i].frame == clean.observed.records[i].frame
                   for i in range(original))
        assert len(candidate.records[-1].frame) == 60
        assert candidate.records[-1].frame[-18:] == b'\x00' * 18
        assert qualified.registered.candidate_physical.shape == (20, 6)
        assert qualified.registered.candidate_normalized.dtype == np.float32
        assert qualified.registered.candidate_applicable.shape == (20, 6)


def test_tampered_original_trailer_fails_even_when_features_agree(
    padded_miniature, tmp_path,
):
    with dataset_for(padded_miniature) as dataset:
        flow = _bound_test(dataset)
        clean, _, path, _ = _native_change(flow, tmp_path)
        changed = bytearray(path.read_bytes())
        changed[24 + 16 + len(clean.observed.records[0].frame) - 1] ^= 0x07
        path.write_bytes(changed)
        with pytest.raises(capture.Hold, match='RAW_APPEND_ORIGINAL_CHANGED'):
            verify_native_candidate(flow, path, _file_sha256(path),
                                    scratch_dir=tmp_path,
                                    method=deepred_method(DeepRedLimits()))


def test_generated_eth_padding_must_be_only_the_required_zeros(
    padded_miniature, tmp_path,
):
    with dataset_for(padded_miniature) as dataset:
        flow = _bound_test(dataset)
        _, _, path, _ = _native_change(flow, tmp_path)
        content = bytearray(path.read_bytes())
        content[-1] = 1
        path.write_bytes(content)
        with pytest.raises(capture.Hold, match='DEEPRED_INSERTED_ETHERNET_PADDING'):
            verify_native_candidate(flow, path, _file_sha256(path),
                                    scratch_dir=tmp_path,
                                    method=deepred_method(DeepRedLimits()))


@pytest.mark.parametrize('defect', ('truncated', 'wrong_version', 'ihl_options'))
def test_original_ipv4_profile_stays_fail_closed(defect):
    from fixtures.ciciomt2024.fixtures import udp
    frame = bytearray(udp(padding=b'\xa5' * 10))
    if defect == 'truncated':
        struct.pack_into('!H', frame, 16, len(frame) - 14 + 1)
    elif defect == 'wrong_version':
        frame[14] = 0x65
    else:
        frame[14] = 0x46
    with pytest.raises(capture.Hold, match='ETHERNET_IPV4_CAPTURE_LENGTH'):
        ethernet_ipv4_trailing_bytes(bytes(frame), ihl5=True)


def test_predeclared_selection_is_checked_with_original_test_membership():
    labels = np.asarray([0, 7, 7, 1, 0, 7], dtype=np.int64)
    chosen, population = fixed_nonbenign_test_rows(labels, (0, 1, 2, 4, 5), (1, 5), limit=3)
    assert chosen == (1, 5) and population == 3
    for rows in ((1, 1), (3,), (0,), (2, 9)):
        with pytest.raises(ValueError, match='NATIVE_EXPLICIT_COHORT'):
            fixed_nonbenign_test_rows(labels, (0, 1, 2, 4, 5), rows, limit=3)
    with pytest.raises(ValueError, match='NATIVE_EXPLICIT_COHORT_LIMIT'):
        fixed_nonbenign_test_rows(labels, (0, 1, 2, 4, 5), (1, 2, 5, 1), limit=3)


def test_append_after_full_window_is_raw_changed_but_model_noop(
    padded_miniature, tmp_path,
):
    from ciciomt_evidence.raw_candidate import verify_changed_pcap
    from ciciomt_evidence.deepred_semantics import check_deepred
    with dataset_for(padded_miniature) as dataset:
        clean = selected_capture(dataset.raw_traffic[0], scratch_dir=tmp_path)
        first = clean.ledger['entries'][0]['decoded']
        native = prepare_clean_representation(clean, 'deepred',
                                              (first['src'], first['sport']))
        changed, _ = _mutate(
            native.native, IPv4Address(first['src']).packed,
            np.asarray([28., 0.], dtype=np.float64),
            ('src2dst_bytes',), 1500, 4)
        path = tmp_path / 'long-changed.pcap'
        _write_pcap(path, changed)
        limits = DeepRedLimits()
        evidence = verify_changed_pcap(
            clean.observed, path, _file_sha256(path), scratch_dir=tmp_path,
            policy=deepred_method(limits).policy)
        assert evidence.changed_raw and not evidence.changed_visible
        assert evidence.original_count == 105 and evidence.candidate_count == 106
        observed = capture.parse(path.read_bytes(), 'fixture-long-candidate', 'candidate')
        assert check_deepred(clean.observed, observed, evidence, limits)['inserted_ip_bytes'] == 28
        np.testing.assert_array_equal(evidence.window.physical, evidence.source_window.physical)
        np.testing.assert_array_equal(evidence.window.occupied, evidence.source_window.occupied)
        np.testing.assert_array_equal(evidence.window.applicable, evidence.source_window.applicable)


def test_explicit_registered_survey_reports_trailers_and_window_capability(
    padded_miniature, tmp_path, monkeypatch,
):
    import torch
    from runtime.experiment import ExperimentStore
    from workflow.registered_deepred_survey import survey_registered_deepred
    import workflow.registered_deepred_survey as survey
    dataset = dataset_for(padded_miniature)
    store = ExperimentStore(tmp_path / 'registered', dataset='ciciomt2024', create=True)
    checkpoint = tmp_path / 'mock-target.pt'
    torch.save({'seed_roles': {'split': 1}, 'input_shape': (20, 6),
                'model_state_sha256': 'c' * 64}, checkpoint)
    monkeypatch.setattr(survey, '_dataset_for_target', lambda *_args: dataset)
    monkeypatch.setattr(survey, '_qualified_target', lambda *_args: (None, None, {}))
    rows = tuple(int(i) for i in dataset.partition_indices['test']
                 if int(dataset._labels[int(i)]) != 0)[:2]
    result = survey_registered_deepred(
        dataset_root=padded_miniature[0], experiment_dir=store.root,
        target_checkpoint=checkpoint, scratch_dir=tmp_path / 'survey',
        survey_limit=2, native_limit=1, source_rows=rows)
    assert result['selection'] == 'EXPLICIT_PREDECLARED_NONBENIGN_TEST_ROWS'
    assert [entry['row'] for entry in result['rows']] == list(rows)
    assert result['supported_count'] == 2
    assert result['supported_append_visible_count'] == 2
    assert result['supported_append_model_noop_count'] == 0
    assert all(entry['original_ipv4_trailer_histogram'] == {'10': 3}
               for entry in result['rows'])
    assert result['generator']['status'] == 'HOLD_EXPLICIT_GENERATOR_CONFIG_REQUIRED'
    assert result['native_generations'] == 0 and result['attack_asr'] is None
