"""Bounded registered changed-PCAP diagnostics; no native attack effectiveness."""

import struct

import numpy as np
import pytest
import torch

from ciciomt_evidence import capture
from ciciomt_evidence.clean_input import selected_capture
from ciciomt_evidence.raw_candidate import RawEditPolicy, verify_changed_pcap
from ciciomt_evidence.registered_candidate import verify_registered_candidate
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.packet_schema import CICIOMT2024_FIELDS
from core.dual_representation import encode_normalized32
from evaluator.engine import score_registered_raw_diagnostic
from models.wrapper import PyTorchModelWrapper
from fixtures.ciciomt2024.fixtures import pcap, udp
from test_ciciomt2024_curated_source import dataset_for, miniature

pytestmark = pytest.mark.held_workstream


def bound_test_source(dataset):
    index = next(int(i) for i in dataset.partition_indices['test'] if int(i) != 0)
    selected = dataset.raw_traffic.select([index])
    physical, _ = dataset.raw_arrays()
    return selected.bind_reference(
        physical[index:index + 1], dataset.valid_mask[index:index + 1],
        [dataset.sample_ids[index]])[0]


def changed_registered_udp(tmp_path, selected):
    original = selected_capture(selected, scratch_dir=tmp_path)
    row = selected.row
    last = original.observed.records[-1]
    appended = pcap([(last.canonical_us + 1_000_000,
                      udp(ident=77, sport=1000 + row, payload=b'new-candidate'))])
    raw = original.raw + appended[24:]
    path = tmp_path / 'changed.pcap'
    path.write_bytes(raw)
    return path, capture.digest(raw), RawEditPolicy('diagnostic-append', 17, 'append', 1, 1500)


@pytest.mark.parametrize('flatten', [False, True])
def test_registered_test_byte_to_target_normalized_diagnostic(miniature, tmp_path, flatten):
    with dataset_for(miniature, flatten=flatten) as dataset:
        selected = bound_test_source(dataset)
        path, digest, policy = changed_registered_udp(tmp_path, selected)
        verified = verify_registered_candidate(
            selected, path, digest, scratch_dir=tmp_path, policy=policy)
        assert verified.partition == 'test'
        assert verified.source_id == selected.sample_id
        assert verified.group_id == selected.group_id
        assert verified.evidence.changed_raw and verified.evidence.changed_visible
        assert verified.evidence.source_to_candidate == ((0, 0), (1, 1), (2, 2))
        assert len(verified.original_occurrences) == 3
        assert verified.clean_physical.shape == verified.candidate_physical.shape == (20, 6)
        assert verified.candidate_normalized.dtype == np.float32
        assert not verified.candidate_applicable[:4, 3:5].any()
        assert np.all(verified.candidate_physical[:4, 3:5] == -1)
        assert verified.candidate_occupied.sum() == 4
        assert not verified.candidate_physical.flags.writeable
        shape = (1, 120) if flatten else (1, 20, 6)
        assert verified.model_pair()[1].shape == shape
        torch.manual_seed(7)
        target = PyTorchModelWrapper(torch.nn.Sequential(
            torch.nn.Flatten(), torch.nn.Linear(120, 2)))
        stats = dataset.registered_normalization()
        gate = UniversalConstraintGatekeeper(
            normalization_mean=stats.mean, normalization_std=stats.std)
        outcome = score_registered_raw_diagnostic(
            target, gate, selected, path, digest,
            scratch_dir=tmp_path, policy=policy)
        assert outcome.qualification == 'MODEL_DIAGNOSTIC_ONLY_NO_METHOD_FEASIBILITY_OR_ASR'
        assert outcome.registered_source_id == selected.sample_id
        assert outcome.target_clean_inference_records == 1
        assert outcome.target_candidate_inference_records == 1
        assert outcome.changed_raw and outcome.changed_visible
        assert outcome.source_sha256 == verified.evidence.source_sha256
        assert outcome.candidate_sha256 == verified.evidence.candidate_sha256
        assert len(outcome.target_state_sha256) == 64
        assert outcome.clean_prediction in (0, 1)
        assert outcome.candidate_prediction in (0, 1)


def test_registered_train_source_cannot_score_as_test(miniature, tmp_path):
    with dataset_for(miniature) as dataset:
        row = next(int(i) for i in dataset.train_indices if int(i) != 0)
        original, _ = dataset.raw_arrays()
        selected = dataset.raw_traffic.select([row]).bind_reference(
            original[row:row + 1], dataset.valid_mask[row:row + 1],
            [dataset.sample_ids[row]])[0]
        path, digest, policy = changed_registered_udp(tmp_path, selected)
        with pytest.raises(capture.Hold, match='RAW_REGISTERED_PARTITION_MISMATCH'):
            verify_registered_candidate(selected, path, digest,
                                        scratch_dir=tmp_path, policy=policy)


def test_unbound_source_and_changed_bytes_fail_closed(miniature, tmp_path):
    with dataset_for(miniature) as dataset:
        selected = bound_test_source(dataset)
        path, digest, policy = changed_registered_udp(tmp_path, selected)
        with pytest.raises(capture.Hold, match='BOUND_REGISTERED_SOURCE_REQUIRED'):
            verify_registered_candidate(dataset.raw_traffic[selected.row], path, digest,
                                        scratch_dir=tmp_path, policy=policy)
        content = bytearray(path.read_bytes())
        content[-1] ^= 0x11
        path.write_bytes(content)
        with pytest.raises(capture.Hold, match='FILE_HASH_MISMATCH'):
            verify_registered_candidate(selected, path, digest, scratch_dir=tmp_path,
                                        policy=policy)


def test_candidate_applicability_distinct_from_feature_source_applicability(tmp_path):
    original = pcap([(0, udp()), (10000, udp(ident=3))])
    changed = original + pcap([(20000, udp(ident=4))])[24:]
    path = tmp_path / 'changed.pcap'
    path.write_bytes(changed)
    evidence = verify_changed_pcap(
        capture.parse(original, 'original', 'source'), path, capture.digest(changed),
        scratch_dir=tmp_path, policy=RawEditPolicy('diagnostic', 17, 'append', 1, 1500))
    mean = np.array([64, 500, .5, 0, 0, 64.], dtype=np.float64)
    std = np.array([128, 1000, 1, 1, 1, 20.], dtype=np.float64)
    gate = UniversalConstraintGatekeeper(normalization_mean=mean, normalization_std=std)
    clean = evidence.source_window.physical[None]
    candidate = evidence.window.physical[None]
    normalized = encode_normalized32(candidate, CICIOMT2024_FIELDS, mean, std)
    accepted = gate.validate(
        normalized, CICIOMT2024_FIELDS, authoritative_physical=candidate,
        original_physical=clean, valid_mask=evidence.window.occupied[None],
        candidate_applicable=evidence.window.applicable[None], is_problem_space=True)
    assert accepted.accepted.tolist() == [True]
    assert accepted.metadata['raw_candidate_applicability']
    with pytest.raises(ValueError, match='Source applicability'):
        gate.validate(normalized, CICIOMT2024_FIELDS,
                      authoritative_physical=candidate, original_physical=clean,
                      valid_mask=evidence.window.occupied[None],
                      source_applicable=evidence.source_window.applicable[None],
                      is_problem_space=True)
    with pytest.raises(ValueError, match='only'):
        gate.validate(normalized, CICIOMT2024_FIELDS,
                      authoritative_physical=candidate, original_physical=clean,
                      valid_mask=evidence.window.occupied[None],
                      candidate_applicable=evidence.window.applicable[None],
                      is_problem_space=False)
    with pytest.raises(RuntimeError, match='Physical/model encoding mismatch'):
        gate.validate(normalized + np.float32(0.01), CICIOMT2024_FIELDS,
                      authoritative_physical=candidate, original_physical=clean,
                      valid_mask=evidence.window.occupied[None],
                      candidate_applicable=evidence.window.applicable[None],
                      is_problem_space=True)


def test_nanosecond_tick_reordering_hidden_by_microsecond_quantization(tmp_path):
    # Classic-PCAP ns magic: two records reverse at a 1 ns boundary, despite
    # both decoding to the same canonical microsecond timestamp.
    raw = bytearray(pcap([(0, udp()), (0, udp(ident=3))]))
    raw[0:4] = bytes.fromhex('4d3cb2a1')
    struct.pack_into('<I', raw, 24 + 4, 400)
    second = 24 + 16 + len(udp())
    struct.pack_into('<I', raw, second + 4, 399)
    original = bytes(raw)
    appended = pcap([(1, udp(ident=5))])
    # Adapt the appended microsecond record header to nanosecond format.
    plus = bytearray(appended[24:]); struct.pack_into('<I', plus, 4, 1000)
    changed = original + plus
    path = tmp_path / 'changed.pcap'
    path.write_bytes(changed)
    with pytest.raises(capture.Hold, match='RAW_CHRONOLOGY_REORDERED'):
        verify_changed_pcap(
            capture.parse(original, 'ns', 'source'), path, capture.digest(changed),
            scratch_dir=tmp_path, policy=RawEditPolicy('diagnostic', 17, 'append', 1, 1500))
