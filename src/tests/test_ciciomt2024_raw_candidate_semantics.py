"""Model-free raw-PCAP evidence tests with real, independently reopened bytes."""

import struct

import numpy as np
import pytest

from ciciomt_evidence import capture
from ciciomt_evidence.clean_input import selected_capture
from ciciomt_evidence.frozen import frozen
from ciciomt_evidence.raw_candidate import RawEditPolicy, verify_changed_pcap
from core.dual_representation import encode_normalized32
from fixtures.ciciomt2024 import fixtures as f
from test_ciciomt2024_curated_source import miniature, dataset_for

pytestmark = pytest.mark.held_workstream


def check(tmp_path, original, changed, policy, *, bytes_override=None, expected_hash=None):
    source_bytes = f.pcap(original)
    observed = capture.parse(source_bytes, 'fixture-source', 'source')
    candidate_bytes = f.pcap(changed) if bytes_override is None else bytes_override
    candidate_path = tmp_path / 'candidate.pcap'
    candidate_path.write_bytes(candidate_bytes)
    return verify_changed_pcap(
        observed, candidate_path,
        capture.digest(candidate_bytes) if expected_hash is None else expected_hash,
        scratch_dir=tmp_path,
        policy=policy,
    )


def udp_rows(n=3):
    return [(i * 10000, f.udp(ident=10 + i, payload=bytes([i % 256]) * 5))
            for i in range(n)]


def test_append_changed_capture_independent_window_and_normalization(tmp_path):
    original = udp_rows(3)
    changed = original + [(30000, f.udp(ident=13, payload=b'new-data'))]
    result = check(tmp_path, original, changed,
                   RawEditPolicy('fixture-append', 17, 'append', 2, 256))
    assert result.changed_raw and result.changed_visible
    assert result.unchanged_slots == (0, 1, 2)
    assert result.source_to_candidate == ((0, 0), (1, 1), (2, 2))
    assert result.edited_slots == result.retimed_slots == ()
    assert result.inserted_slots == (3,)
    assert result.descendant_origins == (0, 1, 2, 3)
    assert result.first_sender == (f.A, 1234)
    assert result.window.physical.dtype == np.float64
    assert result.window.physical.shape == (20, 6)
    assert result.window.occupied.tolist() == [True] * 4 + [False] * 16
    assert not result.window.applicable[:4, 3:5].any()
    assert np.all(result.window.physical[:4, 3:5] == -1)
    assert np.all(result.window.physical[4:] == np.array([0, 0, -1, -1, -1, 0]))
    assert result.window.physical[3, 0] == len(changed[3][1]) - 14
    assert result.window.physical[3, 1] == 10.0
    mean = np.array([64, 2500, 0.25, 5000, 5, 64], dtype=np.float64)
    std = np.array([128, 5000, 0.5, 16000, 8, 12], dtype=np.float64)
    encoded = encode_normalized32(result.window.physical[None], frozen.FIELDS, mean, std)
    assert encoded.dtype == np.float32
    assert np.array_equal(encoded, frozen.encode_for_checkpoint(result.window, mean=mean, std=std))


def test_append_after_visible_window_counts_raw_change_not_model_change(tmp_path):
    original = udp_rows(25)
    changed = original + [(250000, f.udp(ident=35, payload=b'last'))]
    result = check(tmp_path, original, changed,
                   RawEditPolicy('fixture-append', 17, 'append', 2, 256))
    assert result.changed_raw and not result.changed_visible
    assert result.original_count == 25 and result.candidate_count == 26
    assert result.window.discarded_after_20 == 6


def test_append_after_stored_100_preserves_suffix_lineage(tmp_path):
    original = udp_rows(105)
    changed = original + [(1050000, f.udp(ident=115, payload=b'last'))]
    result = check(tmp_path, original, changed,
                   RawEditPolicy('fixture-append', 17, 'append', 1, 256))
    assert result.descendant_origins == tuple(range(106))
    assert result.window.discarded_after_20 == 80
    assert result.window.beyond_100 == 6
    assert not result.changed_visible


def test_first_sender_protected_packet_and_nontcp_sentinels(tmp_path):
    original = [(0, f.udp(src=f.B, dst=f.A, sport=80, dport=1234)),
                (10000, f.udp(src=f.A, dst=f.B, sport=1234, dport=80))]
    changed = original + [(20000, f.udp(src=f.B, dst=f.A, sport=80, dport=1234,
                                         ident=11))]
    result = check(tmp_path, original, changed,
                   RawEditPolicy('fixture-reverse', 17, 'append', 1, 256))
    assert result.first_sender == (f.B, 80)
    assert result.window.physical[:3, 2].tolist() == [0, 1, 0]
    assert np.all(result.window.physical[:3, 3:5] == -1)


def test_timing_only_tcp_preserves_frames_and_real_zero_window(tmp_path):
    original = [(0, f.tcp(b'ab', seq=100, flags=511, win=0)),
                (300000, f.tcp(b'', src=f.B, dst=f.A, sport=80, dport=1234,
                               seq=0, ack=102, flags=16, win=0)),
                (400000, f.tcp(b'cd', seq=102, flags=24, win=0))]
    changed = [(100000, original[0][1]), original[1], (500000, original[2][1])]
    result = check(tmp_path, original, changed,
                   RawEditPolicy('fixture-delay', 6, 'delay'))
    assert result.changed_raw and result.changed_visible
    assert result.edited_slots == () and result.retimed_slots == (0, 2)
    assert result.unchanged_slots == (1,)
    assert result.window.applicable[0, 3] and result.window.applicable[0, 4]
    assert result.window.physical[0, 3] == 0
    assert result.window.physical[0, 4] == 511
    assert result.window.physical[1, 2] == 1
    assert result.window.physical[1, 1] == 200.0
    assert result.window.physical[2, 1] == 200.0


@pytest.mark.parametrize('bad,reason', [
    ('protected', 'RAW_PROTECTED_OR_PREFIX_CHANGED'),
    ('frame', 'RAW_DELAY_BYTES_OR_ADVANCE'),
    ('advance', 'RAW_DELAY_BYTES_OR_ADVANCE'),
    ('prefix', 'RAW_PROTECTED_OR_PREFIX_CHANGED'),
    ('response_cross', 'RAW_CHRONOLOGY_REORDERED'),
    ('delay_carry', 'RAW_DELAY_CARRY_REVERSED'),
])
def test_negative_delay_controls(tmp_path, bad, reason):
    original = [(0, f.tcp(seq=100)), (100000, f.tcp(seq=102)),
                (300000, f.tcp(b'', src=f.B, dst=f.A, sport=80,
                               dport=1234, flags=16, ack=104))]
    changed = list(original)
    policy = RawEditPolicy('fixture-delay', 6, 'delay')
    if bad == 'protected':
        changed[2] = (350000, original[2][1])
    elif bad == 'frame':
        changed[0] = (0, f.tcp(seq=100, payload=b'forged'))
    elif bad == 'advance':
        # Advance within the valid unsigned PCAP timestamp domain.
        original[0] = (50000, original[0][1])
        changed[0] = (0, original[0][1])
    elif bad == 'prefix':
        policy = RawEditPolicy('fixture-delay', 6, 'delay', fixed_prefix=1)
        changed[0] = (10000, original[0][1])
    elif bad == 'response_cross':
        changed[1] = (400000, original[1][1])
    elif bad == 'delay_carry':
        changed[0] = (50000, original[0][1])
        changed[1] = (125000, original[1][1])
    with pytest.raises(capture.Hold, match=reason):
        check(tmp_path, original, changed, policy)


@pytest.mark.parametrize('bad,reason', [
    ('protected_edit', 'RAW_PROTECTED_OR_PREFIX_CHANGED'),
    ('original_edit', 'RAW_APPEND_ORIGINAL_CHANGED'),
    ('insert_receiver', 'RAW_INSERTED_PACKET_NOT_FIRST_SENDER'),
    ('insert_different_flow', 'RAW_DESCENDANT_AMBIGUOUS_OR_CONTEXT_MISSING'),
    ('bad_ip_checksum', 'CHANGED_WIRE_IP_CHECKSUM'),
    ('bad_udp_checksum', 'CHANGED_WIRE_UDP_CHECKSUM'),
    ('idle_split', 'RAW_DESCENDANT_AMBIGUOUS_OR_CONTEXT_MISSING'),
    ('count_budget', 'RAW_INSERTION_COUNT'),
    ('byte_budget', 'RAW_INSERTION_BYTE_BUDGET'),
])
def test_negative_append_controls(tmp_path, bad, reason):
    original = udp_rows(3)
    added = f.udp(ident=13, payload=b'abc')
    changed = original + [(30000, added)]
    policy = RawEditPolicy('fixture-append', 17, 'append', 1, 256)
    if bad == 'protected_edit':
        # Receiver-to-sender packet is protected even when its numeric DIR changes.
        original[1] = (10000, f.udp(src=f.B, dst=f.A, sport=80, dport=1234))
        changed[1] = (10000, f.udp(src=f.B, dst=f.A, sport=80, dport=1234, payload=b'forged'))
    elif bad == 'original_edit':
        changed[1] = (10000, f.udp(ident=11, payload=b'changed'))
    elif bad == 'insert_receiver':
        changed[-1] = (30000, f.udp(src=f.B, dst=f.A, sport=80, dport=1234))
    elif bad == 'insert_different_flow':
        changed[-1] = (30000, f.udp(src=f.C, dst=f.D))
    elif bad == 'bad_ip_checksum':
        b = bytearray(added)
        b[24] ^= 0x01
        changed[-1] = (30000, bytes(b))
    elif bad == 'bad_udp_checksum':
        b = bytearray(added)
        b[-1] ^= 0x01
        changed[-1] = (30000, bytes(b))
    elif bad == 'idle_split':
        changed[-1] = (70_000_000, added)
    elif bad == 'count_budget':
        changed.append((40000, f.udp(ident=14)))
    elif bad == 'byte_budget':
        policy = RawEditPolicy('fixture-append', 17, 'append', 1, 20)
    with pytest.raises(capture.Hold, match=reason):
        check(tmp_path, original, changed, policy)


def test_hash_and_scratch_authority(tmp_path):
    original = udp_rows(2)
    policy = RawEditPolicy('fixture-append', 17, 'append', 1, 256)
    with pytest.raises(capture.Hold, match='FILE_HASH_MISMATCH'):
        check(tmp_path, original, original, policy, expected_hash='0' * 64)
    source = capture.parse(f.pcap(original), 'source', 'source')
    outside = tmp_path.parent / 'not-scratch.pcap'
    outside.write_bytes(f.pcap(original))
    with pytest.raises(capture.Hold, match='CANDIDATE_OUTSIDE_SCRATCH'):
        verify_changed_pcap(source, outside, capture.digest(outside.read_bytes()),
                            scratch_dir=tmp_path, policy=policy)
    with pytest.raises(capture.Hold, match='SCRATCH_INSIDE_REGISTERED_COLLECTION'):
        verify_changed_pcap(source, tmp_path / 'candidate.pcap', '0' * 64,
                            scratch_dir=tmp_path, registered_roots=(tmp_path.parent,), policy=policy)


def test_rewrite_requires_independent_method_semantics(tmp_path):
    original = [(0, f.tcp(b'ab', seq=100)),
                (100000, f.tcp(b'cd', seq=102))]
    changed = [(0, f.tcp(b'xy', seq=100)), original[1]]
    with pytest.raises(capture.Hold, match='RAW_REWRITE_NEEDS_METHOD_SEMANTICS'):
        check(tmp_path, original, changed, RawEditPolicy('fixture-rewrite', 6, 'rewrite'))


def test_corrupt_candidate_record_geometry_rejected(tmp_path):
    original = udp_rows(2)
    raw = bytearray(f.pcap(original))
    struct.pack_into('<I', raw, 24 + 8, 123456)
    with pytest.raises(capture.Hold, match='INVALID_RECORD_GEOMETRY'):
        check(tmp_path, original, original, RawEditPolicy('fixture-append', 17, 'append', 1, 256),
              bytes_override=bytes(raw))


def test_registered_like_selected_occurrences_remain_immutable(miniature, tmp_path):
    # The miniature uses the production registered source/index/split interfaces,
    # including two curated shard origins for a single 105-packet flow.

    with dataset_for(miniature) as dataset:
        flow = dataset.raw_traffic[0]
        clean = selected_capture(flow, scratch_dir=tmp_path)
        assert len(clean.occurrences) == 105
        assert [o['shard'] for o in clean.occurrences] == [0] * 60 + [1] * 45
        original_sha = capture.digest(clean.raw)
        final = clean.observed.records[-1]
        tick = final.ticks + 1
        sec, fraction = divmod(tick, clean.observed.resolution)
        frame = f.udp(sport=1000, ident=200, payload=b'new')
        suffix = struct.pack(clean.observed.endian + 'IIII',
                             sec, fraction, len(frame), len(frame)) + frame
        raw = clean.raw + suffix
        candidate_path = tmp_path / 'registered-selected-candidate.pcap'
        candidate_path.write_bytes(raw)
        result = verify_changed_pcap(
            clean.observed, candidate_path, capture.digest(raw),
            scratch_dir=tmp_path,
            registered_roots=(miniature[0],),
            policy=RawEditPolicy('fixture-registered-append', 17, 'append', 1, 256),
        )
        assert result.source_sha256 == original_sha
        assert result.original_count == 105 and result.candidate_count == 106
        assert result.inserted_slots == (105,)
        assert not result.changed_visible
        assert capture.digest(clean.raw) == original_sha


def test_unchanged_pcap_is_raw_noop(tmp_path):
    original = udp_rows(3)
    result = check(tmp_path, original, original,
                   RawEditPolicy('fixture-append', 17, 'append', 1, 256))
    assert not result.changed_raw and not result.changed_visible
    assert result.inserted_slots == result.edited_slots == result.retimed_slots == ()
    assert result.original_count == result.candidate_count == 3


def test_new_first_sender_cannot_be_chosen_by_candidate_clock(tmp_path):
    original = [(0, f.tcp(b'ab', seq=100)),
                (100000, f.tcp(b'', src=f.B, dst=f.A, sport=80,
                               dport=1234, flags=16, ack=102))]
    changed = [(200000, original[0][1]), original[1]]
    with pytest.raises(capture.Hold, match='RAW_PROTOCOL_KEY_OR_FIRST_SENDER_CHANGED|RAW_CHRONOLOGY_REORDERED'):
        check(tmp_path, original, changed,
              RawEditPolicy('fixture-delay', 6, 'delay'))
