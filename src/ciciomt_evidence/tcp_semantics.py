"""Independent physical checks for the two native TCP problem-space methods.

Mirage redistributes ACK-bounded sender payload. TANTRA changes only the timing
of sender records after its fixed history. Neither check consumes a generator's
intrinsic-feasibility mask or proposed feature representation.
"""

from collections import Counter
from dataclasses import dataclass
import struct

from . import capture
from .native_candidate import NativeMethodSpec
from .native_formats import checksum_valid, tcp_projection
from .raw_candidate import RawCandidateEvidence, RawEditPolicy


@dataclass(frozen=True)
class MirageLimits:
    min_payload: int = 1
    max_payload: int = 1460

    def __post_init__(self):
        if not (1 <= self.min_payload <= self.max_payload <= 65535):
            raise ValueError('MIRAGE_METHOD_LIMITS_INVALID')


@dataclass(frozen=True)
class TantraLimits:
    window_size: int = 50
    max_payload: int = 1460

    def __post_init__(self):
        if not (self.window_size == 50 and 1 <= self.max_payload <= 65535):
            raise ValueError('TANTRA_METHOD_LIMITS_INVALID')


def _tcp_rows(original: capture.Capture, endpoint: tuple[str, int], *, strict: bool):
    ledger = capture.reconstruct(original)
    capture.require(not ledger['issues'] and len(ledger['flows']) == 1,
                    'NATIVE_TCP_FLOW_CONTEXT_MISSING')
    rows, actual = tcp_projection(original, ledger, list(range(len(original.records))),
                                  endpoint, strict_pcap=strict)
    capture.require(actual == endpoint, 'NATIVE_TCP_FIRST_SENDER_MISMATCH')
    return rows


def _ack_blocks(rows: list[dict], limits: MirageLimits) -> tuple[tuple[int, ...], ...]:
    blocks = []
    active = []
    for i, packet in enumerate(rows):
        if packet['direction'] == 0:
            length = len(packet['payload'])
            capture.require(limits.min_payload <= length <= limits.max_payload
                            and not (set(packet['flags']) - {'A', 'P'}),
                            'MIRAGE_SENDER_PAYLOAD_OR_FLAGS')
            if active:
                preceding = rows[active[-1]]
                capture.require(packet['seq'] == (preceding['seq'] + len(preceding['payload'])) % 2**32,
                                'MIRAGE_TCP_GAP_OR_RETRANSMISSION')
            active.append(i)
        elif active:
            last = rows[active[-1]]
            capture.require('A' in packet['flags'] and not packet['payload']
                            and packet['ack'] == (last['seq'] + len(last['payload'])) % 2**32,
                            'MIRAGE_ACK_BLOCK_INCOMPLETE')
            blocks.append(tuple(active))
            active = []
    capture.require(bool(blocks) and not active, 'MIRAGE_NO_CLOSED_ACK_BLOCKS')
    return tuple(blocks)


def _rewrite_headers_unchanged(before: bytes, after: bytes) -> None:
    """Allow only the wire fields needed for a checksummed TCP resegmentation."""
    capture.require(before[12:14] == after[12:14] == b'\x08\x00',
                    'MIRAGE_ETHERNET_REQUIRED')
    old_ihl = (before[14] & 15) * 4
    new_ihl = (after[14] & 15) * 4
    capture.require(old_ihl == new_ihl and old_ihl >= 20,
                    'MIRAGE_HEADER_LENGTH_CHANGED')
    old_tcp = 14 + old_ihl
    new_tcp = 14 + new_ihl
    old_tcp_hlen = (before[old_tcp + 12] >> 4) * 4
    new_tcp_hlen = (after[new_tcp + 12] >> 4) * 4
    capture.require(old_tcp_hlen == new_tcp_hlen and old_tcp_hlen >= 20,
                    'MIRAGE_TCP_HEADER_LENGTH_CHANGED')
    # The IPv4 datagram length and IP checksum are necessary derived changes;
    # TCP sequence and TCP checksum are the only permitted TCP header changes.
    old_ip = bytearray(before[:old_tcp])
    new_ip = bytearray(after[:new_tcp])
    for offset in (16, 17, 24, 25):
        old_ip[offset] = new_ip[offset] = 0
    capture.require(old_ip == new_ip, 'MIRAGE_PROTECTED_IP_HEADER_CHANGED')
    old_head = bytearray(before[old_tcp:old_tcp + old_tcp_hlen])
    new_head = bytearray(after[new_tcp:new_tcp + new_tcp_hlen])
    for offset in (4, 5, 6, 7, 16, 17):
        old_head[offset] = new_head[offset] = 0
    capture.require(old_head == new_head, 'MIRAGE_PROTECTED_TCP_HEADER_CHANGED')


def check_mirage(clean: capture.Capture, changed: capture.Capture,
                 evidence: RawCandidateEvidence, limits: MirageLimits) -> dict:
    """Check every original slot and each ACK-bounded byte stream from PCAPs."""
    capture.require(evidence.method == 'mirage' and evidence.protocol == 6
                    and not evidence.inserted_slots
                    and len(clean.records) == len(changed.records)
                    and evidence.changed_raw, 'MIRAGE_COMMON_REWRITE_EVIDENCE_REQUIRED')
    before = _tcp_rows(clean, evidence.first_sender, strict=True)
    after = _tcp_rows(changed, evidence.first_sender, strict=True)
    blocks = _ack_blocks(before, limits)
    capture.require(_ack_blocks(after, limits) == blocks,
                    'MIRAGE_ACK_BLOCK_STRUCTURE_CHANGED')
    # Completed blocks outside the visible 20 packets may still be physically
    # valid. The independent decoder, not a support filter, records model no-ops.
    editable = {i for block in blocks if len(block) >= 2 for i in block}
    changed_slots = set(evidence.edited_slots) | set(evidence.retimed_slots)
    capture.require(bool(changed_slots) and changed_slots <= editable,
                    'MIRAGE_EDIT_OUTSIDE_ELIGIBLE_ACK_BLOCK')
    for i, (src, dst) in enumerate(zip(clean.records, changed.records, strict=True)):
        if i not in changed_slots:
            capture.require(src.immutable() == dst.immutable() and src.ticks == dst.ticks,
                            'MIRAGE_UNEDITED_RECORD_CHANGED')
            continue
        capture.require(before[i]['direction'] == after[i]['direction'] == 0,
                        'MIRAGE_PROTECTED_DIRECTION_CHANGED')
        capture.require(all(before[i][key] == after[i][key]
                            for key in ('direction', 'ack', 'flags')),
                        'MIRAGE_TCP_METADATA_CHANGED')
        _rewrite_headers_unchanged(src.frame, dst.frame)
    for block in blocks:
        capture.require(b''.join(before[i]['payload'] for i in block)
                        == b''.join(after[i]['payload'] for i in block),
                        'MIRAGE_TCP_STREAM_CHANGED')
        first, last = block[0], block[-1]
        capture.require(before[first]['payload'] == after[first]['payload']
                        and before[first]['seq'] == after[first]['seq']
                        and clean.records[first].ticks == changed.records[first].ticks
                        and clean.records[last].ticks == changed.records[last].ticks,
                        'MIRAGE_BLOCK_ANCHOR_CHANGED')
        for previous, current in zip(block, block[1:]):
            capture.require(after[current]['seq'] ==
                            (after[previous]['seq'] + len(after[previous]['payload'])) % 2**32,
                            'MIRAGE_RESEGMENTED_SEQUENCE_GAP')
    return dict(method='mirage', ack_blocks=len(blocks), edited_packets=len(evidence.edited_slots),
                retimed_packets=len(evidence.retimed_slots), retained_packet_count=len(before),
                original_sender_first=True, byte_stream_conserved=True,
                native_profile='offline_ipv4_tcp_ack_block_redistribution')


def _tcp_complete(original: capture.Capture, max_payload: int) -> None:
    for rec in original.records:
        frame = rec.frame
        capture.require(rec.caplen == rec.origlen and len(frame) >= 54
                        and frame[12:14] == b'\x08\x00' and frame[14] >> 4 == 4,
                        'TANTRA_TCP_CAPTURE_INCOMPLETE')
        ihl = (frame[14] & 15) * 4
        total = struct.unpack_from('!H', frame, 16)[0]
        fragmentation = struct.unpack_from('!H', frame, 20)[0]
        tcp_start = 14 + ihl
        capture.require(not fragmentation & 0x3fff and 20 <= ihl <= 60
                        and tcp_start + 20 <= 14 + total <= len(frame),
                        'TANTRA_TCP_IPV4_FRAGMENT_OR_TRUNCATION')
        header_length = (frame[tcp_start + 12] >> 4) * 4
        capture.require(20 <= header_length <= 14 + total - tcp_start
                        and total - ihl - header_length <= max_payload,
                        'TANTRA_TCP_HEADER_OR_PAYLOAD_UNSUPPORTED')


def check_tantra(clean: capture.Capture, changed: capture.Capture,
                 evidence: RawCandidateEvidence, limits: TantraLimits) -> dict:
    """Timestamps alone may move; protected responses and history stay frozen."""
    capture.require(evidence.method == 'tantra' and evidence.protocol == 6
                    and evidence.changed_raw and not evidence.edited_slots
                    and not evidence.inserted_slots and evidence.retimed_slots,
                    'TANTRA_COMMON_DELAY_EVIDENCE_REQUIRED')
    _tcp_complete(clean, limits.max_payload)
    before = _tcp_rows(clean, evidence.first_sender, strict=False)
    after = _tcp_rows(changed, evidence.first_sender, strict=False)
    capture.require(len(before) > limits.window_size, 'TANTRA_INSUFFICIENT_HISTORY')
    for i, (old, new) in enumerate(zip(before, after, strict=True)):
        capture.require(old['direction'] == new['direction']
                        and all(old[key] == new[key] for key in ('payload', 'seq', 'ack', 'flags')),
                        'TANTRA_TCP_MAPPING_CHANGED')
        if i < limits.window_size or old['direction'] == 1:
            capture.require(clean.records[i].ticks == changed.records[i].ticks,
                            'TANTRA_HISTORY_OR_RESPONSE_CHANGED')
        capture.require(clean.records[i].immutable() == changed.records[i].immutable(),
                        'TANTRA_FRAME_BYTES_CHANGED')
    return dict(method='tantra', history_packets=limits.window_size,
                retimed_packets=len(evidence.retimed_slots), retained_packet_count=len(before),
                first_sender_assumption=True, native_profile='offline_tcp_sender_delay_only')


def mirage_method(limits: MirageLimits = MirageLimits()) -> NativeMethodSpec:
    return NativeMethodSpec(RawEditPolicy('mirage', 6, 'rewrite'),
                            lambda source, candidate, evidence: check_mirage(
                                source, candidate, evidence, limits))


def tantra_method(limits: TantraLimits = TantraLimits()) -> NativeMethodSpec:
    return NativeMethodSpec(RawEditPolicy('tantra', 6, 'delay', fixed_prefix=limits.window_size),
                            lambda source, candidate, evidence: check_tantra(
                                source, candidate, evidence, limits))


def mirage_clean_profile_diagnostics(clean: capture.Capture) -> dict:
    """Explain strict Mirage rejection without weakening the native TCP grammar.

    This is an inspection of recorded source bytes, not a second TCP decoder or
    an acceptance decision. The independent clean preflight remains authoritative.
    """
    reasons = Counter()
    for record in clean.records:
        frame = record.frame
        if len(frame) < 14 or frame[12:14] != b'\x08\x00':
            reasons['non_ethernet_ipv4'] += 1
            continue
        if len(frame) < 34 or frame[14] >> 4 != 4:
            reasons['ipv4_header_incomplete'] += 1
            continue
        ihl = (frame[14] & 15) * 4
        if not (20 <= ihl <= 60 and len(frame) >= 14 + ihl):
            reasons['ipv4_header_incomplete'] += 1
            continue
        total = struct.unpack_from('!H', frame, 16)[0]
        if total < ihl or total + 14 > len(frame):
            reasons['ipv4_total_length_invalid'] += 1
            continue
        # Classify the IP protocol before imposing TCP-specific minimum sizes.
        # A valid short UDP frame is unsupported by Mirage, not malformed IPv4.
        if frame[23] != 6:
            reasons['non_tcp_protocol'] += 1
            continue
        if struct.unpack_from('!H', frame, 20)[0] & 0x3fff:
            reasons['ipv4_fragment'] += 1
            continue
        if total < ihl + 20:
            reasons['tcp_header_incomplete'] += 1
            continue
        if len(frame) != 14 + total:
            reasons['captured_ipv4_trailer'] += 1
        if not checksum_valid(frame[14:14 + ihl]):
            reasons['ipv4_checksum_invalid'] += 1
        start = 14 + ihl
        tcp_len = total - ihl
        header_length = (frame[start + 12] >> 4) * 4
        if not 20 <= header_length <= tcp_len:
            reasons['tcp_header_incomplete'] += 1
            continue
        if (frame[start + 13] & ~24) or (frame[start + 12] & 1):
            reasons['flags_outside_ack_psh'] += 1
        if frame[start:start + 2] == b'\x00\x00' or frame[start + 2:start + 4] == b'\x00\x00':
            reasons['zero_tcp_port'] += 1
        pseudo = frame[26:34] + struct.pack('!BBH', 0, 6, tcp_len)
        if not checksum_valid(pseudo + frame[start:14 + total]):
            reasons['tcp_checksum_invalid'] += 1
    return {'records': len(clean.records), 'strict_profile_violations': dict(sorted(reasons.items()))}
