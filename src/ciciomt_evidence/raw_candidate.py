"""Independent, model-free verification of a changed classic-PCAP flow.

The caller supplies a registered clean Capture and a scratch artifact hash. A
native attack supplies neither lineage nor canonical features to this module.
A passing result establishes bounded byte/flow evidence, not attack-method
feasibility, historical endpoint ownership, or permission to score a model.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Literal

import numpy as np

from . import byte_auditor, capture
from .frozen import frozen
from .native_formats import checksum_valid


@dataclass(frozen=True)
class RawEditPolicy:
    """Framework-declared packet operation; never read this from AttackResult.

    append: original records are preserved; extra packets occupy a raw suffix.
    delay: only original first-sender record timestamps may move forward.
    rewrite: byte changes require an additional independent method verifier.
    """

    method: str
    protocol: int
    operation: Literal['append', 'delay', 'rewrite']
    max_new_packets: int = 0
    max_new_ip_bytes: int = 0
    fixed_prefix: int = 0

    def __post_init__(self):
        if (not self.method or self.operation not in ('append', 'delay', 'rewrite')
                or type(self.protocol) is not int or not 0 <= self.protocol <= 255
                or any(type(v) is not int or v < 0 for v in
                       (self.max_new_packets, self.max_new_ip_bytes, self.fixed_prefix))):
            raise ValueError('RAW_POLICY_INVALID')
        if self.operation != 'append' and (self.max_new_packets or self.max_new_ip_bytes):
            raise ValueError('RAW_POLICY_INSERTION_NOT_ALLOWED')


@dataclass(frozen=True)
class RawCandidateEvidence:
    """Untrusted generator data is intentionally absent from this result."""

    source_sha256: str
    candidate_sha256: str
    source_namespace: str
    source_bytes: int
    candidate_bytes: int
    method: str
    protocol: int
    first_sender: tuple[str, int]
    original_count: int
    candidate_count: int
    source_to_candidate: tuple[tuple[int, int], ...]
    unchanged_slots: tuple[int, ...]
    edited_slots: tuple[int, ...]
    retimed_slots: tuple[int, ...]
    inserted_slots: tuple[int, ...]
    descendant_origins: tuple[int, ...]
    window: frozen.ModelWindow
    source_window: frozen.ModelWindow
    changed_raw: bool
    changed_visible: bool
    qualification: str = 'BOUNDED_RAW_EVIDENCE_ONLY_NOT_SCORED'


def _wire_consistent(frame: bytes, protocol: int) -> None:
    """Verify newly constructed IPv4/TCP or IPv4/UDP bytes, not a second feature decoder.

    Original captured packets may have checksum offload artifacts. Never repair
    or reject a registered original solely because an untouched checksum is bad.
    Every generated or modified wire packet, however, must check out.
    """
    capture.require(len(frame) >= 34 and frame[12:14] == b'\x08\x00',
                    'CHANGED_WIRE_IPV4_ETHERNET_REQUIRED')
    offset = 14
    ihl = (frame[offset] & 15) * 4
    capture.require(frame[offset] >> 4 == 4 and 20 <= ihl <= len(frame) - offset,
                    'CHANGED_WIRE_IP_HEADER')
    total = struct.unpack_from('!H', frame, offset + 2)[0]
    capture.require(ihl <= total <= len(frame) - offset and
                    not (struct.unpack_from('!H', frame, offset + 6)[0] & 0x3fff) and
                    frame[offset + 9] == protocol,
                    'CHANGED_WIRE_IP_LENGTH_OR_FRAGMENT')
    ip_header = frame[offset:offset + ihl]
    capture.require(checksum_valid(ip_header), 'CHANGED_WIRE_IP_CHECKSUM')
    transport = frame[offset + ihl:offset + total]
    pseudo = frame[offset + 12:offset + 20] + struct.pack('!BBH', 0, protocol, len(transport))
    if protocol == 17:
        capture.require(len(transport) >= 8 and
                        struct.unpack_from('!H', transport, 4)[0] == len(transport),
                        'CHANGED_WIRE_UDP_LENGTH')
        # Zero is permitted for IPv4/UDP, but a present checksum must be valid.
        checksum = struct.unpack_from('!H', transport, 6)[0]
        capture.require(checksum == 0 or checksum_valid(pseudo + transport),
                        'CHANGED_WIRE_UDP_CHECKSUM')
    elif protocol == 6:
        capture.require(len(transport) >= 20 and
                        20 <= (transport[12] >> 4) * 4 <= len(transport),
                        'CHANGED_WIRE_TCP_LENGTH')
        capture.require(checksum_valid(pseudo + transport), 'CHANGED_WIRE_TCP_CHECKSUM')
    else:
        raise capture.Hold('CHANGED_WIRE_PROTOCOL_UNSUPPORTED')


def _ledger(observed: capture.Capture, scratch: Path) -> tuple[dict, frozen.FlowRow]:
    ledger = capture.reconstruct(observed)
    capture.require(not ledger['issues'] and
                    all(not e['qualifiers'] for e in ledger['entries']),
                    'RAW_CAPTURE_DECODE_OR_CLOCK_QUALIFIER')
    byte_auditor.audit_ledger(json.loads(json.dumps(ledger)))
    capture.compare_frozen(observed, ledger, scratch_dir=str(scratch))
    capture.require(len(ledger['flows']) == 1 and
                    ledger['flows'][0]['observed'] == len(observed.records),
                    'RAW_DESCENDANT_AMBIGUOUS_OR_CONTEXT_MISSING')
    frames = (frozen.Frame(r.canonical_us, r.ordinal, r.frame)
              for r in observed.records)
    rows = list(frozen.extract_rows(frames, chunk_packets=257,
                                    scratch_dir=str(scratch)))
    capture.require(len(rows) == 1 and rows[0].observed_count == len(observed.records),
                    'RAW_FROZEN_DESCENDANT_MISMATCH')
    return ledger, rows[0]


def _visible_changed(source: frozen.ModelWindow, candidate: frozen.ModelWindow) -> bool:
    return (not np.array_equal(source.physical.view(np.uint64),
                               candidate.physical.view(np.uint64))
            or not np.array_equal(source.occupied, candidate.occupied)
            or not np.array_equal(source.applicable, candidate.applicable))


def verify_changed_pcap(
    source: capture.Capture,
    candidate_path: str | Path,
    expected_sha256: str,
    *,
    scratch_dir: str | Path,
    policy: RawEditPolicy,
    registered_roots: tuple[str | Path, ...] = (),
    method_checker_pending: bool = False,
) -> RawCandidateEvidence:
    """Reopen candidate bytes and independently derive a same-flow canonical window.

    Only source/candidate raw bytes establish record correspondence; ordinal
    mapping is supported for append, delay and rewrite. Packet deletion,
    insertion before originals, merges and multiple descendants fail closed.
    The higher-level evaluator must independently check method-specific budgets
    and semantics before converting this evidence into a scored attack attempt.
    """
    capture.require(isinstance(source, capture.Capture) and source.role == 'source'
                    and source.records and isinstance(policy, RawEditPolicy),
                    'RAW_SOURCE_OR_POLICY_REQUIRED')
    scratch = capture.external_scratch(scratch_dir, registered_roots=registered_roots)
    path = Path(candidate_path)
    capture.require(path.is_absolute() and path.resolve().is_relative_to(scratch),
                    'CANDIDATE_OUTSIDE_SCRATCH')
    candidate = capture.read_authorized(path, expected_sha256,
                                        source.namespace + '/candidate', 'candidate')
    capture.require(source.header == candidate.header and candidate.records,
                    'RAW_HEADER_OR_EMPTY_CANDIDATE')
    original, source_row = _ledger(source, scratch)
    observed, candidate_row = _ledger(candidate, scratch)
    source_flow, candidate_flow = original['flows'][0], observed['flows'][0]
    capture.require(source_flow['key'] == candidate_flow['key'] and
                    source_flow['anchor'] == candidate_flow['anchor'] and
                    source_flow['key'][2] == policy.protocol,
                    'RAW_PROTOCOL_KEY_OR_FIRST_SENDER_CHANGED')
    first_sender = tuple(source_flow['anchor'])
    old_count, new_count = len(source.records), len(candidate.records)
    if policy.operation == 'append':
        capture.require(old_count <= new_count <= old_count + policy.max_new_packets,
                        'RAW_INSERTION_COUNT')
    else:
        capture.require(old_count == new_count, 'RAW_ORIGINAL_COUNT_CHANGED')

    edited, retimed = [], []
    for i, original_record in enumerate(source.records):
        new_record = candidate.records[i]
        old_decoded = original['entries'][i]['decoded']
        new_decoded = observed['entries'][i]['decoded']
        capture.require((old_decoded['src'], old_decoded['dst'],
                         old_decoded['sport'], old_decoded['dport'], old_decoded['proto']) ==
                        (new_decoded['src'], new_decoded['dst'],
                         new_decoded['sport'], new_decoded['dport'], new_decoded['proto']),
                        'RAW_LINKED_ENDPOINT_CHANGED')
        is_sender = (old_decoded['src'], old_decoded['sport']) == first_sender
        frame_changed = original_record.immutable() != new_record.immutable()
        time_changed = original_record.ticks != new_record.ticks
        if frame_changed or time_changed:
            capture.require(is_sender and i >= policy.fixed_prefix,
                            'RAW_PROTECTED_OR_PREFIX_CHANGED')
        if policy.operation == 'append':
            capture.require(not frame_changed and not time_changed,
                            'RAW_APPEND_ORIGINAL_CHANGED')
        if policy.operation == 'delay':
            capture.require(not frame_changed and
                            new_record.ticks >= original_record.ticks,
                            'RAW_DELAY_BYTES_OR_ADVANCE')
        if policy.operation == 'rewrite' and frame_changed:
            _wire_consistent(new_record.frame, policy.protocol)
        if frame_changed:
            edited.append(i)
        if time_changed:
            retimed.append(i)

    new_slots = tuple(range(old_count, new_count))
    inserted_bytes = 0
    for i in new_slots:
        decoded = observed['entries'][i]['decoded']
        capture.require((decoded['src'], decoded['sport']) == first_sender,
                        'RAW_INSERTED_PACKET_NOT_FIRST_SENDER')
        _wire_consistent(candidate.records[i].frame, policy.protocol)
        inserted_bytes += len(candidate.records[i].frame) - 14
    capture.require(inserted_bytes <= policy.max_new_ip_bytes,
                    'RAW_INSERTION_BYTE_BUDGET')

    # A nanosecond record can move backward within one rounded microsecond.
    # Compare exact header ticks before relying on the decoder's microsecond order.
    capture.require(all(a.ticks <= b.ticks for a, b in zip(source.records, source.records[1:]))
                    and all(a.ticks <= b.ticks for a, b in zip(candidate.records, candidate.records[1:]))
                    and original['order'] == list(range(old_count))
                    and observed['order'] == list(range(new_count)),
                    'RAW_CHRONOLOGY_REORDERED')
    if policy.operation == 'delay':
        next_protected = None
        carry = 0
        for i in reversed(range(old_count)):
            before = source.records[i]
            after = candidate.records[i]
            d = original['entries'][i]['decoded']
            if (d['src'], d['sport']) != first_sender:
                next_protected = before.ticks
            elif next_protected is not None:
                capture.require(after.ticks <= next_protected,
                                'RAW_DELAY_CROSSES_PROTECTED_RESPONSE')
        for i in range(old_count):
            d = original['entries'][i]['decoded']
            before = source.records[i]
            after = candidate.records[i]
            if (d['src'], d['sport']) != first_sender:
                carry = 0
            else:
                delay = after.ticks - before.ticks
                capture.require(delay >= carry, 'RAW_DELAY_CARRY_REVERSED')
                carry = delay

    if policy.operation == 'rewrite' and (edited or retimed) and not method_checker_pending:
        # Rewritten TCP packets require an independently checked stream and ACK
        # history. A structural-only call must never qualify them for scoring.
        raise capture.Hold('RAW_REWRITE_NEEDS_METHOD_SEMANTICS')

    source_window = frozen.to_model_window(source_row, pad_values=capture.PAD)
    window = frozen.to_model_window(candidate_row, pad_values=capture.PAD)
    return RawCandidateEvidence(
        source_sha256=source.artifact,
        candidate_sha256=candidate.artifact,
        source_namespace=source.namespace,
        source_bytes=24 + sum(16 + r.caplen for r in source.records),
        candidate_bytes=24 + sum(16 + r.caplen for r in candidate.records),
        method=policy.method,
        protocol=policy.protocol,
        first_sender=first_sender,
        original_count=old_count,
        candidate_count=new_count,
        source_to_candidate=tuple((i, i) for i in range(old_count)),
        unchanged_slots=tuple(i for i in range(old_count) if i not in edited and i not in retimed),
        edited_slots=tuple(edited),
        retimed_slots=tuple(retimed),
        inserted_slots=new_slots,
        descendant_origins=tuple(candidate_flow['members']),
        window=window,
        source_window=source_window,
        changed_raw=source.artifact != candidate.artifact,
        changed_visible=_visible_changed(source_window, window),
    )
