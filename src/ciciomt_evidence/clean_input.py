"""Bounded, read-only preparation of registered clean capture representations.

A flow slice preserves occurrence provenance but is not complete context or an
attack authorization. Nothing here edits a record or calls a generator.
"""
from collections import Counter
from dataclasses import dataclass
from ipaddress import IPv4Address
import json
from typing import Any

from attacks.problem_space.deepred import CaptureRecord, PcapFlow, _measure
from attacks.problem_space.mirage import _pcap_tcp_packets, _parse_blocks
from attacks.problem_space.tantra import _read_flow
from . import capture, byte_auditor
from .native_formats import (
    ack_blocks, ethernet_ipv4_trailing_bytes, mapping_snapshot, tcp_projection,
)


@dataclass(frozen=True)
class CleanCapture:
    raw: bytes
    observed: capture.Capture
    ledger: dict
    occurrences: tuple[dict, ...]


@dataclass(frozen=True)
class CleanRepresentation:
    """Clean format compatibility only; not a runnable evaluation request."""
    method: str
    native: Any
    evidence: dict


def selected_capture(flow, *, scratch_dir=None) -> CleanCapture:
    """Keep every occurrence, including suffixes, under the existing audit caps."""
    collection, metadata = flow._metadata()
    scratch = capture.external_scratch(scratch_dir, registered_roots=(collection.prod,))
    capture.require(metadata['observed_count'] <= capture.MAX_PACKETS and
                    24 + metadata['record_bytes'] <= capture.MAX_BYTES,
                    'SELECTED_CAPTURE_LIMIT')
    parts, occurrences, seen = [], [], set()
    size = 24
    for slot, record in enumerate(flow.iter_records()):
        src, ordinal, offset, timestamp, header, record_header, frame = record
        identity = (collection.shards[src]['source_sha256'], ordinal, offset)
        capture.require(identity[:2] not in seen, 'DUPLICATE_ORIGINAL_OCCURRENCE')
        seen.add(identity[:2])
        if not parts:
            parts.append(header)
        capture.require(header == parts[0], 'INCOMPATIBLE_CAPTURE_HEADERS')
        size += len(record_header) + len(frame)
        capture.require(size <= capture.MAX_BYTES and slot < capture.MAX_PACKETS,
                        'SELECTED_CAPTURE_LIMIT')
        parts.extend((record_header, frame))
        occurrences.append(dict(slot=slot, original_source_sha256=identity[0],
                                original_ordinal=ordinal, original_offset=offset,
                                shard=src, timestamp_us=timestamp,
                                global_header=header.hex(), record_header=record_header.hex(),
                                frame_sha256=capture.digest(frame)))
    raw = b''.join(parts)
    observed = capture.parse(raw, 'registered-clean:' + flow.sample_id, 'source')
    capture.require(len(observed.records) == len(occurrences) == metadata['observed_count'],
                    'SELECTED_CAPTURE_MEMBERSHIP')
    capture.require(all(r.canonical_us == r.exact_us == o['timestamp_us'] and
                        r.caplen == r.origlen and capture.digest(r.frame) == o['frame_sha256']
                        for r, o in zip(observed.records, occurrences)), 'SELECTED_CAPTURE_CLOCK_OR_GEOMETRY')
    ledger = capture.reconstruct(observed)
    if ledger['issues']:
        first = ledger['entries'][ledger['issues'][0]]['issue']
        raise capture.Hold(f'SELECTED_CAPTURE_CANONICAL_MEMBERSHIP: {len(ledger["issues"])} '
                           f'decode issues; first {first["category"]}/{first["reason"]}')
    capture.require(len(ledger['flows']) == 1 and
                    ledger['flows'][0]['members'] == list(range(len(occurrences))) and
                    not any(e['qualifiers'] for e in ledger['entries']), 'SELECTED_CAPTURE_CANONICAL_MEMBERSHIP')
    capture.compare_frozen(observed, ledger, scratch_dir=str(scratch))
    byte_auditor.audit_ledger(json.loads(json.dumps(ledger)))
    return CleanCapture(raw, observed, ledger, tuple(occurrences))


def prepare_clean_representation(clean: CleanCapture, method: str, endpoint) -> CleanRepresentation:
    """Check only already-recorded bytes against existing native input formats.

    Endpoint is a separately stipulated representation convention, never an
    inferred historical owner. Mapping support is deliberately limited to the
    independently checked IPv4 TCP projection. Mirage additionally requires
    the native intact ACK/PSH PCAP domain.
    """
    capture.require(method in ('deepred', 'mirage', 'tantra', 'problem_space_dummy'),
                    'UNKNOWN_NATIVE_METHOD')
    capture.require(type(endpoint) is tuple and len(endpoint) == 2 and
                    type(endpoint[0]) is str and type(endpoint[1]) is int and
                    0 < endpoint[1] < 65536, 'EXPLICIT_NATIVE_ENDPOINT_REQUIRED')
    address = IPv4Address(endpoint[0])
    capture.require(str(address) == endpoint[0], 'NATIVE_ENDPOINT_FORMAT')
    cap, ledger = clean.observed, clean.ledger
    native_pcap = PcapFlow(cap.header, tuple(CaptureRecord(r.seconds, r.fraction, r.frame, r.origlen)
                                            for r in cap.records))
    roundtrip = capture.from_native_object(native_pcap, cap.namespace, 'source')
    capture.require(roundtrip == cap, 'NATIVE_PCAP_ROUNDTRIP')
    slots = list(range(len(cap.records)))
    mapping = None
    original_ipv4_trailers = None
    if method == 'deepred':
        first = ledger['entries'][0]['decoded']
        capture.require((first['src'], first['sport']) == endpoint and
                        all(e['decoded']['proto'] == 17 for e in ledger['entries']),
                        'DEEPRED_CLEAN_ENDPOINT_OR_PROTOCOL')
        # The existing parse-only native reader checks geometry and the single tuple.
        _, _, datagrams = _measure(native_pcap, address.packed)
        # Captured Ethernet trailers are not part of IPv4 total length.
        # Preserve them exactly; the native parser measures IP bytes while the
        # frozen canonical PL includes the full captured Ethernet payload.
        trailers = [ethernet_ipv4_trailing_bytes(r.frame, ihl5=True)
                    for r in cap.records]
        capture.require(all(d.ip_length == len(r.frame) - 14 - extra
                            for d, r, extra in zip(datagrams, cap.records, trailers)),
                        'DEEPRED_CLEAN_GEOMETRY')
        original_ipv4_trailers = {str(size): count for size, count in
                                  sorted(Counter(trailers).items())}
        native = native_pcap
    else:
        strict_pcap = method == 'mirage'
        rows, actual_endpoint = tcp_projection(cap, ledger, slots, endpoint, strict_pcap=strict_pcap)
        capture.require(actual_endpoint == endpoint, 'TCP_NATIVE_ENDPOINT_MISMATCH')
        if strict_pcap:
            native_rows, _, _ = _pcap_tcp_packets(native_pcap)
            capture.require(native_rows == rows, 'TCP_NATIVE_PROJECTION_MISMATCH')
        mapping = mapping_snapshot(rows, cap.namespace + '/mapping', 'source')
        capture.require(all(int(round(row['timestamp'] * 1_000_000)) == o['timestamp_us']
                            for row, o in zip(rows, clean.occurrences)), 'MAPPING_CLOCK_PRECISION')
        values = [capture.pin({k: v for k, v in e.items() if k != 'identity'}) for e in mapping['entries']]
        capture.require(len(set(values)) == len(values), 'AMBIGUOUS_MAPPING_OCCURRENCE')
        if method == 'mirage':
            # Native Mirage infers its sender from the first payload packet;
            # that sender must match the benchmark's chronological first sender.
            capture.require(native_rows[0]['direction'] == rows[0]['direction'] == 0,
                            'MIRAGE_FIRST_PAYLOAD_SENDER_MISMATCH')
            blocks = _parse_blocks(rows, 1, 1460)
            capture.require(blocks == [tuple(b) for b in ack_blocks(mapping['entries'])]
                            and any(len(block) >= 2 for block in (blocks or ())),
                            'MIRAGE_CLEAN_ACK_BLOCKS')
            native = native_pcap
        else:
            if method == 'tantra':
                capture.require(_read_flow(rows, 1460) is not None, 'TANTRA_CLEAN_MAPPING_SCHEMA')
            native = rows
    return CleanRepresentation(method, native, dict(
        selected_capture_sha256=cap.artifact, occurrence_count=len(clean.occurrences),
        original_ipv4_trailer_histogram=original_ipv4_trailers,
        original_occurrences=clean.occurrences, native_mapping_sha256=None if mapping is None else mapping['artifact'],
        mapping_slot_identities=None if mapping is None else [e['identity'] for e in mapping['entries']],
        endpoint_convention=endpoint, role_verified=False, label_verified=False,
        clean_format='PASS_BOUNDED_CLEAN_FORMAT', context_authority='HOLD',
        physical_candidate='NOT_ASSESSED', operational_permission='REAL_ADMISSION_HOLD'))
