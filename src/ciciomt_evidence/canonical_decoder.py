"""Standalone CICIoMT2024 packet-to-physical prefix decoder (v1).

Preserve the historical rowseq_extractor measurements and flow grouping.
Check declared header bounds before reading fields so parser fallback cannot
turn a missing transport header into an occupied non-TCP packet.
PCAP container reading uses dpkt. Candidate acceptance is structural only.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
import heapq
import os
from pathlib import Path
import pickle
import socket
import struct
import tempfile
from typing import Callable, Iterable, Iterator, Literal, Mapping, Sequence

import numpy as np

FIELDS = ("PL", "IAT", "DIR", "WIN", "FLG", "TTL")
STORED_CAP = 100
MODEL_PREFIX = 20
IDLE_US = 60_000_000
ARP_PROTOCOL_KEY = 146
IssueCategory = Literal["unsupported", "malformed", "unsupported_structure"]


class CaptureFormatError(ValueError):
    """Unsupported capture link type, missing metadata or invalid timestamp."""


@dataclass(frozen=True, slots=True)
class Frame:
    timestamp_us: int
    ordinal: int
    data: bytes


@dataclass(frozen=True, slots=True)
class Packet:
    timestamp_us: int
    ordinal: int
    src: str
    sport: int
    dst: str
    dport: int
    proto: int
    pl: int
    win: int
    flg: int
    ttl: int
    frame_sha256: str

    @property
    def endpoints(self) -> tuple[tuple[str, int], tuple[str, int]]:
        return (self.src, self.sport), (self.dst, self.dport)

    @property
    def bidirectional_key(self) -> tuple:
        a, b = self.endpoints
        return (a, b, self.proto) if a <= b else (b, a, self.proto)


@dataclass(frozen=True, slots=True)
class Issue:
    ordinal: int
    category: IssueCategory
    reason: str


@dataclass(slots=True)
class Audit:
    counts: Counter = field(default_factory=Counter)
    examples: list[Issue] = field(default_factory=list)
    example_limit: int = 20

    def add(self, issue: Issue) -> None:
        self.counts[issue.category] += 1
        if len(self.examples) < self.example_limit:
            self.examples.append(issue)


def _require_dpkt():
    try:
        import dpkt
    except ImportError as exc:
        raise ImportError("Install dpkt to decode real Ethernet/PCAP bytes: pip install dpkt") from exc
    return dpkt


class _DecodeIssue(Exception):
    def __init__(self, reason: str, category: IssueCategory = "malformed"):
        super().__init__(reason)
        self.reason = reason
        self.category = category


def _ipv4_bounds(data: bytes, start: int) -> tuple[int, int]:
    if len(data) - start < 20:
        raise _DecodeIssue("short_ipv4_header")
    version_ihl = data[start]
    if version_ihl >> 4 != 4:
        raise _DecodeIssue("ipv4_invalid_version")
    header_size = (version_ihl & 0x0f) * 4
    if not 20 <= header_size <= len(data) - start:
        raise _DecodeIssue("ipv4_invalid_ihl")
    total_size, _, fragment = struct.unpack_from("!HHH", data, start + 2)
    if total_size < header_size:
        raise _DecodeIssue("ipv4_total_length_below_header")
    if total_size > len(data) - start:
        raise _DecodeIssue("ipv4_total_length_exceeds_capture")
    if fragment & 0x3fff:  # MF and the fragment offset, excluding DF.
        raise _DecodeIssue("ipv4_fragment_no_reassembly", "unsupported_structure")
    return start + header_size, start + total_size


def _ipv6_check_options(data: bytes, start: int, end: int) -> None:
    while start < end:
        if data[start] == 0:  # Pad1 occupies one byte.
            start += 1
            continue
        if start + 2 > end or start + 2 + data[start + 1] > end:
            raise _DecodeIssue("ipv6_option_truncated")
        start += 2 + data[start + 1]


def _ipv6_transport(data: bytes, base_next: int, start: int, end: int) -> tuple[int, int]:
    next_header = base_next
    extension_count = 0
    # Walk only headers with known length fields and stay inside the IPv6
    # payload. Even an atomic Fragment is outside the supported profile.
    while next_header in (0, 43, 44, 51, 60):
        if next_header == 44:
            if end - start < 8:
                raise _DecodeIssue("ipv6_extension_truncated")
            raise _DecodeIssue("ipv6_fragment_no_reassembly", "unsupported_structure")
        if end - start < 2:
            raise _DecodeIssue("ipv6_extension_truncated")
        if next_header == 51:  # AH encodes length in 4-byte words minus two.
            size = (data[start + 1] + 2) * 4
            if size < 12 or size % 8:
                raise _DecodeIssue("ipv6_invalid_ah_length")
        else:
            size = (data[start + 1] + 1) * 8
        if start + size > end:
            raise _DecodeIssue("ipv6_extension_truncated")
        if next_header in (0, 60):
            _ipv6_check_options(data, start + 2, start + size)
        next_header = data[start]
        start += size
        extension_count += 1

    if extension_count and next_header in (6, 17):
        raise _DecodeIssue("ipv6_extension_transport_unsupported", "unsupported_structure")
    # ESP and unwalked Mobility, HIP and Shim6 headers are opaque extensions.
    if next_header in (50, 135, 139, 140) or (
        extension_count and (base_next, extension_count, next_header) != (0, 1, 58)
    ):
        raise _DecodeIssue("ipv6_extension_chain_unsupported", "unsupported_structure")
    return next_header, start


def _transport_fields(data: bytes, proto: int, start: int, end: int, *,
                      ipv6: bool) -> tuple[int, int, int, int]:
    size = end - start
    if proto == 6:
        if size < 20:
            raise _DecodeIssue("short_tcp_header")
        sport, dport = struct.unpack_from("!HH", data, start)
        offset_flags, win = struct.unpack_from("!HH", data, start + 12)
        if not 20 <= (offset_flags >> 12) * 4 <= size:
            raise _DecodeIssue("tcp_invalid_data_offset")
        return sport, dport, win, offset_flags & 0x01ff  # Historical dpkt flags width.
    if proto == 17:
        if size < 8:
            raise _DecodeIssue("short_udp_header")
        sport, dport, declared_size = struct.unpack_from("!HHH", data, start)
        if declared_size != size:
            raise _DecodeIssue("udp_length_mismatch")
        return sport, dport, -1, -1
    if ipv6 and proto == 58 and size < 4:
        raise _DecodeIssue("short_icmpv6_header")
    if not ipv6 and proto == 1 and size < 4:
        raise _DecodeIssue("short_icmpv4_header")
    if not ipv6 and proto == 2 and size < 8:
        raise _DecodeIssue("short_igmp_header")
    return 0, 0, -1, -1  # Historical treatment of other direct IP protocols.


def _arp_endpoints(data: bytes, start: int) -> tuple[str, str]:
    if len(data) - start < 8:
        raise _DecodeIssue("short_arp_header")
    htype, ptype, hlen, plen = struct.unpack_from("!HHBB", data, start)
    if not hlen or not plen:
        raise _DecodeIssue("arp_invalid_address_geometry")
    ethernet_ipv4 = (htype, ptype) == (1, 0x0800)
    if ethernet_ipv4 and (hlen, plen) != (6, 4):
        raise _DecodeIssue("arp_invalid_address_geometry")
    if len(data) - start < 8 + 2 * (hlen + plen):
        raise _DecodeIssue("short_arp_header")
    if not ethernet_ipv4:
        raise _DecodeIssue("arp_unsupported_layout", "unsupported_structure")
    return socket.inet_ntoa(data[start + 14:start + 18]), socket.inet_ntoa(data[start + 24:start + 28])


def decode_frame(frame: Frame) -> Packet | Issue:
    """Extract historical measurements from a structurally supported Ethernet frame."""
    data = frame.data
    if len(data) < 14:
        return Issue(frame.ordinal, "malformed", "short_ethernet_header")
    ether = struct.unpack_from("!H", data, 12)[0]
    start = 14
    if ether == 0x8100:
        if len(data) < 18:
            return Issue(frame.ordinal, "malformed", "short_8021q_header")
        ether = struct.unpack_from("!H", data, 16)[0]
        start = 18

    pl = len(data) - 14  # Retain all captured VLAN and Ethernet padding bytes.
    try:
        if ether == 0x0800:
            l4_start, end = _ipv4_bounds(data, start)
            ttl, proto = data[start + 8], data[start + 9]
            sport, dport, win, flg = _transport_fields(data, proto, l4_start, end, ipv6=False)
            src = socket.inet_ntoa(data[start + 12:start + 16])
            dst = socket.inet_ntoa(data[start + 16:start + 20])
        elif ether == 0x86DD:
            payload = start + 40
            if payload > len(data):
                raise _DecodeIssue("short_ipv6_header")
            if data[start] >> 4 != 6:
                raise _DecodeIssue("ipv6_invalid_version")
            end = payload + struct.unpack_from("!H", data, start + 4)[0]
            if end > len(data):
                raise _DecodeIssue("ipv6_payload_length_exceeds_capture")
            proto, ttl = data[start + 6], 0  # Keep the historical base-header flow key.
            l4_proto, l4_start = _ipv6_transport(data, proto, payload, end)
            sport, dport, win, flg = _transport_fields(data, l4_proto, l4_start, end, ipv6=True)
            src = socket.inet_ntop(socket.AF_INET6, data[start + 8:start + 24])
            dst = socket.inet_ntop(socket.AF_INET6, data[start + 24:payload])
        elif ether == 0x0806:
            src, dst = _arp_endpoints(data, start)
            sport = dport = ttl = 0
            win = flg = -1
            proto = ARP_PROTOCOL_KEY
        else:
            return Issue(frame.ordinal, "unsupported", f"ethertype_0x{ether:04x}")
    except _DecodeIssue as exc:
        return Issue(frame.ordinal, exc.category, exc.reason)

    return Packet(frame.timestamp_us, frame.ordinal, src, sport, dst, dport,
                  proto, pl, win, flg, ttl, sha256(data).hexdigest())


def _ordered_in_memory(frames: Iterable[Frame]) -> list[Frame]:
    return sorted(frames, key=lambda f: (f.timestamp_us, f.ordinal))


def sorted_frames(frames: Iterable[Frame], *, chunk_packets: int = 60_000,
                  scratch_dir: str | None = None) -> Iterator[Frame]:
    """Exact global (timestamp_us, capture_ordinal) ordering, disk-bounded.

    One and only one ordering policy. Sorting medium: RAM for a chunk, temporary
    disk for spill, not a different scientific ordering strategy. For an already
    sorted small sequence, this still produces the same order.
    """
    if chunk_packets < 1:
        raise ValueError("chunk_packets must be positive")
    with tempfile.TemporaryDirectory(prefix="ciciomt_sort_", dir=scratch_dir) as tmp:
        paths: list[str] = []
        chunk: list[Frame] = []
        for f in frames:
            if not isinstance(f.timestamp_us, int) or not isinstance(f.ordinal, int):
                raise TypeError("timestamp_us and capture ordinal must be integers")
            chunk.append(f)
            if len(chunk) >= chunk_packets:
                path = os.path.join(tmp, f"chunk_{len(paths):06d}.pkl")
                _write_chunk(path, chunk)
                paths.append(path)
                chunk = []
        if not paths:
            yield from _ordered_in_memory(chunk)
            return
        if chunk:
            path = os.path.join(tmp, f"chunk_{len(paths):06d}.pkl")
            _write_chunk(path, chunk)
            paths.append(path)
        handles = [open(path, "rb") for path in paths]
        try:
            heap = []
            for i, h in enumerate(handles):
                item = _next_record(h)
                if item is not None:
                    heapq.heappush(heap, (item.timestamp_us, item.ordinal, i, item))
            while heap:
                _, _, i, f = heapq.heappop(heap)
                yield f
                nxt = _next_record(handles[i])
                if nxt is not None:
                    heapq.heappush(heap, (nxt.timestamp_us, nxt.ordinal, i, nxt))
        finally:
            for h in handles:
                h.close()


def _write_chunk(path: str, frames: list[Frame]) -> None:
    frames.sort(key=lambda f: (f.timestamp_us, f.ordinal))
    with open(path, "wb") as h:
        for f in frames:
            pickle.dump(f, h, protocol=pickle.HIGHEST_PROTOCOL)


def _next_record(h):
    try:
        return pickle.load(h)
    except EOFError:
        return None


def read_pcap(path: str | Path) -> Iterator[Frame]:
    """Read *one* Ethernet PCAP/PCAPNG, resetting flow state between files.

    dpkt supplies timestamps as seconds; microsecond quantization matches the
    uploaded historical extractor. PCAPNG per-interface/resolution semantics
    still require separate fixture certification before production promotion.
    """
    dpkt = _require_dpkt()
    with open(path, "rb") as h:
        try:
            reader = dpkt.pcap.Reader(h)
        except (ValueError, dpkt.dpkt.NeedData):
            h.seek(0)
            reader = dpkt.pcapng.Reader(h)
        if not hasattr(reader, "datalink") or reader.datalink() != 1:
            raise CaptureFormatError("Only Ethernet link type 1 is supported; no implicit raw-IP decoding")
        for ordinal, (ts_seconds, raw) in enumerate(reader):
            if not np.isfinite(ts_seconds):
                raise CaptureFormatError("Nonfinite PCAP timestamp")
            yield Frame(int(round(ts_seconds * 1_000_000)), ordinal, bytes(raw))


def historical_index(p: Packet) -> str:
    """Mirror source's float-formatted sample IDs for comparison, not an attack ID."""
    t = p.timestamp_us
    stamp = float(f"{t // 1_000_000}.{t % 1_000_000:06d}")
    return f"{p.src},{p.sport},{p.dst},{p.dport},{p.proto}_{stamp}"


@dataclass(slots=True)
class _Flow:
    first: Packet
    anchor: tuple[str, int]
    kept: list[Packet] = field(default_factory=list)
    last_seen_us: int = 0
    count: int = 0

    def add(self, packet: Packet) -> None:
        self.count += 1
        if len(self.kept) < STORED_CAP:
            self.kept.append(packet)
        self.last_seen_us = packet.timestamp_us  # includes packets past the cap

    def finish(self) -> "FlowRow":
        n = len(self.kept)
        x = np.empty((n, len(FIELDS)), dtype=np.float64)
        if n:
            ts = np.asarray([p.timestamp_us for p in self.kept], dtype=np.int64)
            iats = np.zeros(n, dtype=np.float64)
            if n > 1:
                iats[1:] = np.round(np.diff(ts) / 1000., 3)
            for i, p in enumerate(self.kept):
                if (p.src, p.sport) == self.anchor:
                    direction = 0
                elif (p.dst, p.dport) == self.anchor:
                    direction = 1
                else:
                    raise AssertionError("Packet does not have flow anchor")
                x[i] = (p.pl, iats[i], direction, p.win, p.flg, p.ttl)
        return FlowRow(id=historical_index(self.first), physical=x,
                       anchor=self.anchor, bidirectional_key=self.first.bidirectional_key,
                       stored_count=n, observed_count=self.count,
                       beyond_100=self.count-n,
                       origins=tuple((p.ordinal, p.timestamp_us, p.frame_sha256) for p in self.kept))


@dataclass(frozen=True, slots=True)
class FlowRow:
    id: str
    physical: np.ndarray  # compact float64: (min(observed_count,100),6)
    anchor: tuple[str, int]
    bidirectional_key: tuple
    stored_count: int
    observed_count: int
    beyond_100: int
    origins: tuple[tuple[int, int, str], ...]

    @property
    def feat_pad(self) -> int:
        return STORED_CAP - self.stored_count


@dataclass(frozen=True, slots=True)
class ModelWindow:
    physical: np.ndarray    # float64 (20,6)
    occupied: np.ndarray    # bool (20,)
    applicable: np.ndarray  # bool (20,6), false for non-TCP WIN/FLG, padding all false
    origins: tuple[tuple[int, int, str], ...]
    discarded_after_20: int
    beyond_100: int


def to_model_window(row: FlowRow, *, pad_values: Mapping[str, float]) -> ModelWindow:
    """Numeric padding requires EXPLICIT owner/checkpoint policy; never infer it."""
    if set(pad_values) != set(FIELDS):
        raise ValueError(f"pad_values must supply exactly {FIELDS}")
    pv = np.asarray([pad_values[k] for k in FIELDS], dtype=np.float64)
    if not np.isfinite(pv).all():
        raise ValueError("pad_values must be finite")
    x = np.tile(pv, (MODEL_PREFIX, 1))
    occupied = np.zeros(MODEL_PREFIX, dtype=bool)
    applicable = np.zeros((MODEL_PREFIX, len(FIELDS)), dtype=bool)
    n = min(row.stored_count, MODEL_PREFIX)
    x[:n] = row.physical[:n]
    occupied[:n] = True
    applicable[:n] = True
    if n:
        non_tcp = row.bidirectional_key[2] != 6
        if non_tcp:
            applicable[:n, FIELDS.index("WIN")] = False
            applicable[:n, FIELDS.index("FLG")] = False
        # TTL is the IPv4 TTL field. IPv6 and ARP encode historical zero,
        # not an observed IPv4 TTL; preserve the value but mark inapplicable.
        if (row.bidirectional_key[2] == ARP_PROTOCOL_KEY or
                ":" in row.bidirectional_key[0][0]):
            applicable[:n, FIELDS.index("TTL")] = False
    return ModelWindow(x, occupied, applicable, row.origins[:n],
                       row.stored_count - n, row.beyond_100)


def encode_for_checkpoint(window: ModelWindow, *, mean: Sequence[float],
                          std: Sequence[float]) -> np.ndarray:
    """Strictly use framework's frozen encoder; batch dimension supports F or 20*F stats."""
    try:
        from core.dual_representation import encode_normalized32
    except ImportError as exc:
        raise RuntimeError("The registered framework's core.dual_representation must be importable") from exc
    result = encode_normalized32(window.physical[None, ...], FIELDS, mean, std)
    return np.asarray(result, dtype=np.float32)


def flow_rows(packets: Iterable[Packet], *, anchor_by_key: Mapping[tuple, tuple[str, int]] | None = None
              ) -> Iterator[FlowRow]:
    """Single physical builder shared by clean and candidate extraction.

    Packets MUST already be sorted globally by timestamp+ordinal. The 100-cap
    never creates a second flow; only idle gap > 60s does. No label filtering.
    """
    active: dict[tuple, _Flow] = {}
    expiry: list[tuple[int, tuple]] = []
    last_timestamp: int | None = None
    for p in packets:
        if last_timestamp is not None and p.timestamp_us < last_timestamp:
            raise ValueError("Packets must be ordered by nondecreasing timestamp before grouping")
        last_timestamp = p.timestamp_us
        # Flush inactive flows without retaining every historical flow in RAM.
        # Strict '>' timeout: a packet at exactly 60 seconds continues the flow.
        while expiry and expiry[0][0] < p.timestamp_us - IDLE_US:
            tlast, expired_key = heapq.heappop(expiry)
            old = active.get(expired_key)
            if old is not None and old.last_seen_us == tlast:
                del active[expired_key]
                yield old.finish()
        key = p.bidirectional_key
        current = active.get(key)
        if current is None:
            anchor = ((p.src, p.sport) if anchor_by_key is None or key not in anchor_by_key
                      else anchor_by_key[key])
            if anchor not in p.endpoints:
                raise ValueError("The requested clean direction anchor is not in candidate flow")
            current = _Flow(p, anchor)
            active[key] = current
        current.add(p)
        heapq.heappush(expiry, (current.last_seen_us, key))
        # Repeated packets in long-lived flows must not create an unbounded
        # secondary expiry heap. Rebuild when stale entries dominate.
        if len(expiry) > max(1024, 4 * len(active)):
            expiry = [(f.last_seen_us, k) for k, f in active.items()]
            heapq.heapify(expiry)
    for f in active.values():
        yield f.finish()


def extract_rows(frames: Iterable[Frame], *, audit: Audit | None = None,
                 chunk_packets: int = 60_000, scratch_dir: str | None = None,
                 anchor_by_key: Mapping[tuple, tuple[str, int]] | None = None) -> Iterator[FlowRow]:
    """Decode one bounded capture; report every undecodable/unsupported packet."""
    if audit is None:
        audit = Audit()
    def measurements() -> Iterator[Packet]:
        for f in sorted_frames(frames, chunk_packets=chunk_packets, scratch_dir=scratch_dir):
            audit.counts["raw_frames"] += 1
            p = decode_frame(f)
            if isinstance(p, Issue):
                audit.add(p)
            else:
                audit.counts["decoded_packets"] += 1
                yield p
    yield from flow_rows(measurements(), anchor_by_key=anchor_by_key)


@dataclass(frozen=True, slots=True)
class CleanContext:
    sample_id: str
    bidirectional_key: tuple
    anchor: tuple[str, int]

    @classmethod
    def from_row(cls, row: FlowRow) -> "CleanContext":
        return cls(row.id, row.bidirectional_key, row.anchor)


@dataclass(frozen=True, slots=True)
class CandidateResult:
    accepted_for_extraction: bool
    reason: str
    row: FlowRow | None
    audit: Audit
    clean_sample_id: str
    candidate_id: str


def extract_candidate(frames: Iterable[Frame], *, clean: CleanContext,
                      candidate_id: str, chunk_packets: int = 60_000,
                      scratch_dir: str | None = None) -> CandidateResult:
    """Fail closed if candidate is empty, has foreign packets, malformed input or splits.

    No prediction, no ownership authorization, no feasible-attack declaration.
    A later independent packet-byte verifier is required before attack acceptance.
    Ordinary >20 and >100 prefix truncation are not rejection reasons.
    """
    if not clean.sample_id or not candidate_id or clean.sample_id == candidate_id:
        raise ValueError("Clean sample ID and distinct candidate ID are required")
    audit = Audit()
    rows = list(extract_rows(frames, audit=audit, chunk_packets=chunk_packets,
                             scratch_dir=scratch_dir,
                             anchor_by_key={clean.bidirectional_key: clean.anchor}))
    def result(ok: bool, reason: str, row: FlowRow | None) -> CandidateResult:
        return CandidateResult(ok, reason, row, audit, clean.sample_id, candidate_id)
    if audit.counts["raw_frames"] == 0:
        return result(False, "empty_capture", None)
    if audit.counts["unsupported"] or audit.counts["malformed"] or audit.counts["unsupported_structure"]:
        return result(False, "unparsed_or_unsupported_frame", None)
    if len(rows) != 1 or rows[0].bidirectional_key != clean.bidirectional_key:
        return result(False, "unexpected_flow_identity_or_idle_split", None)
    if not rows[0].stored_count:
        return result(False, "no_decodable_packets", None)
    return result(True, "structurally_representable_not_attack_authorized", rows[0])
