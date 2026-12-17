"""Independent physical checks for DeepRed's offline IPv4/UDP adaptation.

This verifies the bytes produced by the native writer, not the writer's
self-reported feasibility. It does not claim that appended datagrams are a
live C2 session or that first-sender control was observed historically.
"""

from dataclasses import dataclass
import struct

from . import capture
from .native_formats import checksum_valid
from .raw_candidate import RawCandidateEvidence, RawEditPolicy
from .native_candidate import NativeMethodSpec

_ALLOWED = frozenset({'src2dst_bytes', 'src2dst_max_ps'})


@dataclass(frozen=True)
class DeepRedLimits:
    selected_features: tuple[str, ...] = ('src2dst_bytes',)
    mtu: int = 1500
    max_added_packets: int = 4
    max_delta_bytes: int = 512
    max_delta_max_ps: int = 256

    def __post_init__(self):
        names = self.selected_features
        if (not 1 <= len(names) <= 2 or len(set(names)) != len(names)
                or set(names) - _ALLOWED or not 28 <= self.mtu <= 65535
                or not 1 <= self.max_added_packets <= 64
                or self.max_delta_bytes <= 0 or self.max_delta_max_ps <= 0):
            raise ValueError('DEEPRED_LIMITS_INVALID')


def _udp(frame: bytes, *, inserted: bool = False) -> dict:
    """Measure real IPv4 datagrams without using DeepRed's packet parser."""
    capture.require(len(frame) >= 42 and frame[12:14] == b'\x08\x00',
                    'DEEPRED_ETHERNET_IPV4_REQUIRED')
    start = 14
    ihl = (frame[start] & 15) * 4
    capture.require(frame[start] >> 4 == 4 and 20 <= ihl <= 60
                    and start + ihl + 8 <= len(frame), 'DEEPRED_IPV4_HEADER')
    length, ident, flags, ttl, proto = struct.unpack_from('!HHHBB', frame, start + 2)
    capture.require(proto == 17 and ttl > 0 and not (flags & 0x3fff)
                    and length >= ihl + 8 and start + length <= len(frame),
                    'DEEPRED_UNFRAGMENTED_UDP_GEOMETRY')
    if inserted:
        # Generated Ethernet packets must carry only the minimum zero padding;
        # arbitrary captured trailers are allowed on untouched originals only.
        capture.require(len(frame) == max(60, start + length)
                        and not any(frame[start + length:]),
                        'DEEPRED_INSERTED_ETHERNET_PADDING')
    pos = start + ihl
    sport, dport, udp_len, udp_checksum = struct.unpack_from('!HHHH', frame, pos)
    capture.require(sport > 0 and dport > 0 and udp_len == length - ihl,
                    'DEEPRED_UDP_LENGTH')
    return dict(src=frame[start+12:start+16], dst=frame[start+16:start+20],
                sport=sport, dport=dport, ip_length=length, ident=ident,
                flags=flags, tos=frame[start+1], ttl=ttl, ihl=ihl,
                l2=frame[:start], payload=frame[pos+8:start+length],
                ip_header=frame[start:start+ihl], udp=frame[pos:start+length],
                udp_checksum=udp_checksum)


def check_deepred(
    clean: capture.Capture,
    changed: capture.Capture,
    evidence: RawCandidateEvidence,
    limits: DeepRedLimits,
) -> dict:
    """Verify native insertion structure, aggregate objectives and size limits.

    The original prefix and unique descendant flow have already been checked
    by the common raw verifier. All original packets are remeasured here to
    establish the baseline, independently of generator proposals.
    """
    capture.require(evidence.method == 'deepred' and evidence.protocol == 17
                    and not evidence.edited_slots and not evidence.retimed_slots,
                    'DEEPRED_COMMON_VERIFIER_REQUIRED')
    capture.require(clean.header == changed.header and clean.network == 1,
                    'DEEPRED_ETHERNET_ONLY_IN_QUALIFIED_PROFILE')
    n = len(clean.records)
    count = len(changed.records) - n
    capture.require(1 <= count <= limits.max_added_packets
                    and evidence.inserted_slots == tuple(range(n, n+count)),
                    'DEEPRED_INSERTION_COUNT')
    originals = [_udp(record.frame) for record in clean.records]
    first = originals[0]
    key = (first['src'], first['dst'], first['sport'], first['dport'])
    inverse = (first['dst'], first['src'], first['dport'], first['sport'])
    capture.require(all((p['src'], p['dst'], p['sport'], p['dport']) in (key, inverse)
                        for p in originals), 'DEEPRED_CLEAN_SINGLE_5TUPLE')
    outgoing = [p for p in originals if (p['src'], p['sport']) == (first['src'], first['sport'])]
    capture.require(outgoing and evidence.first_sender ==
                    ('.'.join(str(v) for v in first['src']), first['sport']),
                    'DEEPRED_FIRST_SENDER_MISMATCH')
    template = outgoing[-1]
    before_bytes = sum(p['ip_length'] for p in outgoing)
    before_max = max(p['ip_length'] for p in outgoing)
    after = [_udp(record.frame, inserted=True) for record in changed.records[n:]]
    capture.require(changed.snaplen >= max(len(r.frame) for r in changed.records[n:]),
                    'DEEPRED_SNAPLEN_EXCEEDED')
    for index, (packet, record) in enumerate(zip(after, changed.records[n:], strict=True), 1):
        capture.require((packet['src'], packet['dst'], packet['sport'], packet['dport']) == key
                        and packet['ip_length'] <= limits.mtu
                        and packet['ihl'] == 20 and packet['flags'] == 0x4000
                        and packet['l2'] == template['l2']
                        and packet['ttl'] == template['ttl']
                        and packet['tos'] == template['tos']
                        and packet['ident'] == (template['ident'] + index) & 0xffff
                        and not any(packet['payload']),
                        'DEEPRED_INSERTION_TEMPLATE_OR_BUDGET')
        capture.require(checksum_valid(packet['ip_header'])
                        and packet['udp_checksum'] != 0, 'DEEPRED_IP_OR_UDP_CHECKSUM')
        pseudo = packet['src'] + packet['dst'] + struct.pack('!BBH', 0, 17, len(packet['udp']))
        capture.require(checksum_valid(pseudo + packet['udp']), 'DEEPRED_UDP_CHECKSUM')
        capture.require(record.ticks == clean.records[-1].ticks + index,
                        'DEEPRED_APPEND_TIMESTAMP_STEP')
    added_bytes = sum(p['ip_length'] for p in after)
    max_increase = max(0, max(p['ip_length'] for p in after) - before_max)
    if 'src2dst_bytes' in limits.selected_features:
        capture.require(1 <= added_bytes <= limits.max_delta_bytes,
                        'DEEPRED_BYTE_OBJECTIVE_BUDGET')
    if 'src2dst_max_ps' in limits.selected_features:
        capture.require(after[0]['ip_length'] == before_max + max_increase,
                        'DEEPRED_MAX_PACKET_FIRST_INSERTION')
        if 'src2dst_bytes' not in limits.selected_features:
            capture.require(count == 1, 'DEEPRED_MAX_ONLY_ONE_PACKET')
        capture.require(1 <= max_increase <= limits.max_delta_max_ps
                        and any(p['ip_length'] == before_max + max_increase for p in after),
                        'DEEPRED_MAX_PACKET_OBJECTIVE_BUDGET')
    capture.require(evidence.changed_raw, 'DEEPRED_RAW_NO_OP')
    return dict(method='deepred', original_records=n, inserted_records=count,
                inserted_ip_bytes=added_bytes, max_packet_increment=max_increase,
                selected_features=list(limits.selected_features),
                first_sender_assumption=True, byte_prefix_preserved=True,
                native_profile='offline_ipv4_udp_zero_payload_append')


def deepred_method(limits: DeepRedLimits) -> NativeMethodSpec:
    """Attach DeepRed's checker through the ordinary native verifier contract."""
    policy = RawEditPolicy('deepred', 17, 'append', limits.max_added_packets,
                           limits.mtu * limits.max_added_packets)
    return NativeMethodSpec(policy, lambda original, candidate, evidence:
                            check_deepred(original, candidate, evidence, limits))
