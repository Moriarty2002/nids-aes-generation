"""Realize timing-only native proposals as classic-PCAP records.

This writer is a representation adapter for TANTRA's mapping-v1 output. It
never repairs packet frames or infers missing session state. Independent raw
and method checks must reopen the written capture before target inference.
"""

from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path
import math
import struct
from collections.abc import Mapping, Sequence

from . import capture
from .native_formats import tcp_projection


_MAPPING_KEYS = frozenset({'timestamp', 'direction', 'payload', 'seq', 'ack', 'flags'})


def realize_tantra_pcap(
    original: capture.Capture,
    proposed: Sequence[Mapping],
    destination: str | Path,
    *,
    history_packets: int = 50,
) -> str:
    """Change only sender timestamp header fields in a new scratch capture.

    The incoming mapping is an untrusted proposal. All other fields must match
    an independently decoded source mapping exactly; only permitted timestamps
    are encoded. A generated tick must remain representable in classic PCAP.
    """
    capture.require(original.role == 'source' and original.records
                    and original.network == 1 and history_packets == 50,
                    'TANTRA_SOURCE_OR_HISTORY_UNSUPPORTED')
    ledger = capture.reconstruct(original)
    capture.require(not ledger['issues'] and len(ledger['flows']) == 1,
                    'TANTRA_SOURCE_FLOW_AMBIGUOUS')
    endpoint = tuple(ledger['flows'][0]['anchor'])
    before, returned = tcp_projection(original, ledger, list(range(len(original.records))),
                                      endpoint, strict_pcap=False)
    capture.require(returned == endpoint and isinstance(proposed, (list, tuple))
                    and len(before) == len(proposed) > history_packets,
                    'TANTRA_MAPPING_OR_HISTORY_INVALID')
    # The canonical selected capture is the immutable byte template. Modify
    # timestamp record headers only, preserving original link/IP/TCP payload.
    contents = bytearray(original.header)
    changed_count = 0
    next_ticks = []
    for i, (row, change, record) in enumerate(zip(before, proposed, original.records, strict=True)):
        capture.require(isinstance(change, Mapping) and set(change) == _MAPPING_KEYS,
                        'TANTRA_PROPOSAL_MAPPING_SCHEMA')
        capture.require(all(type(change[key]) is type(row[key]) and change[key] == row[key]
                            for key in _MAPPING_KEYS - {'timestamp'}),
                        'TANTRA_NON_TIMESTAMP_PROPOSAL_CHANGED')
        t = change['timestamp']
        capture.require(type(t) in (float, int) and not isinstance(t, bool)
                        and math.isfinite(float(t)) and 0 <= t < 2**32,
                        'TANTRA_PROPOSED_TIMESTAMP_INVALID')
        old_time = row['timestamp']
        if t == old_time:
            ticks = record.ticks
        else:
            capture.require(i >= history_packets and row['direction'] == 0,
                            'TANTRA_PROTECTED_TIMESTAMP_PROPOSED')
            value = Decimal(str(t)) * record.resolution
            ticks = int(value.to_integral_value(rounding=ROUND_HALF_EVEN))
            capture.require(ticks >= record.ticks and ticks // record.resolution < 2**32,
                            'TANTRA_TIMESTAMP_ADVANCE_OR_RANGE')
        next_ticks.append(ticks)
        changed_count += ticks != record.ticks
        sec, frac = divmod(ticks, record.resolution)
        contents.extend(struct.pack(original.endian + 'IIII', sec, frac,
                                    record.caplen, record.origlen))
        contents.extend(record.frame)
    capture.require(changed_count > 0 and all(a <= b for a, b in zip(next_ticks, next_ticks[1:])),
                    'TANTRA_NO_CHANGE_OR_CHRONOLOGY')
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents overwriting an existing candidate or source.
    with destination.open('xb') as handle:
        handle.write(contents)
    return capture.digest(bytes(contents))
