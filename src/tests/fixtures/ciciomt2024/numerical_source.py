"""Explicit all-TCP source observations for numerical evaluator unit tests.

These controlled observations exercise the real bound-source reader and the
independent physical gate. Registered source/decoder integrity is tested with
actual synthetic PCAP occurrences in the curated-source tests.
"""

import hashlib
from types import SimpleNamespace

import numpy as np

from data.ciciomt2024_source import RawSourceView, clean_reference_digest


def tcp_applicability(occupied):
    """All six fields are observed on the fixture's declared TCP packets."""
    occupied = np.asarray(occupied)
    return np.broadcast_to(occupied[..., None], (*occupied.shape, 6)).copy()


def tcp_source_view(physical, occupied):
    """Bind independent copies of controlled physical rows and their occupancy."""
    occupied = np.array(occupied, copy=True)
    packets = np.array(physical, copy=True).reshape(len(occupied), 20, 6)
    fields = tcp_applicability(occupied)
    sample_ids = tuple(hashlib.sha256(f'numerical-fixture-{row}'.encode()).hexdigest()
                       for row in range(len(packets)))
    references = tuple(clean_reference_digest(row, mask)
                       for row, mask in zip(packets, occupied))

    class ObservedSource:
        def feature_evidence(self):
            return None

        def flow(self, row, reference_digest=None):
            assert reference_digest == references[row]
            window = SimpleNamespace(physical=packets[row], occupied=occupied[row],
                                     applicable=fields[row])
            return SimpleNamespace(sample_id=sample_ids[row], canonical_window=lambda: window)

    source = ObservedSource()
    source.sample_ids = sample_ids
    return RawSourceView(source, reference_digests=references)


def single_tcp_rows(rows):
    """Represent declared TCP measurements as one occupied first-20 position."""
    rows = np.asarray(rows, dtype=np.float64)
    packets = np.tile(np.array([0., 0., -1., -1., -1., 0.]), (len(rows), 20, 1))
    occupied = np.zeros((len(rows), 20), dtype=np.bool_)
    packets[:, 0] = rows
    occupied[:, 0] = True
    return packets.reshape(len(rows), 120), occupied
