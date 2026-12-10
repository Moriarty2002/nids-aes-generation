"""Canonical padding schema for the active fixed-20 CICIoMT2024 packet adapter.

Some values also occur at occupied positions (e.g. non-TCP WIN/FLG = -1).
Occupancy is a separate boolean prefix mask, never inferred from sentinels.
"""
from types import MappingProxyType

import numpy as np

CICIOMT2024_FIELDS = ("PL", "IAT", "DIR", "WIN", "FLG", "TTL")
CICIOMT2024_PAD_VALUES = MappingProxyType({
    "PL": 0.0, "IAT": 0.0, "DIR": -1.0,
    "WIN": -1.0, "FLG": -1.0, "TTL": 0.0,
})


def validate_clean_measurements(physical: np.ndarray) -> None:
    """Check occupied numeric rows, without claiming protocol or wire authority.

    This is deliberately not a protocol decoder. A paired WIN/FLG sentinel is
    permitted, but neither a sentinel nor a zero proves protocol applicability.
    """
    if (physical.dtype != np.float64 or physical.ndim != 2 or
            physical.shape[1] != len(CICIOMT2024_FIELDS)):
        raise ValueError('PHYSICAL64_LAYOUT')
    if not np.isfinite(physical).all():
        raise ValueError('NONFINITE_PHYSICAL')
    pl, iat, direction, win, flg, ttl = physical.T
    for name, valid in (
        ('PL', (pl >= 0) & (pl == np.rint(pl))),
        ('IAT', iat >= 0),
        ('DIR', (direction == 0) | (direction == 1)),
        ('TTL', (ttl >= 0) & (ttl <= 255) & (ttl == np.rint(ttl))),
        ('WIN_FLG', ((win == -1) & (flg == -1)) |
         ((win >= 0) & (win <= 65535) & (win == np.rint(win)) &
          (flg >= 0) & (flg <= 511) & (flg == np.rint(flg)))),
    ):
        if not valid.all():
            position = int(np.flatnonzero(~valid)[0])
            raise ValueError(f'INVALID_{name}: occupied position {position}')


def validate_clean_window(physical: np.ndarray, occupied: np.ndarray,
                          applicable: np.ndarray) -> None:
    """Validate a clean window with separately decoded applicability evidence.

    This checks consistency, not the authenticity of supplied field evidence.
    Neither mask is inferred from measurement values.
    """
    if physical.dtype != np.float64 or physical.shape != (20, 6):
        raise ValueError('PHYSICAL64_LAYOUT')
    if occupied.dtype != np.bool_ or occupied.shape != (20,):
        raise ValueError('BOOLEAN_OCCUPANCY_REQUIRED')
    count = int(occupied.sum())
    if not count or not np.array_equal(occupied, np.arange(20) < count):
        raise ValueError('NONPREFIX_OCCUPANCY')
    if applicable.dtype != np.bool_ or applicable.shape != (20, 6):
        raise ValueError('BOOLEAN_APPLICABILITY_REQUIRED')
    pad = np.array([CICIOMT2024_PAD_VALUES[n] for n in CICIOMT2024_FIELDS], dtype=np.float64)
    if np.any(physical[~occupied].view(np.uint64) != pad.view(np.uint64)):
        raise ValueError('NONCANONICAL_PADDING')
    if applicable[~occupied].any():
        raise ValueError('PADDED_APPLICABILITY')
    values, fields = physical[occupied], applicable[occupied]
    validate_clean_measurements(values)
    if (not fields[:, :3].all() or
            not np.array_equal(fields[:, 3], fields[:, 4]) or
            np.any(fields[:, 3] & (values[:, 3] == -1)) or
            np.any(~fields[:, 3] & (values[:, 3] != -1)) or
            np.any(~fields[:, 5] & (values[:, 5] != 0))):
        raise ValueError('CONTRADICTORY_PROTOCOL_APPLICABILITY')
