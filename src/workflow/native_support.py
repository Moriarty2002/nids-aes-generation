"""Deterministic source-only sampling for bounded native-method qualification.

The survey may inspect source protocols, not target predictions or generator
outcomes. Its selected records never stand in for the full TEST population.
"""

from collections.abc import Sequence

import numpy as np

from ciciomt_evidence.frozen import frozen


def spread_nonbenign_test_rows(
    labels: np.ndarray, test_rows: Sequence[int], limit: int,
) -> tuple[tuple[int, ...], int]:
    """Spread a fixed small survey across committed non-benign TEST order.

    This is a deterministic engineering survey, not a random efficacy sample.
    Population size is reported even though only ``limit`` PCAPs are inspected.
    """
    if not 1 <= limit <= 64:
        raise ValueError('NATIVE_SURVEY_LIMIT_OUT_OF_RANGE')
    nonbenign = tuple(int(row) for row in test_rows if int(labels[int(row)]) != 0)
    count = min(limit, len(nonbenign))
    if count == 0:
        return (), 0
    if count == 1:
        return (nonbenign[0],), len(nonbenign)
    positions = [position * (len(nonbenign) - 1) // (count - 1)
                 for position in range(count)]
    return tuple(nonbenign[position] for position in positions), len(nonbenign)


def fixed_nonbenign_test_rows(
    labels: np.ndarray, test_rows: Sequence[int], requested: Sequence[int],
    *, limit: int = 64,
) -> tuple[tuple[int, ...], int]:
    """Validate an already-declared diagnostic cohort without substitutions."""
    if not 1 <= limit <= 8192 or not 1 <= len(requested) <= limit:
        raise ValueError('NATIVE_EXPLICIT_COHORT_LIMIT')
    population = tuple(int(row) for row in test_rows if int(labels[int(row)]) != 0)
    eligible = set(population)
    selected = tuple(requested)
    if (any(type(row) is not int or row not in eligible for row in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError('NATIVE_EXPLICIT_COHORT_NOT_REGISTERED_TEST_NONBENIGN')
    return selected, len(population)


def append_can_change_model_window(original_packet_count: int) -> bool:
    """An append cannot alter a full frozen prefix of original packets.

    This is source-only visibility information, not a physical candidate
    verdict or attack-success prediction. Other mutation shapes must be
    separately checked against their own actual reconstructed windows.
    """
    if type(original_packet_count) is not int or original_packet_count < 1:
        raise ValueError('NATIVE_SOURCE_PACKET_COUNT')
    return original_packet_count < frozen.MODEL_PREFIX
