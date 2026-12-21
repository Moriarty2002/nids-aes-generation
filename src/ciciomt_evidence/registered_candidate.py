"""Bind independent changed-PCAP evidence to one registered source and its normalizer.

This module does not run generators, establish native-method feasibility, or
claim attack success. Downstream evaluation must qualify method semantics before
using any target predictions as attack effectiveness evidence.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.dual_representation import encode_normalized32
from core.packet_schema import CICIOMT2024_FIELDS, validate_clean_window
from data.ciciomt2024_source import SelectedFlow

from . import capture
from .clean_input import selected_capture
from .frozen import frozen
from .raw_candidate import RawCandidateEvidence, RawEditPolicy, verify_changed_pcap


def _snapshot(value: np.ndarray) -> np.ndarray:
    """Keep exact dtype/bit patterns in a read-only, non-aliasing snapshot."""
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


def _bits_equal(left: np.ndarray, right: np.ndarray) -> bool:
    return (left.dtype == right.dtype and left.shape == right.shape
            and left.tobytes() == right.tobytes())


@dataclass(frozen=True)
class RegisteredRawCandidate:
    """One uniquely attributed source/candidate pair, without attack authorization."""

    source_id: str
    group_id: str
    partition: str
    registered_binding: dict
    original_occurrences: tuple[dict, ...]
    evidence: RawCandidateEvidence
    clean_physical: np.ndarray
    candidate_physical: np.ndarray
    clean_normalized: np.ndarray
    candidate_normalized: np.ndarray
    clean_occupied: np.ndarray
    candidate_occupied: np.ndarray
    clean_applicable: np.ndarray
    candidate_applicable: np.ndarray
    flatten: bool
    qualification: str = 'REGISTERED_RAW_DIAGNOSTIC_NOT_METHOD_QUALIFIED'

    def model_pair(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the model's registered flat or sequential topology."""
        shape = (1, 120) if self.flatten else (1, 20, 6)
        return self.clean_normalized.reshape(shape), self.candidate_normalized.reshape(shape)

    def physical_pair(self) -> tuple[np.ndarray, np.ndarray]:
        shape = (1, 120) if self.flatten else (1, 20, 6)
        return self.clean_physical.reshape(shape), self.candidate_physical.reshape(shape)


def verify_registered_candidate(
    selected: SelectedFlow,
    candidate_path: str | Path,
    expected_sha256: str,
    *,
    scratch_dir: str | Path,
    policy: RawEditPolicy,
    require_partition: str = 'test',
    method_checker_pending: bool = False,
) -> RegisteredRawCandidate:
    """Verify real scratch bytes against a committed source and its TRAIN-only stats.

    An attack may identify its candidate artifact, but it does not supply the
    source reference, packet masks, normalized vectors, or physical verdict.
    """
    capture.require(isinstance(selected, SelectedFlow) and selected.reference_digest is not None,
                    'BOUND_REGISTERED_SOURCE_REQUIRED')
    clean = selected.canonical_window()
    _, binding = selected.normalization_binding()
    capture.require(binding['partition'] == require_partition,
                    'RAW_REGISTERED_PARTITION_MISMATCH')
    collection = selected.source.open()
    source = selected_capture(selected, scratch_dir=scratch_dir)
    observed = verify_changed_pcap(
        source.observed, candidate_path, expected_sha256,
        scratch_dir=scratch_dir, policy=policy,
        registered_roots=(collection.prod,),
        method_checker_pending=method_checker_pending,
    )
    # Independent trace decoding must reproduce the registered clean feature
    # row, including its non-TCP sentinels, before the candidate can be bound.
    for key, actual, reference in (
        ('PHYSICAL', observed.source_window.physical, clean.physical),
        ('OCCUPIED', observed.source_window.occupied, clean.occupied),
        ('APPLICABLE', observed.source_window.applicable, clean.applicable),
    ):
        capture.require(_bits_equal(actual, reference),
                        'REGISTERED_CLEAN_' + key + '_MISMATCH')
    candidate = observed.window
    validate_clean_window(candidate.physical, candidate.occupied, candidate.applicable)
    dataset = selected.source.dataset()
    capture.require(dataset is not None, 'REGISTERED_DATASET_RELEASED')
    stats = dataset.registered_normalization()
    encoded = encode_normalized32(candidate.physical[None], CICIOMT2024_FIELDS,
                                  stats.mean, stats.std)[0]
    capture.require(encoded.dtype == np.float32 and np.isfinite(encoded).all(),
                    'RAW_CANDIDATE_NORMALIZATION_INVALID')
    # A second frozen-decoder encoding checks the same physical64 window, never
    # an attack-declared feature vector or float32-to-float64 inverse.
    native_encoded = frozen.encode_for_checkpoint(candidate, mean=stats.mean, std=stats.std)[0]
    capture.require(_bits_equal(encoded, native_encoded),
                    'RAW_FROZEN_NORMALIZATION_MISMATCH')
    return RegisteredRawCandidate(
        source_id=selected.sample_id,
        group_id=selected.group_id,
        partition=binding['partition'],
        registered_binding=dict(binding),
        original_occurrences=source.occurrences,
        evidence=observed,
        clean_physical=_snapshot(clean.physical),
        candidate_physical=_snapshot(candidate.physical),
        clean_normalized=_snapshot(clean.normalized),
        candidate_normalized=_snapshot(encoded),
        clean_occupied=_snapshot(clean.occupied),
        candidate_occupied=_snapshot(candidate.occupied),
        clean_applicable=_snapshot(clean.applicable),
        candidate_applicable=_snapshot(candidate.applicable),
        flatten=bool(dataset.flatten),
    )
