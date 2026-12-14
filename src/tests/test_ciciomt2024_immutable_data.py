"""Benign, model-free controls for registered clean data and representation validity.

No native generator, attack candidate, checkpoint, model, scoring or live data.
The inherited miniature fixture uses real Parquet when PyArrow is installed;
otherwise it explicitly substitutes a DataFrame for the Parquet read only.
"""
from copy import deepcopy
import hashlib
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from ciciomt_evidence import capture, pipeline
from ciciomt_evidence.barrier import require_action_release
from ciciomt_evidence.clean_input import selected_capture
from ciciomt_evidence.frozen import frozen
from ciciomt_evidence.source_view import CanonicalWindow, canonical_window
from constraints.ciciomt2024_numerical import canonical, field_decisions, qualify_numerical_contract
from constraints.rules import RuleSet
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.dual_representation import encode_normalized32
from core.exceptions import ConfigurationError
from core.packet_schema import CICIOMT2024_FIELDS as FIELDS, CICIOMT2024_PAD_VALUES, validate_clean_window
from data.ciciomt2024 import SequenceParquetDataset
from data.ciciomt2024_source import RegisteredData
from data.pcap_collection import sha
from evaluator.engine import EvaluationEngine
from fixtures.ciciomt2024 import capture as independent_capture, fixtures as f
from models.architectures.masking import prefix_valid_mask
from models.forward import forward_model
from test_ciciomt2024_curated_source import miniature, dataset_for
from test_ciciomt2024_evidence_pipeline import (make_fixture, envelope, STATS as EVIDENCE_STATS,
                                               STATS_PIN as EVIDENCE_STATS_PIN)
from core.registry import ATTACKS, DATASETS, discover_all
from workflow.calibrate_detector import _clean_admission
from workflow.evaluate import evaluate_attack_seed
from workflow.preflight import preflight_action


PAD = np.array([CICIOMT2024_PAD_VALUES[n] for n in FIELDS], dtype=np.float64)
STATS = b'{"mean":[60,1.5,0.25,8,2,32],"std":[16,2,0.5,4,2,16]}'
STATS_PIN = hashlib.sha256(STATS).hexdigest()


def inventory(root):
    """Content and pathname inventory; do not claim access-time preservation."""
    result = {}
    for path in sorted(root.rglob('*')):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            result[name] = ('symlink', os.readlink(path))
        elif path.is_file():
            result[name] = ('file', path.stat().st_size, sha(path))
        elif path.is_dir():
            result[name] = ('directory',)
    return result


def row_frame(rows):
    return pd.DataFrame([dict(zip(FIELDS, np.asarray(row, dtype=np.float64).T.tolist()),
                              FEAT_PAD=100-len(row)) for row in rows])


def parse_frame(frame, flatten=False):
    # Exercise the actual registered numeric parser/fit helper without creating
    # an unpinned Parquet registration. The real constructor is covered by the
    # inherited miniature fixture separately.
    dataset = SequenceParquetDataset.__new__(SequenceParquetDataset)
    dataset.registration = object()
    dataset.fields = FIELDS
    dataset.require_explicit_normalization = True
    dataset.strict_feat_pad = True
    dataset.feat_pad_column = 'FEAT_PAD'
    dataset.pad_values = dict(CICIOMT2024_PAD_VALUES)
    dataset.truncate = True
    dataset.flatten = flatten
    dataset.include_padding_indicator = False
    dataset.lengths = np.empty(len(frame), dtype=np.int64)
    dataset._labels = np.zeros(len(frame), dtype=np.int64)
    dataset._canonical, dataset.valid_mask = dataset._pad_sequences(frame)
    dataset._canonical_shape = dataset._canonical.shape
    return dataset


@pytest.mark.parametrize('flatten', [False, True])
def test_occupied_sentinels_zeros_train_only_and_forward32(flatten):
    frame = row_frame([[[40, 0, 0, -1, -1, 0]], [[40, 0, 0, 0, 0, 0]],
                       [[140, 0, 0, 300, 30, 200]]])
    dataset = parse_frame(frame, flatten)
    x = dataset._canonical
    mask = dataset.valid_mask
    assert dataset.lengths.tolist() == [1, 1, 1]
    assert mask[:, 0].all() and not mask[:, 1:].any()
    assert x[0, 0, 3:5].tolist() == [-1, -1]
    assert x[1, 0, 3:5].tolist() == [0, 0]
    assert np.array_equal(x[0, 1], PAD)
    raw = x.reshape(3, 120) if flatten else x
    stats = dataset._compute_normalization(raw[:2], valid_mask=mask[:2])
    train = x[:2][mask[:2]]
    expected_mean = train.mean(axis=0).astype(np.float32)
    expected_std = np.maximum(train.std(axis=0), 1e-12).astype(np.float32)
    assert expected_mean[3:5].tolist() == [-0.5, -0.5]
    assert expected_std[3:5].tolist() == [0.5, 0.5]
    np.testing.assert_array_equal(stats.mean[:6], expected_mean)
    np.testing.assert_array_equal(stats.std[:6], expected_std)
    seq = encode_normalized32(x, FIELDS, expected_mean, expected_std)
    normalized = encode_normalized32(raw, FIELDS, stats.mean, stats.std)
    expected = ((x - expected_mean.astype(np.float64)) / expected_std.astype(np.float64)).astype(np.float32)
    assert normalized.reshape(3, 20, 6).tobytes() == seq.tobytes() == expected.tobytes()
    # Same numeric coordinate at occupied UDP and padding; mask alone separates.
    assert seq[0, 0, 3] == seq[0, 1, 3]
    assert mask[0, 0] != mask[0, 1]
    with pytest.raises(ValueError, match='Boolean'):
        dataset._compute_normalization(raw[:2], valid_mask=mask[:2].astype(int))
    hole = mask[:2].copy(); hole[0, 0] = False; hole[0, 1] = True
    with pytest.raises(ValueError, match='prefix'):
        dataset._compute_normalization(raw[:2], valid_mask=hole)


@pytest.mark.parametrize('field,value,reason', [
    ('DIR', -1, 'INVALID_DIR'), ('WIN', -1, 'INVALID_WIN_FLG'),
    ('FLG', 512, 'INVALID_WIN_FLG'), ('TTL', 256, 'INVALID_TTL'),
    ('PL', 1.5, 'INVALID_PL'), ('IAT', -1, 'INVALID_IAT'),
    ('IAT', np.nan, 'Non-finite'), ('TTL', np.inf, 'Non-finite'),
    ('WIN', None, 'Malformed'), ('DIR', True, 'Malformed'),
])
def test_invalid_stored_suffix_is_not_silently_truncated(field, value, reason):
    frame = row_frame([[[40, 0, 0, 0, 0, 0]] * 30])
    values = frame.at[0, field].copy(); values[29] = value
    frame.at[0, field] = values
    with pytest.raises(ValueError, match=reason):
        parse_frame(frame)


@pytest.mark.parametrize('defect,reason', [
    ('empty', 'stored packet count'), ('missing', 'Malformed registered'),
    ('scalar', 'Malformed registered'), ('length', 'Inconsistent packet-array'),
    ('width', 'source width must be 100'), ('pad_null', 'Missing FEAT_PAD'),
])
def test_malformed_sequence_metadata(defect, reason):
    frame = row_frame([[[40, 0, 0, -1, -1, 0]]])
    if defect == 'empty':
        for name in FIELDS:
            frame.at[0, name] = []
        frame.at[0, 'FEAT_PAD'] = 100
    elif defect == 'missing':
        frame.at[0, 'WIN'] = None
    elif defect == 'scalar':
        frame.at[0, 'PL'] = 40.
    elif defect == 'length':
        frame.at[0, 'PL'] = [40., 40.]
    elif defect == 'width':
        frame.at[0, 'FEAT_PAD'] = 98
    elif defect == 'pad_null':
        frame.at[0, 'FEAT_PAD'] = np.nan
    with pytest.raises(ValueError, match=reason):
        parse_frame(frame)


@pytest.mark.parametrize('frame,win_flg,ttl,applicable', [
    (f.udp(ttl=0), [-1, -1], 0, [False, False, True]),
    (f.tcp(win=0, flags=0, ttl=0), [0, 0], 0, [True, True, True]),
    (f.ipv6(), [-1, -1], 0, [False, False, False]),
    (f.arp(), [-1, -1], 0, [False, False, False]),
])
def test_benign_decoded_protocol_and_independent_numerical_view(tmp_path, frame, win_flg, ttl, applicable):
    raw = f.pcap([(0, frame), (0, frame)])
    observed = capture.parse(raw, 'fixture:clean', 'source')
    ledger = capture.reconstruct(observed)
    assert capture.compare_frozen(observed, ledger, scratch_dir=str(tmp_path))['status'] == 'PASS'
    independent = independent_capture.reconstruct(independent_capture.parse(raw, 'fixture:clean', 'source'))
    flow, = ledger['flows']
    window = canonical_window(flow, STATS, STATS_PIN)
    validate_clean_window(window.physical, window.occupied, window.applicable)
    assert window.physical[0, 3:5].tolist() == win_flg
    assert window.physical[0, 5] == ttl
    assert window.physical[:2, 1].tolist() == [0, 0]
    assert window.occupied.tolist() == [True, True] + [False] * 18
    assert window.applicable[0, 3:].tolist() == applicable
    assert not window.applicable[2:].any()
    assert np.array_equal(window.physical[2], PAD)
    decision = qualify_numerical_contract(window.physical, window.normalized, window.occupied,
        statistics_bytes=STATS, statistics_pin=STATS_PIN, evidence=ledger,
        independent_evidence=canonical(independent), applicability=window.applicable)
    assert decision['decisions']['representation'] == 'PASS', decision['reasons']
    assert decision['real_admission'] == 'REAL_ADMISSION_HOLD'
    assert field_decisions(window.physical[window.occupied], None)['representation'] == 'HOLD'
    unsupported = field_decisions(window.physical[window.occupied], [99, 99])
    assert unsupported['representation'] == 'HOLD'
    assert unsupported['reasons'][-1]['code'] == 'UNSUPPORTED_PROTOCOL_EVIDENCE'
    for array in (window.physical, window.normalized, window.occupied, window.applicable):
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.setflags(write=True)
    # A writable derived copy never aliases any of the authoritative snapshots.
    derived = window.physical.copy(); derived[0, 0] += 1
    assert not np.shares_memory(derived, window.physical)
    assert window.physical[0, 0] == len(frame) - 14
    assert inventory(tmp_path) == {}


@pytest.mark.parametrize('defect,reason', [
    ('tcp_sentinel', 'CONTRADICTORY_PROTOCOL_APPLICABILITY'),
    ('dir', 'INVALID_DIR'), ('nan', 'NONFINITE_PHYSICAL'),
    ('mask_type', 'BOOLEAN_OCCUPANCY_REQUIRED'), ('mask_shape', 'BOOLEAN_OCCUPANCY_REQUIRED'),
    ('hole', 'NONPREFIX_OCCUPANCY'), ('app_type', 'BOOLEAN_APPLICABILITY_REQUIRED'),
    ('app_shape', 'BOOLEAN_APPLICABILITY_REQUIRED'), ('app_pad', 'PADDED_APPLICABILITY'),
    ('pad', 'NONCANONICAL_PADDING'), ('ttl', 'CONTRADICTORY_PROTOCOL_APPLICABILITY'),
])
def test_contradictory_clean_window_is_rejected(defect, reason):
    raw = f.pcap([(0, f.tcp(win=0, flags=0))])
    flow, = capture.reconstruct(capture.parse(raw, 'fixture:clean', 'source'))['flows']
    window = canonical_window(flow, STATS, STATS_PIN)
    physical, occupied, applicable = (v.copy() for v in (window.physical, window.occupied, window.applicable))
    if defect == 'tcp_sentinel': physical[0, 3:5] = -1
    elif defect == 'dir': physical[0, 2] = -1
    elif defect == 'nan': physical[0, 0] = np.nan
    elif defect == 'mask_type': occupied = occupied.astype(int)
    elif defect == 'mask_shape': occupied = occupied[:19]
    elif defect == 'hole': occupied[0] = False; occupied[1] = True
    elif defect == 'app_type': applicable = applicable.astype(int)
    elif defect == 'app_shape': applicable = applicable[:, :5]
    elif defect == 'app_pad': applicable[1, 0] = True
    elif defect == 'pad': physical[1, 0] = -0.
    elif defect == 'ttl': applicable[0, 5] = False
    with pytest.raises(ValueError, match=reason):
        validate_clean_window(physical, occupied, applicable)
    with pytest.raises(ValueError, match=reason):
        CanonicalWindow(physical, occupied, applicable, mean=np.zeros(6), std=np.ones(6))


def test_clean_reference_and_operational_profile_have_distinct_contracts():
    windows = []
    for frame in (f.udp(ttl=0), f.tcp(win=0, flags=0, ttl=0),
                  f.tcp(flags=256), f.tcp(padding=b"\0" * 1468)):
        raw = f.pcap([(0, frame)])
        cap = capture.parse(raw, 'fixture:clean', 'source')
        ledger = capture.reconstruct(cap)
        independent = independent_capture.reconstruct(independent_capture.parse(raw, 'fixture:clean', 'source'))
        flow, = ledger['flows']
        window = canonical_window(flow, STATS, STATS_PIN)
        validate_clean_window(window.physical, window.occupied, window.applicable)
        decision = qualify_numerical_contract(window.physical, window.normalized, window.occupied,
            statistics_bytes=STATS, statistics_pin=STATS_PIN, evidence=ledger,
            independent_evidence=canonical(independent), applicability=window.applicable)
        assert decision['decisions']['representation'] == 'PASS', decision['reasons']
        assert decision['decisions']['benchmark'] == ('PASS' if len(windows) < 2 else 'OUT_OF_PROFILE')
        assert decision['real_admission'] == 'REAL_ADMISSION_HOLD'
        windows.append(window)
    physical = np.stack([w.physical for w in windows])
    occupied = np.stack([w.occupied for w in windows])
    assert occupied[:, 0].all() and not occupied[:, 1:].any()
    assert physical[:2, 0, 3:5].tolist() == [[-1., -1.], [0., 0.]]
    assert physical[2, 0, 4] == 256.
    assert physical[3, 0, 0] == 1510.
    assert not windows[0].applicable[0, 3:5].any()
    assert windows[1].applicable[0, 3:5].all()
    assert windows[0].normalized[0, 3:5].tobytes() == windows[0].normalized[1, 3:5].tobytes()
    # The operational profile has no protocol applicability input. Keep its
    # original restrictions, rather than silently broadening it for these rows.
    accepted, violations = RuleSet.default().evaluate(physical, FIELDS, valid_mask=occupied)
    assert accepted.tolist() == [False, True, False, False]
    assert {v.message for v in violations} == {
        'WIN must be in [0, 65535]', 'FLG must preserve discrete integrity',
        'PL must preserve discrete integrity'}
    mean = np.array([60, 1.5, .25, 8, 2, 32], dtype=np.float64)
    std = np.array([16, 2, .5, 4, 2, 16], dtype=np.float64)
    normalized = np.stack([w.normalized for w in windows])
    # Exercise the actual registered numeric loading helper, including both
    # wider canonical observations, before encoding in either layout.
    frame = row_frame([w.physical[w.occupied] for w in windows])
    for flatten in (False, True):
        dataset = parse_frame(frame, flatten)
        assert dataset._canonical.tobytes() == physical.tobytes()
        assert dataset.valid_mask.tobytes() == occupied.tobytes()
        raw = dataset._canonical.reshape(4, 120) if flatten else dataset._canonical
        encoded = encode_normalized32(raw, FIELDS, mean, std)
        assert encoded.reshape(4, 20, 6).tobytes() == normalized.tobytes()
    # Explicitly selected historical generic profile remains independently
    # testable; ordinary CICIoMT gate use now requires source applicability.
    result = UniversalConstraintGatekeeper(rules=RuleSet.default(),
        normalization_mean=mean, normalization_std=std).validate(
        normalized, FIELDS, authoritative_physical=physical,
        original_physical=physical, valid_mask=occupied,
        source_applicable=np.stack([w.applicable for w in windows]))
    assert result.accepted.tolist() == accepted.tolist()
    # Lee calibration is separately HELD: an old numerical profile cannot
    # replace absent source-bound applicability after the common gate change.
    norm = SimpleNamespace(mean=mean, std=std)
    dataset = SimpleNamespace(pad_values=CICIOMT2024_PAD_VALUES)
    ranges = dict(WIN=(0., 65535.), TTL=(0., 255.), PL=(0., 1500.), IAT=(0., 1.e6))
    with pytest.raises(ConfigurationError, match='EVIDENCE_HOLD'):
        _clean_admission(physical[:1], norm, FIELDS, occupied[:1], dataset, ranges)



@pytest.mark.parametrize('defect,reason', [
    ('udp_applicable', 'CONTRADICTORY_PROTOCOL_APPLICABILITY'),
    ('tcp_sentinel', 'CONTRADICTORY_PROTOCOL_APPLICABILITY'),
    ('udp_zero', 'CONTRADICTORY_PROTOCOL_APPLICABILITY'),
    ('mixed_pair', 'INVALID_WIN_FLG'),
    ('mask_hole', 'NONPREFIX_OCCUPANCY'),
    ('pad_applicable', 'PADDED_APPLICABILITY'),
    ('ttl_nonapplicable', 'CONTRADICTORY_PROTOCOL_APPLICABILITY'),
    ('visible_count', 'VISIBLE_WINDOW_COUNT_MISMATCH'),
    ('visible_occupancy', 'VISIBLE_OCCUPANCY_MISMATCH'),
])
def test_canonical_source_view_enforces_clean_consistency(defect, reason):
    frame = f.tcp(win=0, flags=0) if defect == 'tcp_sentinel' else f.udp()
    cap = capture.parse(f.pcap([(0, frame)]), 'fixture:clean', 'source')
    flow, = capture.reconstruct(cap)['flows']
    canonical_window(flow, STATS, STATS_PIN)
    bad = deepcopy(flow)
    if defect == 'udp_applicable': bad['window_applicability'][0][3:5] = [True, True]
    elif defect == 'tcp_sentinel': bad['physical'][0][3:5] = [-1., -1.]
    elif defect == 'udp_zero': bad['physical'][0][3:5] = [0., 0.]
    elif defect == 'mixed_pair': bad['physical'][0][3] = 0.
    elif defect == 'mask_hole': bad['occupied'][:2] = [False, True]
    elif defect == 'pad_applicable': bad['window_applicability'][1][0] = True
    elif defect == 'ttl_nonapplicable': bad['window_applicability'][0][5] = False
    elif defect == 'visible_count': bad['visible'] = 2
    elif defect == 'visible_occupancy':
        bad['visible'] = 2; bad['physical'].append(PAD.tolist())
    with pytest.raises(capture.Hold, match=reason):
        canonical_window(bad, STATS, STATS_PIN)


def test_invalid_or_unsupported_frame_is_accounted_not_padding():
    raw = f.pcap([(0, f.udp()), (1, b'\x00' * 13), (2, f.MAC + b'\x88\xb5')])
    observed = capture.parse(raw, 'fixture:clean', 'source')
    ledger = capture.reconstruct(observed)
    assert ledger['issues'] == [1, 2]
    assert [ledger['entries'][i]['issue']['category'] for i in ledger['issues']] == ['malformed', 'unsupported']
    assert ledger['flows'][0]['members'] == [0]
    with pytest.raises(capture.Hold, match='INVALID_RECORD_GEOMETRY'):
        capture.parse(raw[:-1], 'fixture:clean', 'source')


def test_clean_view_rejects_numeric_masks_before_cast():
    flow, = capture.reconstruct(capture.parse(f.pcap([(0, f.udp())]), 'fixture:clean', 'source'))['flows']
    bad = deepcopy(flow); bad['occupied'][0] = 1
    # Mixed Boolean and integer must not acquire authority through coercion.
    with pytest.raises(capture.Hold, match='BOOLEAN_OCCUPANCY_REQUIRED'):
        canonical_window(bad, STATS, STATS_PIN)
    bad = deepcopy(flow); bad['window_applicability'][0][0] = 2
    with pytest.raises(capture.Hold, match='BOOLEAN_APPLICABILITY_REQUIRED'):
        canonical_window(bad, STATS, STATS_PIN)


@pytest.mark.parametrize('bad_value', [True, '0', None, [0], 10**400, 2**53 + 1])
def test_clean_view_rejects_noncanonical_measurement_tokens(bad_value):
    flow, = capture.reconstruct(capture.parse(f.pcap([(0, f.udp())]), 'fixture:clean', 'source'))['flows']
    flow['physical'][0][1] = bad_value
    with pytest.raises(capture.Hold, match='MALFORMED_PHYSICAL_MEASUREMENT'):
        canonical_window(flow, STATS, STATS_PIN)


@pytest.mark.parametrize('key, reason', [
    ('occupied', 'BOOLEAN_OCCUPANCY_REQUIRED'),
    ('window_applicability', 'BOOLEAN_APPLICABILITY_REQUIRED'),
])
def test_clean_view_rejects_ragged_masks(key, reason):
    flow, = capture.reconstruct(capture.parse(f.pcap([(0, f.udp())]), 'fixture:clean', 'source'))['flows']
    flow[key][0] = [True, True] if key == 'occupied' else [True]
    with pytest.raises(capture.Hold, match=reason):
        canonical_window(flow, STATS, STATS_PIN)


def test_canonical_window_owns_forward32_construction():
    flow, = capture.reconstruct(capture.parse(f.pcap([(0, f.udp())]), 'fixture:clean', 'source'))['flows']
    checked = canonical_window(flow, STATS, STATS_PIN)
    mean = np.array([60, 1.5, .25, 8, 2, 32], dtype=np.float32)
    std = np.array([16, 2, .5, 4, 2, 16], dtype=np.float32)
    physical, occupied, applicable = (v.copy() for v in (checked.physical, checked.occupied, checked.applicable))
    for mu, sigma in ((mean, std), (np.tile(mean, 20), np.tile(std, 20))):
        window = CanonicalWindow(physical, occupied, applicable, mean=mu, std=sigma)
        assert window.receipt() == checked.receipt()
        for original, snapshot in zip((physical, occupied, applicable),
                                      (window.physical, window.occupied, window.applicable)):
            assert not np.shares_memory(original, snapshot)
        assert window.normalized.dtype == np.float32
        assert not window.normalized.flags.writeable
    with pytest.raises(ValueError, match='CLEAN_STATISTICS_REQUIRED'):
        CanonicalWindow(physical, occupied, applicable, mean=None, std=None)
    with pytest.raises(ValueError, match='PHYSICAL64_LAYOUT'):
        CanonicalWindow(physical.astype(np.float32), occupied, applicable, mean=mean, std=std)
    # No externally supplied normalized array can bypass the forward encoder.
    with pytest.raises(TypeError):
        CanonicalWindow(physical, occupied, applicable, mean=mean, std=std,
                        normalized=np.zeros((20, 6), dtype=np.float32))


@pytest.mark.parametrize('flatten', [False, True])
def test_registered_readonly_arrays_and_source_inventory(miniature, tmp_path, flatten):
    root, _, _, _ = miniature
    scratch = tmp_path / 'scratch'; scratch.mkdir()
    source_alias = tmp_path / 'source-link'; source_alias.symlink_to(root, target_is_directory=True)
    hardlink = tmp_path / 'original-alias.pcap'; os.link(root / 'shard-0.pcap', hardlink)
    assert hardlink.samefile(root / 'shard-0.pcap')
    before = inventory(root)
    hardlink_hash = sha(hardlink)
    with dataset_for(miniature, flatten=flatten) as dataset:
        raw, _ = dataset.raw_arrays()
        normalized, _ = dataset.normalized_arrays()
        assert not np.shares_memory(raw, normalized)
        for array in (raw, dataset.valid_mask, dataset.lengths):
            assert not array.flags.writeable
            with pytest.raises(ValueError): array.setflags(write=True)
        flow = dataset.raw_traffic[0]
        clean = selected_capture(flow, scratch_dir=scratch)
        assert len(clean.occurrences) == 105 and len(clean.observed.records) == 105
        assert clean.raw == clean.observed.header + b''.join(
            bytes.fromhex(o['record_header']) + r.frame for o, r in zip(clean.occurrences, clean.observed.records))
        assert flow.canonical_window().physical.tobytes() == raw[0].reshape(20, 6).tobytes()
        reader = flow.source.collection
        assert not reader.offsets.flags.writeable and not reader.index.flags.writeable
        for pair in reader.opened.values():
            assert not pair[0].writable() and not pair[1].writable()
        assert reader.db.execute('PRAGMA query_only').fetchone()[0] == 1
        for path, reason in ((root, 'SCRATCH_INSIDE'), (source_alias, 'SCRATCH_INSIDE'),
                             (hardlink, 'EXPLICIT_SCRATCH'), (Path('relative'), 'EXPLICIT_SCRATCH')):
            with pytest.raises(capture.Hold, match=reason): selected_capture(flow, scratch_dir=path)
        assert inventory(scratch) == {}
        assert inventory(root) == before
    assert reader.closed
    assert inventory(root) == before and sha(hardlink) == hardlink_hash


def test_external_scratch_checks_every_known_root(tmp_path):
    first = tmp_path / 'first'; first.mkdir()
    second = tmp_path / 'second'; second.mkdir()
    external = tmp_path / 'external'; external.mkdir()
    alias = tmp_path / 'alias'; alias.symlink_to(second, target_is_directory=True)
    assert capture.external_scratch(external, registered_roots=(first, second)) == external
    for directory in (first, second, alias):
        with pytest.raises(capture.Hold, match='SCRATCH_INSIDE_REGISTERED_COLLECTION'):
            capture.external_scratch(directory, registered_roots=(first, second))
    assert not list(first.iterdir()) and not list(second.iterdir())


def test_fixture_review_respects_configured_registered_root(tmp_path, monkeypatch):
    root = tmp_path / 'registered'; root.mkdir()
    scratch = tmp_path / 'scratch'; scratch.mkdir()
    before = root.stat().st_mtime_ns
    monkeypatch.setenv('CICIOMT2024_ROOT', str(root))
    monkeypatch.setenv('TMPDIR', str(root))
    monkeypatch.setattr(tempfile, 'tempdir', str(root))
    plan, observed, independent = make_fixture()
    options = dict(fixture_statistics=(EVIDENCE_STATS, EVIDENCE_STATS_PIN))
    args = ([plan], [(plan.attempt_id, observed)], {plan.attempt_id: independent})
    held = pipeline.review_attempts(*args, **options)['rows'][0]
    assert held['outcome'] == 'EVIDENCE_HOLD'
    assert held['reasons'] == ['SCRATCH_INSIDE_REGISTERED_COLLECTION']
    result = pipeline.review_attempts(*args, scratch_dir=scratch, **options)
    assert result['rows'][0]['outcome'] == 'NO_OP', result['rows'][0]['reasons']
    assert result['actual_eligible'] == result['scored'] == 0
    assert not list(root.iterdir()) and root.stat().st_mtime_ns == before
    assert not list(scratch.iterdir())


def test_frozen_spill_cleanup_on_read_error(tmp_path):
    source = tmp_path / 'source'; source.mkdir()
    scratch = tmp_path / 'scratch'; scratch.mkdir()
    raw = f.pcap([(i, f.udp()) for i in range(300)])
    path = source / 'benign.pcap'; path.write_bytes(raw)
    before = inventory(source)
    observed = capture.read_authorized(path, sha(path), 'fixture:clean', 'source')
    ledger = capture.reconstruct(observed)
    def interrupted():
        for r in observed.records[:258]:
            yield frozen.Frame(r.canonical_us, r.ordinal, r.frame)
        raise ValueError('controlled source iterator failure')
    with pytest.raises(ValueError, match='controlled source iterator failure'):
        capture.compare_frozen(observed, ledger, frames=interrupted(), scratch_dir=str(scratch))
    assert inventory(scratch) == {}
    assert inventory(source) == before


@pytest.mark.parametrize('mode', ['success_default', 'success_explicit', 'unsafe_default',
                                  'unsafe_explicit', 'interrupt_source', 'interrupt_candidate'])
def test_registered_evidence_scratch_never_touches_source(miniature, tmp_path, monkeypatch, mode):
    root, _, _, _ = miniature
    scratch = tmp_path / 'scratch'; scratch.mkdir()
    with dataset_for(miniature) as dataset:
        flow = dataset.raw_traffic[0]
        _, binding = flow.normalization_binding()
        rows = [(r[3], r[-1]) for r in flow.iter_records()]
        # Unchanged benign context only; enough records for the frozen sorter
        # to write a chunk during both independent no-op comparisons.
        rows += [(rows[-1][0] + i + 1, f.udp(src=f.C, dst=f.D)) for i in range(170)]
        plan, observed, independent = make_fixture(rows=rows, endpoint=(f.A, 1000))
        context = dict(independent.expected_context,
                       scope='fixture:registered-source:' + flow.sample_id,
                       normalization_sha256=binding['normalization_sha256'],
                       split_sha256=binding['split_manifest_hash'])
        reg, bundle = envelope(context)
        independent = replace(independent, registration_bytes=reg, registration_sha256=capture.digest(reg),
                              expected_context=context)
        observed = replace(observed, metadata_bundle=bundle)
        before = inventory(root)
        # Directory mtimes detect transient creations even if later removed.
        def times():
            return {str(p): p.stat().st_mtime_ns for p in (root, *root.rglob('*'))}
        before_times = times()
        # Simulate both a cached unsafe tempfile default and (for explicit
        # selection/rejection controls) an unsafe environment default.
        monkeypatch.setattr(tempfile, 'tempdir', str(root))
        monkeypatch.setenv('TMPDIR', str(scratch if mode == 'success_default' else root))
        created = []
        mkdtemp = tempfile.mkdtemp
        def tracked(suffix=None, prefix=None, dir=None):
            assert dir is not None, 'implicit tempfile directory'
            assert Path(dir).resolve() == scratch
            path = mkdtemp(suffix=suffix, prefix=prefix, dir=dir)
            created.append(Path(path))
            return path
        monkeypatch.setattr(tempfile, 'mkdtemp', tracked)
        write = frozen._write_chunk
        spills = []
        def tracked_write(path, frames):
            assert Path(path).resolve().is_relative_to(scratch)
            write(path, frames)
            spills.append(Path(path))
            if ((mode == 'interrupt_source' and len(spills) == 1) or
                    (mode == 'interrupt_candidate' and len(spills) == 3)):
                raise ValueError('controlled spill interruption')
        monkeypatch.setattr(frozen, '_write_chunk', tracked_write)
        options = dict(registered_sources={plan.attempt_id: flow})
        if mode in ('success_explicit', 'unsafe_explicit', 'interrupt_source', 'interrupt_candidate'):
            options['scratch_dir'] = root if mode == 'unsafe_explicit' else scratch
        registry = {plan.attempt_id: independent}
        if mode in ('success_explicit', 'interrupt_candidate'):
            result = EvaluationEngine.review_ciciomt_result_batch(
                [plan], [plan.attempt_id], observed.attack_result,
                {plan.attempt_id: observed.metadata_bundle}, registry, **options)
        else:
            result = EvaluationEngine.review_ciciomt_attempts(
                [plan], [(plan.attempt_id, observed)], registry, **options)
        row, = result['rows']
        assert result['attempted'] == sum(result['outcomes'].values()) == 1
        assert result['actual_eligible'] == result['scored'] == 0
        assert result['gates']['real_admission'] == 'REAL_ADMISSION_HOLD'
        if mode.startswith('unsafe'):
            assert row['outcome'] == 'EVIDENCE_HOLD'
            assert row['reasons'] == ['SCRATCH_INSIDE_REGISTERED_COLLECTION']
            assert not created and not spills
        elif mode.startswith('interrupt'):
            assert row['outcome'] == 'EVIDENCE_HOLD'
            assert row['reasons'] == ['controlled spill interruption']
            assert len(created) == (2 if mode == 'interrupt_source' else 3)
            assert len(spills) == (1 if mode == 'interrupt_source' else 3)
        else:
            assert row['outcome'] == 'NO_OP', row['reasons']
            assert len(created) == 3 and len(spills) == 4
            assert row['source_numerical']['decisions']['representation'] == 'PASS'
            assert row['numerical']['decisions']['representation'] == 'PASS'
        assert not any(p.exists() for p in created + spills)
        assert inventory(scratch) == {}
        assert inventory(root) == before and times() == before_times


def test_split_output_alias_and_collision_rejected(miniature, tmp_path):
    root, _, pins, _ = miniature
    before = inventory(root)
    alias = tmp_path / 'root-alias'; alias.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError, match='outside immutable collection'):
        RegisteredData(root, 42, artifact_root=alias, prepare=True)
    with pytest.raises(ValueError, match='outside immutable collection'):
        RegisteredData(root, 42, artifact_root=root / 'new', prepare=True)
    external = tmp_path / 'artifacts'; parent = external / pins['dataset_manifest_sha256']; parent.mkdir(parents=True)
    collision = parent / 'seed-42'; os.link(root / 'shard-0.pcap', collision)
    h = sha(collision)
    with pytest.raises(ValueError, match='already exists'):
        RegisteredData(root, 42, artifact_root=external, prepare=True)
    assert inventory(root) == before and sha(collision) == h


def test_mask_preparation_rejects_nonbinary_without_calling_model():
    x = torch.zeros((1, 20, 6), dtype=torch.float32)
    mask = torch.zeros((1, 20), dtype=torch.bool); mask[0, :2] = True
    valid, lengths = prefix_valid_mask(x, mask)
    assert torch.equal(valid, mask) and lengths.tolist() == [2]
    numeric = mask.to(torch.float32); numeric[0, 0] = 2
    with pytest.raises(ValueError, match='exact binary'):
        prefix_valid_mask(x, numeric)
    class Forbidden:
        def forward(self, x, valid_mask=None):
            raise AssertionError('No model call allowed')
    with pytest.raises(ValueError, match='exact binary'):
        forward_model(Forbidden(), x, numeric)
    hole = mask.clone(); hole[0, 0] = False
    with pytest.raises(ValueError, match='contiguous'):
        prefix_valid_mask(x, hole)


@pytest.mark.parametrize('name,fields', [('ciciomt2024', ()), ('other', FIELDS), ('ciciot2023', ('x', 'y'))])
def test_retired_preprocessing_denied(name, fields):
    with pytest.raises(ConfigurationError, match='REGISTERED_PHYSICAL_PREPROCESSING_HOLD'):
        require_action_release(name, 'preprocess', fields)
    for action in ('evaluate_attack', 'train_attack', 'train_nids'):
        require_action_release('ciciomt2024', action)
    for action in ('evaluate_distribution_stress', 'calibrate_detector'):
        with pytest.raises(ConfigurationError, match='DEFERRED_WORKSTREAM'):
            require_action_release('ciciomt2024', action)


@pytest.mark.parametrize('attack', ['deepred', 'mirage', 'tantra', 'problem_space_dummy'])
def test_no_operational_raw_capture_adapter(attack):
    discover_all()
    assert 'offline_pcap_study' not in DATASETS.names()
    assert attack in ATTACKS.names()
    with pytest.raises(ConfigurationError, match='PROBLEM_SPACE_HOLD: no maintained operational raw-capture adapter'):
        evaluate_attack_seed(config={'dataset': {'name': 'ciciot2023'}, 'attack': {'name': attack}},
                             seed=1, gpu='forbidden')
    with pytest.raises(ConfigurationError, match='PROBLEM_SPACE_HOLD: no maintained operational raw-capture adapter'):
        preflight_action(None, {'dataset': {'name': 'ciciot2023'}, 'attack': {'name': attack}},
                         'evaluate_attack', [1])
