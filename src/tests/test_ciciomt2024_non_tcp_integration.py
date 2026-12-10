"""Bounded controls for held callers and incomplete-run provenance (no models)."""

from types import SimpleNamespace

import numpy as np
import pytest

from core.exceptions import ConfigurationError
from core.packet_schema import CICIOMT2024_FIELDS, CICIOMT2024_PAD_VALUES
from core.dual_representation import encode_normalized32
from evaluator.engine import _incomplete_preflight_disposition
from workflow.calibrate_detector import _admit_pair, _clean_admission
from defenses.empirical_at import _run_empirical_at


NAMES = CICIOMT2024_FIELDS


def clean_udp():
    pad = np.array([CICIOMT2024_PAD_VALUES[name] for name in NAMES], dtype=np.float64)
    x = np.broadcast_to(pad, (1, 20, 6)).copy()
    x[0, 0] = [100., 0., 0., -1., -1., 64.]
    mask = np.zeros((1, 20), dtype=np.bool_)
    mask[:, 0] = True
    return x, mask


def test_incomplete_preflight_records_all_selected_rows_without_false_attempts():
    with pytest.raises(ConfigurationError, match='INCOMPLETE_RUN') as held:
        _incomplete_preflight_disposition(
            selected_count=4,
            unsupported=[(1, 'source-1', 'physical_range:PL:packet0:allowed=0..50'),
                         (3, 'source-3', 'normalized_box:WIN:packet0')],
        )
    message = str(held.value)
    assert 'selected=4' in message
    assert 'unsupported=2' in message
    assert 'not_attempted_other=2' in message
    assert 'row=1 id=source-1' in message
    assert 'row=3 id=source-3' in message
    assert 'attempted=0' in message
    assert 'scored=0' in message
    assert 'no ASR' in message
    assert 'NOT_ATTEMPTED_INCOMPLETE_RUN' in message
    assert 'row=0' not in message


def test_empty_preflight_does_not_hold():
    assert _incomplete_preflight_disposition(selected_count=2, unsupported=[]) is None


def test_lee_clean_admission_missing_mask_is_evidence_hold():
    x, mask = clean_udp()
    norm = SimpleNamespace(mean=np.zeros(6), std=np.ones(6))
    with pytest.raises(ConfigurationError, match='EVIDENCE_HOLD'):
        _clean_admission(x, norm, NAMES, mask, SimpleNamespace(), {})


def test_lee_pair_admission_propagates_evidence_hold_not_gate_rejected():
    x, mask = clean_udp()
    norm = SimpleNamespace(mean=np.zeros(6), std=np.ones(6))
    with pytest.raises(ConfigurationError, match='EVIDENCE_HOLD'):
        _admit_pair(x, x.copy(), (20, 6), norm, norm, NAMES, mask,
                    SimpleNamespace(), ('DIR', 'FLG'), {}, None)


def test_eat_canonical_entry_holds_before_any_training():
    # Deliberately pass no model/training fixtures. The EAT source-evidence
    # guard must stop before touching any of them.
    args = dict(eat_cfg={}, x_tensor=None, y_np=None, train_idx=None, val_idx=None,
                valid_mask_full=None, feature_names=NAMES, normalization=None,
                num_classes=2, device=None, seed=1, checkpoint_dir=None,
                logger=None, x_physical=None, sample_ids=(), split_manifest=None,
                class_mapping={}, seed_roles={})
    with pytest.raises(ConfigurationError, match='EVIDENCE_HOLD'):
        _run_empirical_at(**args)


def test_original_canonical_invalid_is_not_an_evidence_hold():
    from constraints.gatekeeper import UniversalConstraintGatekeeper
    x, mask = clean_udp()
    applicable = np.zeros((1, 20, 6), dtype=np.bool_)
    applicable[0, 0, :3] = True
    applicable[0, 0, 5] = True
    x[0, 0, 0] = -1.  # independently malformed occupied packet length
    with pytest.raises(ValueError, match='CANONICAL_INVALID.*INVALID_PL'):
        UniversalConstraintGatekeeper().validate(
            encode_normalized32(x, NAMES, None, None), NAMES,
            authoritative_physical=x, original_physical=x,
            valid_mask=mask, source_applicable=applicable)


def test_contradictory_detached_applicability_is_a_hold_not_source_invalidity():
    from constraints.gatekeeper import UniversalConstraintGatekeeper
    x, mask = clean_udp()
    applicable = np.zeros((1, 20, 6), dtype=np.bool_)
    applicable[0, 0, :] = True  # forged TCP applicability for genuine UDP -1
    with pytest.raises(ValueError, match='EVIDENCE_HOLD.*CONTRADICTORY_PROTOCOL_APPLICABILITY'):
        UniversalConstraintGatekeeper().validate(
            encode_normalized32(x, NAMES, None, None), NAMES,
            authoritative_physical=x, original_physical=x,
            valid_mask=mask, source_applicable=applicable)


@pytest.mark.parametrize('defense_mode', ['empirical_at', 'pgd', 'trades'])
def test_held_adversarial_defense_entry_precedes_device_or_model(monkeypatch, defense_mode):
    import workflow.train as training

    # Test-only release stub reaches the *additional* applicability guard. If
    # that guard regresses, the sentinel stops before any device/model work.
    monkeypatch.setattr(training, 'require_config_release', lambda cfg: None)
    monkeypatch.setattr(training, 'configure_process_device',
                        lambda gpu: pytest.fail('DEVICE_OR_MODEL_ENTRY_REACHED'))
    config = {'dataset': {'name': 'ciciomt2024'},
              'model': {'training': {'defense_mode': defense_mode}}}
    with pytest.raises(ConfigurationError, match='EVIDENCE_HOLD.*applicability'):
        training.train_nids_seed(config=config, seed=1, gpu='cpu')


def test_held_lee_entry_precedes_device_or_model(monkeypatch):
    import workflow.calibrate_detector as calibration

    monkeypatch.setattr(calibration, 'require_config_release', lambda cfg: None)
    monkeypatch.setattr(calibration, 'configure_process_device',
                        lambda gpu: pytest.fail('DEVICE_OR_MODEL_ENTRY_REACHED'))
    with pytest.raises(ConfigurationError, match='EVIDENCE_HOLD.*applicability'):
        calibration.calibrate_detector_seed(
            config={'dataset': {'name': 'ciciomt2024'}}, seed=1, gpu='cpu')


def test_hard_linf_rejects_unregistered_seventh_feature_without_legacy_fallback():
    from attacks._physical_linf_finalizer import validate_config
    from test_ciciomt2024_non_tcp_complete import _NeverRunGenerator

    method = _NeverRunGenerator(
        feature_names=NAMES + ('FEAT_PAD_MASK',),
        immutable_features=('DIR', 'FLG', 'FEAT_PAD_MASK'),
        physical_finalizer='hard_linf_budget_aware',
        clip_ranges={'PL': (0., 1500.), 'IAT': (0., 1e6),
                     'WIN': (0., 65535.), 'TTL': (0., 255.)},
    )
    with pytest.raises(ValueError, match='fixed CICIoMT field schema'):
        validate_config(method)
