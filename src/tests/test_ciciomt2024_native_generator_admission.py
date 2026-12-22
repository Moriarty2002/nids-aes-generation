"""Registered native release, qualified detector parity, and TCP evidence tests."""

from pathlib import Path

import numpy as np
import pytest
import torch

from ciciomt_evidence import capture
from ciciomt_evidence.clean_input import CleanCapture
from ciciomt_evidence.deepred_semantics import DeepRedLimits, deepred_method
from ciciomt_evidence.native_candidate import preflight_native_cohort
from ciciomt_evidence.raw_candidate import verify_changed_pcap
from ciciomt_evidence.tcp_semantics import (mirage_clean_profile_diagnostics,
                                            tantra_method)
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.provenance import _file_sha256
from evaluator.engine import (EvaluationEngine, NativeArtifact,
                              NativeGeneratorQualification,
                              _check_native_generator_qualification)
from models.wrapper import PyTorchModelWrapper
from workflow.detector_loading import load_registered_detector
from workflow.native_execution import diagnostic_tantra_delay
from test_ciciomt2024_curated_source import dataset_for, miniature
from test_ciciomt2024_registered_raw_validation import bound_test_source
from test_ciciomt2024_deepred_native_admission import changed_source
from test_ciciomt2024_native_physical_semantics import _mirage_pair, _tantra_source

pytestmark = pytest.mark.held_workstream


def _gate_and_target(dataset):
    stats = dataset.registered_normalization()
    return (UniversalConstraintGatekeeper(strict=True, normalization_mean=stats.mean,
                                          normalization_std=stats.std),
            PyTorchModelWrapper(torch.nn.Sequential(torch.nn.Flatten(),
                                                    torch.nn.Linear(120, 2))))


def test_ordinary_native_operational_scoring_requires_registered_generator(miniature, tmp_path):
    with dataset_for(miniature) as dataset:
        selected = bound_test_source(dataset)
        plan = preflight_native_cohort((selected,), deepred_method(DeepRedLimits()),
                                       scratch_dir=tmp_path)
        assert plan.ready
        candidate, _ = changed_source(selected, tmp_path)
        artifact = NativeArtifact(selected.sample_id, 'READY', candidate,
                                  _file_sha256(candidate))
        gate, target = _gate_and_target(dataset)
        with pytest.raises(ValueError, match='NATIVE_OPERATIONAL_GENERATOR_PROVENANCE_HOLD'):
            EvaluationEngine.run_registered_native(
                target_model=target, gatekeeper=gate, preflight=plan,
                artifacts=(artifact,), scratch_dir=tmp_path, diagnostic_only=False)
        checkpoint = tmp_path / 'generator.pt'
        expected = {'registered': 'fixture-training-v1'}
        torch.save({'artifact_provenance': expected,
                    'training_sample_ids': ['train-registered']}, checkpoint)
        qualification = NativeGeneratorQualification(
            'deepred', checkpoint, _file_sha256(checkpoint),
            expected, frozenset({'train-registered', 'another-train'}))
        completed = EvaluationEngine.run_registered_native(
            target_model=target, gatekeeper=gate, preflight=plan,
            artifacts=(artifact,), scratch_dir=tmp_path, diagnostic_only=False,
            generator_qualification=qualification)
        assert completed.status == 'COMPLETED'
        assert completed.output is not None
        assert completed.rows[0]['scored']
        assert completed.to_dict()['metrics']['asr'] is not None or (
            completed.to_dict()['metrics']['attack_eligible_sample_count'] == 0)
        # Editing the checkpoint after registration cannot authorize scoring.
        torch.save({'artifact_provenance': expected,
                    'training_sample_ids': ['test-leak']}, checkpoint)
        with pytest.raises(ValueError, match='NATIVE_REGISTERED_GENERATOR_IDENTITY_HOLD'):
            EvaluationEngine.run_registered_native(
                target_model=target, gatekeeper=gate, preflight=plan,
                artifacts=(artifact,), scratch_dir=tmp_path, diagnostic_only=False,
                generator_qualification=qualification)


def test_registered_native_generator_rejects_train_membership_forgeries(tmp_path):
    path = tmp_path / 'generator.pt'
    expected = {'split': 'registered-train'}
    torch.save({'artifact_provenance': expected, 'training_sample_ids': ['TEST']}, path)
    qualification = NativeGeneratorQualification('tantra', path, _file_sha256(path),
                                                 expected, frozenset({'TRAIN'}))
    with pytest.raises(ValueError, match='NATIVE_REGISTERED_TRAIN_MEMBERSHIP_HOLD'):
        _check_native_generator_qualification(qualification, 'tantra')
    with pytest.raises(ValueError, match='NATIVE_REGISTERED_GENERATOR_IDENTITY_HOLD'):
        _check_native_generator_qualification(qualification, 'mirage')


def test_detector_enabled_requires_registry_not_silent_native_none(tmp_path):
    class Model:
        def extract_features(self, *args, **kwargs):
            return np.ones((1, 2))

    class Store:
        def detector_path(self, target):
            return tmp_path / 'missing-detector.pt'
        def require(self, *args, **kwargs):
            raise ValueError('REGISTERED_DETECTOR_MISSING')

    cfg = {'detector': {'enabled': True, 'name': 'mahalanobis', 'params': {}}}
    with pytest.raises(ValueError, match='REGISTERED_DETECTOR_MISSING'):
        load_registered_detector(
            cfg=cfg, store=Store(), target_wrapper=Model(),
            target_ckpt=tmp_path / 'frozen.pt', target_meta={'split_manifest_sha256': 'x'},
            target_digest='a' * 64, target_seed=1, detector_seed=1,
            seed=1, target_norm=None,
            feature_names=('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL'))
    assert load_registered_detector(
        cfg={'detector': {'enabled': False}}, store=Store(),
        target_wrapper=Model(), target_ckpt=tmp_path / 'frozen.pt',
        target_meta={}, target_digest='a' * 64,
        target_seed=1, detector_seed=1, seed=1,
        target_norm=None, feature_names=('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')) == (None, None)


def test_mirage_source_reason_diagnostic_keeps_strict_support(tmp_path):
    before, _ = _mirage_pair(tmp_path)
    good = mirage_clean_profile_diagnostics(before)
    assert good['records'] == len(before.records)
    assert good['strict_profile_violations'] == {}
    original = (tmp_path / 'mirage-before.pcap').read_bytes()
    # Corrupt the captured TCP checksum without repairing the packet.
    raw = bytearray(original)
    first_record_frame_at = 24 + 16
    raw[first_record_frame_at + 14 + 20 + 16] ^= 0x40
    corrupted = capture.parse(bytes(raw), 'mirage-corrupted', 'source')
    details = mirage_clean_profile_diagnostics(corrupted)
    assert details['strict_profile_violations']['tcp_checksum_invalid'] == 1
    assert details['records'] == len(before.records)


def test_real_tantra_diagnostic_is_timestamp_only_and_model_noop(tmp_path):
    original = _tantra_source()
    ledger = capture.reconstruct(original)
    clean = CleanCapture(original.header, original, ledger,
                         tuple({'timestamp_us': r.exact_us} for r in original.records))
    path = tmp_path / 'changed-timing.pcap'
    digest = diagnostic_tantra_delay(clean, path)
    evidence = verify_changed_pcap(original, path, digest, scratch_dir=tmp_path,
                                   policy=tantra_method().policy)
    assert evidence.changed_raw and not evidence.changed_visible
    assert evidence.retimed_slots == (51,)
    changed = capture.parse(path.read_bytes(), 'changed-time', 'candidate')
    assert all(a.frame == b.frame and a.origlen == b.origlen
               for a, b in zip(original.records, changed.records, strict=True))
    assert all(original.records[i].ticks == changed.records[i].ticks for i in range(50))


def test_missing_registered_generator_has_zero_attempts_and_explicit_hold(miniature, tmp_path):
    with dataset_for(miniature) as dataset:
        selected = bound_test_source(dataset)
        plan = preflight_native_cohort((selected,), deepred_method(DeepRedLimits()),
                                       scratch_dir=tmp_path)
        class NeverQuery:
            def predict(self, *args, **kwargs):
                raise AssertionError('Generator HOLD must not query the frozen target')
        gate, _ = _gate_and_target(dataset)
        result = EvaluationEngine.run_registered_native(
            target_model=NeverQuery(), gatekeeper=gate,
            preflight=plan, scratch_dir=tmp_path,
            artifacts=(NativeArtifact(selected.sample_id, 'NOT_ATTEMPTED_GENERATOR_HOLD',
                                      reason='CHECKPOINT_NOT_REGISTERED'),))
        assert result.status == 'HOLD' and result.output is None
        assert result.to_dict()['attempted'] == result.to_dict()['scored'] == 0
        assert result.rows[0]['outcome'] == 'NOT_ATTEMPTED_GENERATOR_HOLD'
        assert result.rows[0]['reason'] == 'CHECKPOINT_NOT_REGISTERED'
