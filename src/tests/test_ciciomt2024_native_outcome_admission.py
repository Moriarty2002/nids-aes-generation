"""Final bounded native accounting and protocol-classification regressions."""

import numpy as np
import pytest
import torch

from ciciomt_evidence import capture
from ciciomt_evidence.clean_input import selected_capture
from ciciomt_evidence.deepred_semantics import DeepRedLimits, deepred_method
from ciciomt_evidence.native_candidate import preflight_native_cohort
from ciciomt_evidence.tcp_semantics import mirage_clean_profile_diagnostics
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.provenance import _file_sha256
from evaluator.engine import EvaluationEngine, NativeArtifact
from models.wrapper import PyTorchModelWrapper
from test_ciciomt2024_curated_source import dataset_for, miniature
from test_ciciomt2024_deepred_native_admission import changed_source
from test_ciciomt2024_registered_raw_validation import bound_test_source
from workflow.native_support import spread_nonbenign_test_rows

pytestmark = pytest.mark.held_workstream


def _scoring_environment(dataset):
    stats = dataset.registered_normalization()
    gate = UniversalConstraintGatekeeper(strict=True, normalization_mean=stats.mean,
                                         normalization_std=stats.std)
    target = PyTorchModelWrapper(torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(120, 2)))
    return gate, target


def test_mirage_diagnostic_labels_short_valid_udp_as_unsupported_protocol(
    miniature, tmp_path,
):
    with dataset_for(miniature) as dataset:
        clean = selected_capture(dataset.raw_traffic[0], scratch_dir=tmp_path)
        reasons = mirage_clean_profile_diagnostics(clean.observed)['strict_profile_violations']
        assert reasons['non_tcp_protocol'] == len(clean.observed.records)
        assert 'ipv4_total_length_invalid' not in reasons
        assert 'tcp_header_incomplete' not in reasons


def test_source_only_spread_preserves_predeclared_population():
    labels = np.asarray([0, 7, 0, 1, 7, 0, 2, 1, 0, 6, 0, 8], dtype=np.int64)
    rows, population = spread_nonbenign_test_rows(labels, tuple(range(len(labels))), 4)
    assert rows == (1, 4, 7, 11)
    assert population == 7
    assert len(set(rows)) == 4
    assert all(labels[row] != 0 for row in rows)


def test_completed_diagnostic_ledger_never_invents_attack_success(miniature, tmp_path):
    with dataset_for(miniature) as dataset:
        selected = bound_test_source(dataset)
        preflight = preflight_native_cohort((selected,), deepred_method(DeepRedLimits()),
                                            scratch_dir=tmp_path)
        assert preflight.ready
        changed_path, _ = changed_source(selected, tmp_path)
        gate, target = _scoring_environment(dataset)
        result = EvaluationEngine.run_registered_native(
            target_model=target, gatekeeper=gate, preflight=preflight,
            artifacts=(NativeArtifact(selected.sample_id, 'READY', changed_path,
                                      _file_sha256(changed_path)),),
            scratch_dir=tmp_path, diagnostic_only=True)
        receipt = result.to_dict()
        assert receipt['status'] == 'DIAGNOSTIC_COMPLETED'
        assert receipt['selected_count'] == receipt['attempted'] == 1
        assert receipt['accepted'] == receipt['scored'] == 1
        assert receipt['changed_raw_accepted'] == 1
        assert receipt['preflight_held'] == receipt['raw_rejected'] == 0
        assert receipt['target_eligible'] in (0, 1)
        assert receipt['eligible_scored'] == receipt['target_eligible']
        assert receipt['target_evasions'] is None
        assert receipt['metrics']['asr'] is None
        assert receipt['rows'][0]['target_evasion'] is None
        assert sum(receipt['outcome_counts'].values()) == receipt['selected_count']
        assert receipt['rows'][0]['outcome'] in (
            'ACCEPTED_SCORED', 'CHANGED_RAW_BUT_MODEL_NO_OP',
            'DIAGNOSTIC_TARGET_LABEL_REACHED')


def test_incomplete_atomic_run_has_unknown_target_denominator(miniature, tmp_path):
    with dataset_for(miniature) as dataset:
        selected = bound_test_source(dataset)
        preflight = preflight_native_cohort((selected,), deepred_method(DeepRedLimits()),
                                            scratch_dir=tmp_path)
        gate, _ = _scoring_environment(dataset)

        class NeverQuery:
            def predict(self, *args, **kwargs):
                raise AssertionError('Atomic HOLD must not query target')

        result = EvaluationEngine.run_registered_native(
            target_model=NeverQuery(), gatekeeper=gate, preflight=preflight,
            artifacts=(NativeArtifact(selected.sample_id, 'NOT_ATTEMPTED_GENERATOR_HOLD',
                                      reason='NATIVE_CHECKPOINT_NOT_REGISTERED'),),
            scratch_dir=tmp_path)
        receipt = result.to_dict()
        assert receipt['status'] == 'HOLD'
        assert receipt['attempted'] == receipt['accepted'] == receipt['scored'] == 0
        assert receipt['target_eligible'] is None
        assert receipt['eligible_scored'] is None
        assert receipt['target_evasions'] is None
        assert receipt['outcome_counts'] == {'NOT_ATTEMPTED_GENERATOR_HOLD': 1}
        assert receipt['rows'][0]['target_eligible'] is None
        assert receipt['metrics'] is None
