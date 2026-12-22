"""Synthetic production metric assembly contracts, not method-feasibility evidence.

No capture, TRAIN/TEST dataset, generator checkpoint or target checkpoint is used.
All real native admission is stubbed only inside these tests to examine the
production source-outcome accounting after a *hypothetical* admitted candidate.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from ciciomt_evidence.native_candidate import NativeCohortPreflight
from evaluator import engine
from evaluator.logger import ExperimentReporter
from evaluator.statistical import aggregate_by_seed


TRUTH = np.array([1, 1, 1, 1, 1, 0, 2], dtype=np.int64)
CLEAN = np.array([1, 1, 1, 1, 0, 0, 2], dtype=np.int64)
ACCEPTED = np.array([True, True, True, False, True, True, True])
SCORED = ACCEPTED.copy()
CANDIDATE = np.array([1, 2, 0, -1, 0, 0, 0], dtype=np.int64)


def test_source_outcome_actual_production_calculation():
    m = engine._source_outcome_metrics(
        TRUTH, CLEAN, CANDIDATE, ACCEPTED, SCORED,
        class_labels=[0, 1, 2], class_names=None,
        benign_label=0, target_label=None,
    )
    assert m['attack_eligible_sample_count'] == 5
    assert m['feasible_eligible_sample_count'] == 4
    assert m['successful_sample_count'] == 2
    assert m['asr'] == pytest.approx(2/5)
    assert m['asr_conditional_on_feasibility'] == pytest.approx(2/4)
    assert m['realizability_rate_eligible'] == pytest.approx(4/5)
    assert m['other_attack_misclassification_count'] == 1
    assert m['other_attack_misclassification_rate'] == pytest.approx(1/5)
    assert m['other_attack_misclassification_rate_conditional_on_feasibility'] == pytest.approx(1/4)
    assert m['any_class_misclassification_count'] == 3
    assert m['any_class_misclassification_rate'] == pytest.approx(3/5)
    assert m['any_class_misclassification_rate_conditional_on_feasibility'] == pytest.approx(3/4)
    assert m['any_class_misclassification_count'] == (m['other_attack_misclassification_count']
                                                       + m['successful_sample_count'])
    assert m['asr_eligible_count_class_1'] == 4
    assert m['asr_feasible_eligible_count_class_1'] == 3
    assert m['asr_success_count_class_1'] == 1
    assert m['asr_class_1'] == pytest.approx(1/4)
    assert m['other_attack_misclassification_count_class_1'] == 1
    assert m['asr_eligible_count_class_2'] == 1
    assert m['asr_success_count_class_2'] == 1
    assert m['asr_class_2'] == 1.0
    assert np.isnan(m['asr_class_0'])


def test_all_rejected_and_empty_eligibility_are_not_zero_division_fabrications():
    rejected = engine._source_outcome_metrics(
        [1, 2], [1, 2], [-1, -1], [False, False], [False, False],
        class_labels=[0, 1, 2], class_names=None, benign_label=0, target_label=None)
    assert rejected['asr'] == 0.0
    assert rejected['asr_class_1'] == 0.0
    assert rejected['asr_class_2'] == 0.0
    assert rejected['any_class_misclassification_count'] == 0.0
    assert np.isnan(rejected['asr_conditional_on_feasibility'])
    assert np.isnan(rejected['any_class_misclassification_rate_conditional_on_feasibility'])

    no_eligible = engine._source_outcome_metrics(
        [1], [0], [0], [True], [True],
        class_labels=[0, 1], class_names=None, benign_label=0, target_label=None)
    assert no_eligible['successful_sample_count'] == 0
    assert np.isnan(no_eligible['asr'])
    assert np.isnan(no_eligible['other_attack_misclassification_rate'])


def test_incomplete_accepted_scoring_and_nontarget_semantics_fail_closed():
    with pytest.raises(ValueError, match='INCOMPLETE_ADMITTED_SCORING'):
        engine._source_outcome_metrics(
            [1], [1], [-1], [True], [False],
            class_labels=[0, 1], class_names=None, benign_label=0, target_label=None)
    with pytest.raises(ValueError, match='MISSING_ADMITTED_PREDICTION'):
        engine._source_outcome_metrics(
            [1], [1], [-1], [True], [True],
            class_labels=[0, 1], class_names=None, benign_label=0, target_label=None)
    m = engine._source_outcome_metrics(
        [1, 1], [1, 1], [2, 0], [True, True], [True, True],
        class_labels=[0, 1, 2], class_names=None, benign_label=0, target_label=2)
    assert m['asr'] == 0.5
    assert m['any_class_misclassification_count'] == 2
    assert 'other_attack_misclassification_count' not in m


def _native_test_run(tmp_path, monkeypatch, truth, clean, candidates, accepted, diagnostic_only=False):
    """Use the real native cohort metric assembly, with fake physical admittance.

    This is not a test of generator provenance or physical feasibility: both
    remain independently enforced in real executions.
    """
    monkeypatch.setattr(engine, '_check_native_generator_qualification',
                        lambda *_args, **_kw: None)

    class Source:
        def __init__(self, index):
            self.index = index
            self.source = SimpleNamespace(dataset=lambda: SimpleNamespace(flatten=False))

        def canonical_window(self):
            data = np.zeros((20, 6), dtype=np.float32)
            data[0, 0] = self.index
            occupied = np.ones(20, dtype=bool)
            return SimpleNamespace(normalized=data, occupied=occupied)

    class Target:
        def predict(self, x):
            indices = np.asarray(x)[:, 0, 0].astype(int)
            return np.array([candidates[i - 100] if i >= 100 else clean[i]
                             for i in indices], dtype=np.int64)

    class Gate:
        strict = True

        def validate(self, *args, **kwargs):
            return SimpleNamespace(accepted=np.array([True]), violations=())

    def _verify(selected, *_args, **_kwargs):
        clean_input = selected.canonical_window().normalized[None]
        adv = clean_input.copy()
        adv[0, 0, 0] += 100
        info = SimpleNamespace(source_sha256='a'*64, candidate_sha256='b'*64,
                               changed_raw=True, changed_visible=True, source_to_candidate={0: 0})
        reg = SimpleNamespace(
            evidence=info,
            model_pair=lambda: (clean_input, adv),
            physical_pair=lambda: (clean_input.astype(np.float64), adv.astype(np.float64)),
            candidate_occupied=np.ones(20, dtype=bool),
            candidate_applicable=np.ones((20, 6), dtype=bool),
        )
        return SimpleNamespace(registered=reg, method_evidence={'synthetic': True})

    monkeypatch.setattr(engine, 'verify_native_candidate', _verify)
    sources = tuple(Source(i) for i in range(len(truth)))
    ids = tuple(f'source-{i}' for i in range(len(truth)))
    preflight = NativeCohortPreflight(
        SimpleNamespace(policy=SimpleNamespace(method='synthetic_native')),
        sources, ids, tuple(int(x) for x in truth), (None,) * len(truth),
    )
    artifacts = []
    for i, sid in enumerate(ids):
        if accepted[i]:
            path = tmp_path / f'admitted-{i}.pcap'
            path.write_bytes(b'synthetic-not-pcap')
            artifacts.append(engine.NativeArtifact(sid, 'READY', path, 'b'*64))
        else:
            artifacts.append(engine.NativeArtifact(sid, 'NATIVE_FAILED', reason='synthetic failure'))
    return engine.evaluate_registered_native_artifacts(
        target_model=Target(), gatekeeper=Gate(), preflight=preflight,
        artifacts=artifacts, scratch_dir=tmp_path, benign_label=0,
        class_labels=[0, 1, 2], diagnostic_only=diagnostic_only,
    )


@pytest.mark.held_workstream
def test_native_completed_mixed_cohort_full_denominators(tmp_path, monkeypatch):
    result = _native_test_run(tmp_path, monkeypatch, TRUTH, CLEAN, CANDIDATE, ACCEPTED)
    assert result.status == 'COMPLETED'
    assert result.to_dict()['policy'] == 'RUN_ATOMIC_FAIL_CLOSED'
    metrics = result.output.metrics
    assert metrics['asr'] == pytest.approx(2/5)
    assert metrics['asr_class_1'] == pytest.approx(1/4)
    assert metrics['asr_eligible_count_class_1'] == 4
    assert metrics['asr_feasible_eligible_count_class_1'] == 3
    assert metrics['other_attack_misclassification_count'] == 1
    assert metrics['any_class_misclassification_count'] == 3
    assert result.to_dict()['scored'] == 6
    assert result.rows[3]['candidate_prediction'] is None
    assert result.output.adversarial_predictions[3] == -1


@pytest.mark.held_workstream
def test_native_all_failed_operational_zero_and_conditional_undefined(tmp_path, monkeypatch):
    result = _native_test_run(tmp_path, monkeypatch, [1, 1], [1, 1], [-1, -1], [False, False])
    report = result.to_dict()
    assert report['status'] == 'COMPLETED'
    assert report['metrics']['asr'] == 0.0
    assert report['metrics']['asr_class_1'] == 0.0
    assert report['metrics']['asr_eligible_count_class_1'] == 2.0
    assert report['metrics']['asr_conditional_on_feasibility'] is None
    assert report['metrics']['other_attack_misclassification_rate'] == 0.0
    assert report['scored'] == 0


@pytest.mark.held_workstream
def test_native_diagnostic_does_not_publish_attack_efficacy(tmp_path, monkeypatch):
    result = _native_test_run(tmp_path, monkeypatch, [1], [1], [0], [True], diagnostic_only=True)
    report = result.to_dict()
    assert report['status'] == 'DIAGNOSTIC_COMPLETED'
    assert report['metrics']['asr'] is None
    assert report['metrics']['asr_class_1'] is None
    assert report['metrics']['any_class_misclassification_count'] is None
    assert report['metrics']['other_attack_misclassification_rate'] is None


def test_aggregation_json_and_text_consistency_with_none_and_missing(tmp_path):
    rows = [dict(seed=1, asr=0.2, training_loss=1.2),
            dict(seed=2, asr=None), dict(seed=3, asr=float('nan'))]
    aggregate = aggregate_by_seed(rows)
    assert aggregate['asr'].n_rows == 3
    assert aggregate['asr'].n == 1
    assert aggregate['asr'].mean == pytest.approx(0.2)
    assert np.isnan(aggregate['asr'].std)
    assert aggregate['training_loss'].n == 1
    assert 'asr_n_rows' in aggregate['asr'].as_dict('asr')
    reporter = ExperimentReporter(tmp_path)
    reporter.save_aggregated_report(rows, [])
    contents = (tmp_path / 'reports' / 'report_aggregated.txt').read_text()
    assert 'asr: 0.2000 ± nan (n=1, rows=3)' in contents
    assert 'training_loss: 1.2000 ± nan (n=1, rows=3)' in contents
    assert 'asr: undefined' in contents


def test_seed_text_report_names_macro_f1_support_policy(tmp_path):
    reporter = ExperimentReporter(tmp_path, ['Benign', 'A', 'B'])
    reporter.save_seed_report(4, {}, np.array([0, 1]), np.array([2, 1]))
    report = (tmp_path / 'reports' / 'report_seed_4_adversarial.txt').read_text()
    assert 'The scikit-learn macro avg above includes predicted-only classes' in report
    assert 'Canonical scored-only macro-F1 (ground-truth support): 0.5' in report

