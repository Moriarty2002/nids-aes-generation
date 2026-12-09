"""Research-report class support, undefined-rate and split-policy regressions."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from core.exceptions import ConfigurationError
from core.provenance import create_split_manifest, validate_research_split_manifest
from evaluator.metrics import (
    attack_success_rate, attack_success_rate_by_class, classification_metrics,
    classification_support,
)


def test_valid_predicted_only_class_is_counted_and_metric_is_finite():
    # The exact condition observed in the researcher's 128-flow smoke analysis.
    actual = [0, 2, 2, 11]
    predicted = [12, 2, 2, 11]
    support = classification_support(actual, predicted, labels=range(13))
    assert support['ground_truth_support']['12'] == 0
    assert support['predicted_counts']['12'] == 1
    assert support['predicted_only_classes'] == [12]
    assert support['missing_ground_truth_classes'] == [i for i in range(13) if i not in {0, 2, 11}]
    metrics = classification_metrics(actual, predicted, labels=range(13))
    assert metrics.balanced_accuracy == pytest.approx(2 / 3)
    assert np.isnan(metrics.f1_macro_full_schema)


def test_absent_class_is_undefined_not_missed_and_full_schema_is_incomplete():
    m = classification_metrics([1, 1, 1], [1, 1, 1], labels=[0, 1])
    assert m.balanced_accuracy == 1
    assert m.dr == 1
    assert m.gmean == 1
    assert m.f1_macro == 1
    assert m.f1_macro_observed_support == 1
    assert np.isnan(m.f1_macro_full_schema)
    assert np.isnan(m.gmean_full_schema)
    assert np.isnan(m.dr_full_schema)
    failed = classification_metrics([0, 0, 1, 1], [0, 0, 0, 0], labels=[0, 1])
    assert failed.gmean == 0
    assert failed.dr == .5
    assert failed.f1_macro_full_schema == pytest.approx(failed.f1_macro)


def test_classification_undefined_and_unrecognized_labels_fail_closed():
    m = classification_metrics([], [], labels=[0, 1])
    assert all(np.isnan(v) for v in m.as_dict().values())
    with pytest.raises(ValueError, match='outside the declared class schema'):
        classification_metrics([0, 1], [0, 12], labels=[0, 1])
    with pytest.raises(ValueError, match='outside the declared class schema'):
        classification_support([12], [12], labels=[0, 1])
    with pytest.raises(ValueError, match='integer'):
        classification_metrics([0.5], [0], labels=[0, 1])
    with pytest.raises(ValueError, match='equal length'):
        classification_metrics([], [1], labels=[0, 1])


def test_class_specific_asr_is_undefined_without_eligible_source_examples():
    assert np.isnan(attack_success_rate([1, 1], [0, 0], [0, 0]))
    per_class = attack_success_rate_by_class([0, 1], [0, 0], [0, 0], labels=[0, 1, 2])
    assert all(np.isnan(v) for v in per_class.values())
    assert attack_success_rate([1, 1], [1, 1], [0, 1]) == .5


def _dataset(tmp_path, y):
    source = tmp_path / 'data.csv'
    source.write_text('source bytes', encoding='utf-8')
    y = np.asarray(y, dtype=np.int64)
    return SimpleNamespace(path=source, feature_names=('PL',), sample_ids=[f'f{i}' for i in range(len(y))],
                           group_ids=None), y


def test_research_split_records_both_actual_stratification_stages(tmp_path):
    ds, y = _dataset(tmp_path, [0] * 60 + [1] * 60)
    manifest = create_split_manifest(ds, y, 5, {'policy': 'research'})
    policy = manifest['split_policy']
    assert policy['policy'] == 'research'
    assert policy['test_split_algorithm'] == 'stratified'
    assert policy['validation_split_algorithm'] == 'stratified'
    assert policy['class_coverage']['train'] == [0, 1]
    assert policy['class_coverage']['validation'] == [0, 1]
    assert policy['class_coverage']['test'] == [0, 1]
    validate_research_split_manifest(manifest, y, ds)


def test_research_split_fails_instead_of_silently_falling_back(tmp_path):
    ds, y = _dataset(tmp_path, [0] * 59 + [1])
    with pytest.raises(ConfigurationError, match='stratification'):
        create_split_manifest(ds, y, 5, {'policy': 'research'})
    # Smoke compatibility: any fallback must be explicit in provenance.
    # Smoke may also fail if the only minority example disappears from train;
    # keeping training class coverage is mandatory even for diagnostics.
    try:
        permissive = create_split_manifest(ds, y, 5, {'policy': 'smoke'})
    except ConfigurationError as exc:
        assert 'Training partition is missing a class' in str(exc)
    else:
        assert permissive['split_policy']['test_split_algorithm'] in {'stratified', 'random_fallback'}


def test_research_split_rejects_missing_class_at_validation_or_test(tmp_path):
    ds, y = _dataset(tmp_path, [0] * 98 + [1] * 2)
    with pytest.raises(ConfigurationError, match='stratification|coverage|missing'):
        create_split_manifest(ds, y, 7, {'policy': 'research'})


def test_research_group_split_fails_on_missing_capture_class(tmp_path):
    ds, y = _dataset(tmp_path, [0] * 50 + [1] * 50)
    # Two captures, each containing only one class: physically legitimate
    # groups, but impossible to represent both classes in every partition.
    ds.group_ids = np.asarray(['capture0'] * 50 + ['capture1'] * 50)
    with pytest.raises(ConfigurationError, match='group|empty|missing'):
        create_split_manifest(ds, y, 8, {'policy': 'research'})


def test_research_split_metadata_tampering_is_rejected(tmp_path):
    ds, y = _dataset(tmp_path, [0] * 50 + [1] * 50)
    manifest = create_split_manifest(ds, y, 4, {'policy': 'research'})
    import copy
    tampered = copy.deepcopy(manifest)
    tampered['split_policy']['class_support']['test']['1'] = 999
    with pytest.raises(ConfigurationError, match='support metadata'):
        validate_research_split_manifest(tampered, y, ds)
    tampered = copy.deepcopy(manifest)
    tampered['split_policy']['policy'] = 'smoke'
    with pytest.raises(ConfigurationError, match='audited research'):
        validate_research_split_manifest(tampered, y, ds)


def test_classification_population_support_and_strict_asr_are_separate():
    from attacks.base import AttackResult, FeatureSpaceAttack
    from constraints.gatekeeper import UniversalConstraintGatekeeper
    from evaluator.engine import EvaluationEngine
    from core.normalization import FeatureNormalization
    from core.dual_representation import encode_normalized32

    names = ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')
    clean = np.zeros((3, 20, 6), dtype=np.float64)
    clean[:, 0, :] = np.array([100, 0.5, 0, 2048, 2, 64], dtype=np.float64)
    clean[:, 1:, 2:5] = -1.
    mask = np.zeros((3, 20), dtype=bool)
    mask[:, 0] = True

    class Identity(FeatureSpaceAttack):
        def generate(self, x, y, **kw):
            return AttackResult(adversarial=np.asarray(x, dtype=np.float32).copy())

    class Target:
        def predict(self, x):
            return np.ones(len(x), dtype=np.int64)

    report = EvaluationEngine(
        Target(), Identity(feature_names=names), UniversalConstraintGatekeeper(strict=True),
        class_labels=[0, 1, 2],
        target_normalization=FeatureNormalization(np.zeros(6, np.float32), np.ones(6, np.float32), names),
        attack_normalization=FeatureNormalization(np.zeros(6, np.float32), np.ones(6, np.float32), names),
    ).run(encode_normalized32(clean, names, None, None),
          np.array([1, 1, 1], dtype=np.int64), feature_names=names,
          clean_physical=clean, valid_mask=mask)
    m = report.metrics
    assert m['full_test_clean_support_class_0'] == 0
    assert m['full_test_clean_support_class_1'] == 3
    assert m['full_test_clean_support_class_2'] == 0
    assert m['full_test_clean_schema_complete'] == 0
    assert m['full_test_clean_f1_macro'] == 1
    assert np.isnan(m['full_test_clean_f1_macro_full_schema'])
    assert m['attack_eligible_sample_count'] == 3
    assert m['asr'] == 0
    assert m['asr_eligible_count_class_1'] == 3
    assert m['asr_eligible_count_class_2'] == 0
    assert np.isnan(m['asr_class_2'])


def test_research_configuration_requires_full_evaluation_and_research_checkpoint(tmp_path, monkeypatch):
    """Research preflight is enforced at the actual training/evaluation boundary."""
    import pandas as pd
    from workflow.train import train_nids_seed
    from workflow.evaluate import evaluate_attack_seed
    from core.registry import discover_all

    discover_all()
    names = ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')
    frame = pd.DataFrame({
        'Index': [str(i) for i in range(80)],
        'LABEL': ['benign' if i % 2 == 0 else 'attack' for i in range(80)],
        'FEAT_PAD': [99] * 80,
        **{name: [[({'PL': 100., 'IAT': .1, 'DIR': 0., 'WIN': 2048., 'FLG': 2., 'TTL': 64.}[name])] for _ in range(80)]
           for name in names},
    })
    source = tmp_path / 'data.parquet'
    source.write_bytes(b'test-only raw provenance bytes')
    monkeypatch.setattr(pd, 'read_parquet', lambda _p: frame.copy())
    root = tmp_path / 'experiment'
    checkpoint = root / 'checkpoints' / 'targets' / 'random_forest' / 'none' / 'seed4' / 'nids.pt'
    cfg = {
        'dataset': {'name':'ciciomt2024', 'params':{
            'path':str(source), 'fields':names, 'label_column':'LABEL',
            'benign_string':'benign', 'id_column':'Index', 'max_length':20}},
        'model': {'name':'random_forest', 'requires_flatten':True,
                  'params':{'n_estimators':6, 'max_depth':3, 'n_jobs':1},
                  'checkpoint':str(checkpoint),
                  'training':{'strategy':'sklearn', 'defense_mode':'none', 'batch_size':16}},
        'data_split':{'test_fraction':.2, 'validation_fraction':.25},
        'experiment_dir':str(root), 'output_dir':str(tmp_path/'log'),
        'detector':{'enabled':False}, 'budget':{'name':'smoke'},
    }
    train_nids_seed(config=cfg, seed=4, gpu='cpu')
    meta = __import__('torch').load(checkpoint, map_location='cpu', weights_only=False)
    assert meta['training_budget_profile'] == 'smoke'
    cfg['budget'] = {'name':'research'}
    cfg['evaluation'] = {'max_samples':None}
    with pytest.raises(ConfigurationError, match='audited research split'):
        evaluate_attack_seed(config=cfg, seed=4, gpu='cpu')


def test_active_ciciomt_research_training_and_full_test_evaluation(monkeypatch, tmp_path):
    """Research-policy CPU integration: actual trainer + transfer evaluator.

    The data are synthetic and pd.read_parquet is stubbed; this verifies
    workflow contracts, NOT the physical meaning of real CICIoMT source data.
    """
    import copy
    import pandas as pd
    import torch
    from core.registry import discover_all
    from workflow.train import train_nids_seed
    from workflow.evaluate import evaluate_attack_seed
    from evaluator.metrics import CLASSIFICATION_METRIC_POLICY_VERSION

    discover_all()
    torch.set_num_threads(1)
    names = ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')
    # Every record has one real packet and nineteen canonical physical pads.
    fields = {'PL': 100., 'IAT': .125, 'DIR': 0., 'WIN': 1024., 'FLG': 2., 'TTL': 64.}
    frame = pd.DataFrame({
        'Index': [f'flow{i}' for i in range(100)],
        'LABEL': ['benign' if i % 2 == 0 else 'attack' for i in range(100)],
        'FEAT_PAD': [99] * 100,
        **{name: [[value] for _ in range(100)] for name, value in fields.items()},
    })
    path = tmp_path / 'synthetic.parquet'
    path.write_bytes(b'synthetic parquet stub for provenance')
    monkeypatch.setattr(pd, 'read_parquet', lambda _path: frame.copy())
    root = tmp_path / 'experiment'

    def cfg_for(name):
        surrogate = name == 'jmila_surrogate'
        return {
            'dataset': {'name': 'ciciomt2024', 'params': {
                'path': str(path), 'fields': names, 'label_column': 'LABEL',
                'benign_string': 'benign', 'id_column': 'Index', 'max_length': 20,
            }},
            'model': {'name': name, 'requires_flatten': True,
                      'params': ({'hidden_dims': [12, 8], 'dropout': 0.}
                                 if surrogate else {'n_estimators': 8, 'max_depth': 4, 'n_jobs': 1}),
                      'checkpoint': str(root / 'checkpoints' / ('surrogates' if surrogate else 'targets') /
                                        name / 'none' / 'seed3' / 'nids.pt'),
                      'training': {'strategy': 'pytorch' if surrogate else 'sklearn',
                                   'defense_mode': 'none', 'epochs': 1, 'batch_size': 16,
                                   'lr': 1e-3}},
            'data_split': {'test_fraction': .2, 'validation_fraction': .25},
            'budget': {'name': 'research'}, 'experiment_dir': str(root),
            'output_dir': str(tmp_path / ('train_surr' if surrogate else 'train_target')),
            'detector': {'enabled': False},
        }

    surrogate = cfg_for('jmila_surrogate')
    target = cfg_for('random_forest')
    train_nids_seed(config=surrogate, seed=3, gpu='cpu')
    train_nids_seed(config=target, seed=3, gpu='cpu')
    target['surrogate_model'] = {
        'enabled': True, 'name': 'jmila_surrogate', 'requires_flatten': True,
        'params': {'hidden_dims': [12, 8], 'dropout': 0.},
        'checkpoint': surrogate['model']['checkpoint'],
    }
    target['attack'] = {
        'name': 'pgd', 'epsilon': .01, 'alpha': .005, 'steps': 1,
        'targeted': True, 'target_label': 0,
        'immutable_features': ['DIR', 'FLG'],
    }
    target['evaluation'] = {
        'attack_access': 'transfer', 'strict_constraints': True,
        'benign_label': 0, 'strict_multiclass': True,
        'batch_size': 8, 'max_samples': None,
    }
    target['output_dir'] = str(tmp_path / 'evaluate')
    invalid = copy.deepcopy(target)
    invalid['evaluation']['max_samples'] = 5
    with pytest.raises(ConfigurationError, match='full held-out test'):
        evaluate_attack_seed(config=invalid, seed=3, gpu='cpu')

    scores = evaluate_attack_seed(config=target, seed=3, gpu='cpu')
    report_file = tmp_path / 'evaluate' / 'per_seed' / 'evaluate_seed_3.json'
    report = json.loads(report_file.read_text(encoding='utf-8'))
    assert scores['full_test_sample_count'] == 20
    assert scores['attack_generated_sample_count'] == 20
    assert scores['full_test_clean_schema_complete'] == 1.0
    assert report['protocol']['classification_metric_policy_version'] == CLASSIFICATION_METRIC_POLICY_VERSION
    assert report['protocol']['budget_profile'] == 'research'
    assert report['protocol']['split_policy_version'] == 'audited_class_coverage_v1'
    for population in ('full_test_clean', 'full_test_constraint_gated_defended',
                       'accepted_subset_clean', 'accepted_subset_adversarial'):
        support = report['class_support_by_population'][population]
        expected = 20 if population.startswith('full_test') else scores['accepted_subset_sample_count']
        assert sum(support['ground_truth_support'].values()) == expected
        assert sum(support['predicted_counts'].values()) == expected
    assert scores['target_adversarial_scored_inference_records'] == scores['scored_sample_count']


def test_metric_support_json_preserves_undefined_and_predicted_only(tmp_path):
    from runtime.checkpoints import _save_json
    support = classification_support([1, 1], [12, 1], labels=range(13))
    assert np.isnan(support['per_class_recall']['12'])
    assert support['per_class_recall']['1'] == 0.5
    assert support['true_positive_counts']['1'] == 1
    assert support['per_class_ovr_false_positive_rate']['12'] == 0.5
    path = tmp_path / 'support.json'
    _save_json(path, {'full_test_clean': support})
    loaded = json.loads(path.read_text(encoding='utf-8'))
    assert loaded['full_test_clean']['per_class_recall']['12'] is None
    assert loaded['full_test_clean']['predicted_only_classes'] == [12]


def test_paired_report_versions_and_dependency_aware_intervals(tmp_path):
    from scripts.paired_compare import compare_run_dirs, _COMMON_PROTOCOL_KEYS
    protocol = {key: 'same' for key in _COMMON_PROTOCOL_KEYS}
    protocol['target_label'] = 0
    protocol['strict_constraints'] = True
    protocol['comparable_budget_id'] = 'scientifically_verified_comparable_budget'
    runs = (tmp_path / 'a', tmp_path / 'b')
    for side, run in enumerate(runs):
        directory = run / 'per_seed'
        directory.mkdir(parents=True)
        for seed in [1, 2]:
            (directory / f'evaluate_seed_{seed}.json').write_text(
                json.dumps({'protocol': protocol}), encoding='utf-8'
            )
            np.savez_compressed(
                directory / f'matched_outcomes_seed{seed}.npz',
                sample_ids=np.asarray(['flowA', 'flowB', 'flowC'], dtype=str),
                true_labels=np.array([1, 1, 0]), clean_predictions=np.array([1, 1, 0]),
                constraint_gated_defended_predictions=(np.array([0, 1, 0]) if side else np.array([1, 1, 0])),
                accepted_mask=np.ones(3, dtype=bool), scored_mask=np.ones(3, dtype=bool),
                group_ids=np.asarray([], dtype=str),
            )
    report = compare_run_dirs(*runs, replicates=40)
    assert report['across_seed_delta']['delta_asr_mean'] == .5
    assert np.isnan(report['across_seed_delta']['delta_asr_ci95_low'])
    assert all(np.isnan(row['ci95_low']) for row in report['per_seed'])
    assert all('undefined' in row['interval_status'] for row in report['per_seed'])
    path = runs[1] / 'per_seed' / 'evaluate_seed_1.json'
    corrupted = json.loads(path.read_text())
    corrupted['protocol']['classification_metric_policy_version'] = 'obsolete_version'
    path.write_text(json.dumps(corrupted), encoding='utf-8')
    with pytest.raises(ValueError, match='classification_metric_policy_version'):
        compare_run_dirs(*runs, replicates=20)
