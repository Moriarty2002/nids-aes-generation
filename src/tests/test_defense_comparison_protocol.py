"""Focused regressions: defensible comparisons, independent model ownership and inference."""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pytest
import torch
from torch import nn

from attacks.feature_space.fgsm import FGSMAttack
from constraints.gatekeeper import UniversalConstraintGatekeeper
from evaluator.engine import EvaluationEngine
from evaluator.statistical import (
    IndependentAcquisitionDesign, aggregate_by_seed, corrected_repeated_holdout_t,
)
from models.wrapper import PyTorchModelWrapper
from scripts.paired_compare import _COMMON_PROTOCOL_KEYS, compare_run_dirs
from fixtures.ciciomt2024.comparison_registry import comparison_directories, commit_comparison_fixtures


def test_same_architecture_hyperparameters_allowed_but_shared_weights_rejected():
    def network():
        return nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 2))

    torch.manual_seed(11)
    target = PyTorchModelWrapper(network())
    torch.manual_seed(12)
    independent = PyTorchModelWrapper(network())
    attack = FGSMAttack(feature_names=('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL'))
    engine = EvaluationEngine(
        target, attack, UniversalConstraintGatekeeper(), attack_model=independent,
    )
    assert engine.attack_model is independent

    torch.manual_seed(13)
    shared = network()
    shared[0] = target.model[0]  # Two modules with distinct final layers.
    with pytest.raises(ValueError, match='share underlying'):
        EvaluationEngine(
            target, FGSMAttack(feature_names=attack.feature_names),
            UniversalConstraintGatekeeper(), attack_model=PyTorchModelWrapper(shared),
        )
    # Same numbers/hyperparameters are allowed; copying the learned state is not.
    with pytest.raises(ValueError, match='exactly the frozen target'):
        EvaluationEngine(
            target, FGSMAttack(feature_names=attack.feature_names),
            UniversalConstraintGatekeeper(),
            attack_model=PyTorchModelWrapper(copy.deepcopy(target.model)),
        )


def _make_reports(tmp_path, *, strict=True, defense=True, n_seeds=5):
    left, right = comparison_directories(tmp_path, ('left', 'right'))
    for arm, root in enumerate((left, right)):
        per_seed = root / 'per_seed'
        per_seed.mkdir(parents=True)
        for seed in range(1, n_seeds + 1):
            ids = np.array([f'seed{seed}_a', f'seed{seed}_b', f'seed{seed}_c'], dtype=str)
            truth = np.array([1, 1, 0], dtype=np.int64)
            clean = (np.array([1, 0, 0], dtype=np.int64) if arm else truth.copy())
            defended = (np.array([1, 1, 0], dtype=np.int64) if arm else
                        np.array([0, 1, 0], dtype=np.int64))
            protocol = {k: 'same' for k in _COMMON_PROTOCOL_KEYS}
            protocol.update({
                'strict_constraints': strict, 'target_label': 0,
                'budget_profile': 'research', 'comparable_budget_id': 'matched_pgd_budget',
                'dataset_source_sha256': 'a' * 64,
                'target_checkpoint_sha256': f'weights_of_arm_{arm}_seed{seed}',
                'attack_name': 'pgd', 'target_defense_mode': ('none' if not arm else 'trades'),
                'target_architecture_params_sha256': 'a' * 64,
                'final_hard_budget': {'norm': 'linf', 'epsilon': .2},
                'seed_roles': {'split': seed},
            })
            (per_seed / f'evaluate_seed_{seed}.json').write_text(json.dumps({
                'protocol': protocol, 'target_model': 'lstm',
            }), encoding='utf-8')
            np.savez_compressed(
                per_seed / f'matched_outcomes_seed{seed}.npz',
                sample_ids=ids, true_labels=truth, clean_predictions=clean,
                constraint_gated_defended_predictions=defended,
                accepted_mask=np.array([True, True, True]),
                scored_mask=np.array([True, True, True]) if strict else np.array([True, True, True]),
                group_ids=np.asarray([], dtype=str),
            )
    commit_comparison_fixtures(left, right)
    return left, right


def test_defense_mode_accepts_distinct_target_weights_and_eligibility(tmp_path):
    roots = _make_reports(tmp_path)
    with pytest.raises(ValueError, match='target_checkpoint_sha256'):
        compare_run_dirs(*roots, mode='attack', replicates=10)
    report = compare_run_dirs(*roots, mode='defense', replicates=10)
    assert report['status'] == 'verified_paired_defense'
    assert report['inference']['status'] == 'descriptive_repeated_splits'
    assert np.isnan(report['inference']['wilcoxon_p_value'])
    assert len(report['per_seed']) == 5
    first = report['per_seed'][0]
    assert first['eligible_left'] == 2 and first['eligible_right'] == 1
    assert first['delta_clean_accuracy'] == pytest.approx(-1/3)
    assert first['delta_defended_accuracy'] == pytest.approx(1/3)
    assert report['across_seed_delta']['delta_defended_accuracy']['delta_defended_accuracy_mean'] == pytest.approx(1/3)


def test_defense_comparison_ignores_only_code_source_revision(tmp_path):
    roots = _make_reports(tmp_path)
    for seed in range(1, 6):
        path = roots[1] / 'per_seed' / f'evaluate_seed_{seed}.json'
        report = json.loads(path.read_text())
        report['protocol']['source_revision_sha256'] = 'different-code-only'
        path.write_text(json.dumps(report))
    commit_comparison_fixtures(*roots)
    result = compare_run_dirs(*roots, mode='defense', replicates=10)
    assert len(result['per_seed']) == 5


def test_defense_comparison_rejects_different_attack_or_budget(tmp_path):
    roots = _make_reports(tmp_path)
    file = roots[1] / 'per_seed' / 'evaluate_seed_1.json'
    content = json.loads(file.read_text())
    content['protocol']['final_hard_budget']['epsilon'] = 0.9
    file.write_text(json.dumps(content))
    commit_comparison_fixtures(*roots)
    with pytest.raises(ValueError, match='same attack and mathematical budget'):
        compare_run_dirs(*roots, mode='defense', replicates=10)


def test_nonstrict_report_is_diagnostic_even_if_rejected_candidates_scored(tmp_path):
    roots = _make_reports(tmp_path, strict=False)
    for root in roots:
        file = root / 'per_seed' / 'matched_outcomes_seed1.npz'
        with np.load(file) as data:
            values = {key: data[key] for key in data.files}
        values['accepted_mask'] = np.array([True, False, True], dtype=bool)
        values['scored_mask'] = np.ones(3, dtype=bool)
        np.savez_compressed(file, **values)
    commit_comparison_fixtures(*roots)
    result = compare_run_dirs(*roots, mode='defense', replicates=10)
    assert 'non_strict' in result['status']
    assert np.isnan(result['inference']['wilcoxon_p_value'])


def test_corrected_repeated_holdout_variance_is_larger_than_naive_t():
    from scipy.stats import t
    deltas = np.array([.05, .01, .04, -.01, .08], dtype=np.float64)
    estimate = corrected_repeated_holdout_t(deltas, train_size=80, test_size=20)
    assert estimate['inference_status'] == 'approximate_conditional_repeated_random_holdouts'
    naive_se = deltas.std(ddof=1) / np.sqrt(len(deltas))
    assert estimate['standard_error_corrected'] > naive_se
    factor = 1/len(deltas) + 20/80
    assert estimate['standard_error_corrected'] == pytest.approx(deltas.std(ddof=1) * np.sqrt(factor))
    assert 0 < estimate['p_value'] <= 1
    assert estimate['ci95_high'] > estimate['ci95_low']
    assert estimate['ci95_low'] == pytest.approx(float(deltas.mean()) - float(t.ppf(.975,4)) * estimate['standard_error_corrected'])


def test_corrected_repeated_holdout_requires_matching_registered_test_ids(tmp_path):
    left, right = _make_reports(tmp_path)
    splits = tmp_path / 'splits'
    splits.mkdir()
    corpus = [f'seed{j}_{tag}' for j in range(1, 6) for tag in ('a','b','c')]
    corpus += [f'extra{j}' for j in range(5)]
    for seed in range(1, 6):
        current_test = [f'seed{seed}_a', f'seed{seed}_b', f'seed{seed}_c']
        current_valid = ['extra0', 'extra1']
        payload = {
            'seed': seed,
            'physical_identity': {'source_sha256': 'a' * 64, 'group_ids_sha256': None},
            'train_ids': [item for item in corpus if item not in current_test + current_valid],
            'validation_ids': current_valid,
            'test_ids': current_test,
        }
        (splits / f'seed{seed}.json').write_text(json.dumps(payload))
    # The canonical split registry binds the exact bytes used for inference.
    registry = json.loads((tmp_path / 'experiment_manifest.json').read_text())
    for seed in range(1, 6):
        item = json.loads((splits / f'seed{seed}.json').read_text())
        encoded = json.dumps(item, sort_keys=True, separators=(',', ':')).encode()
        registry['splits'][str(seed)] = {
            'path': f'splits/seed{seed}.json',
            'sha256': hashlib.sha256(encoded).hexdigest(),
        }
    (tmp_path / 'experiment_manifest.json').write_text(json.dumps(registry))
    # Every seed has distinct test members and same physical corpus.
    report = compare_run_dirs(left, right, mode='defense', replicates=10,
                              resampled_splits_dir=splits)
    assert report['inference']['test'] == 'nadeau_bengio_corrected_resampled_t'
    assert report['inference']['n_paired_units'] == 5
    assert report['inference']['train_size'] == 15
    payload = json.loads((splits/'seed2.json').read_text())
    payload['test_ids'][0] = 'incorrect'
    (splits/'seed2.json').write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='not registered'):
        compare_run_dirs(left, right, mode='defense', replicates=10,
                         resampled_splits_dir=splits)
    # Even a deliberately re-registered but wrong test membership is rejected.
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()
    registry['splits']['2']['sha256'] = hashlib.sha256(encoded).hexdigest()
    (tmp_path / 'experiment_manifest.json').write_text(json.dumps(registry))
    with pytest.raises(ValueError, match='complete ordered test'):
        compare_run_dirs(left, right, mode='defense', replicates=10,
                         resampled_splits_dir=splits)


def test_independent_inference_requires_source_on_each_metric_row():
    seeds = range(1, 6)
    design = IndependentAcquisitionDesign(
        {seed: f'capture{seed}' for seed in seeds},
        {seed: hashlib.sha256(f'source{seed}'.encode()).hexdigest() for seed in seeds},
        'Independent acquisitions with disjoint capture windows',
    )
    rows = [{'seed': seed, 'asr': .1 * seed} for seed in seeds]
    with pytest.raises(ValueError, match='source hash'):
        aggregate_by_seed(rows, independent_design=design)
    for row in rows:
        row['dataset_source_sha256'] = design.source_sha256[row['seed']]
    assert np.isfinite(aggregate_by_seed(rows, independent_design=design)['asr'].ci95_low)
