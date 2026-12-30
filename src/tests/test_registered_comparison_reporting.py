"""Fail-before / pass-after scientific acceptance for registered native report mode."""
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from test_native_recipe_reporting import _fixture, _refresh_registered_outputs
from scripts.native_recipe_report import (summarize_native_runs, summarize_comparisons,
                                         write_report, select_completed_executions, _md_value, _md_stat, _md_bound)
from runtime.experiment import ExperimentStore
from scripts.paired_compare import _COMMON_PROTOCOL_KEYS, compare_run_dirs
import hashlib


def _update_report(run, seed, f):
    path = run / 'per_seed' / f'evaluate_seed_{seed}.json'
    obj = json.loads(path.read_text())
    f(obj)
    path.write_text(json.dumps(obj))
    _refresh_registered_outputs(run.parent.parent)


def _registered(root):
    return json.loads((root / 'experiment_manifest.json').read_text())


def test_completed_discovery_and_ignores_train(tmp_path):
    root, runs = _fixture(tmp_path)
    registry = _registered(root)
    registry['executions']['train'] = dict(action='train_nids', status='completed',
                                            path='executions/train', seeds=[1, 2])
    (root / 'experiment_manifest.json').write_text(json.dumps(registry))
    chosen = select_completed_executions(root, expected_seeds=[1, 2])
    assert sorted(x['execution_id'] for x in chosen) == ['fgsm', 'pgd']
    result = summarize_comparisons(experiment_dir=root, expected_seeds=(1, 2), discover=True)
    assert len(result['attack_groups']) == 1


def test_fails_unregistered_and_bad_status(tmp_path):
    root, runs = _fixture(tmp_path)
    original = _registered(root)
    for status in ['running', 'failed']:
        registry = json.loads(json.dumps(original))
        registry['executions']['fgsm']['status'] = status
        (root / 'experiment_manifest.json').write_text(json.dumps(registry))
        with pytest.raises(ValueError, match='registered|completed'):
            summarize_native_runs(runs, experiment_dir=root, expected_seeds=(1, 2))
    (root / 'experiment_manifest.json').write_text(json.dumps(original))
    with pytest.raises(ValueError, match='registered'):
        summarize_native_runs({'pgd': runs['pgd'], 'fgsm': tmp_path / 'elsewhere'},
                              experiment_dir=root, expected_seeds=(1, 2))


def test_duplicate_requires_explicit_selection(tmp_path):
    root, runs = _fixture(tmp_path)
    shutil.copytree(runs['pgd'], root / 'executions' / 'pgd_copy')
    registry = _registered(root)
    registry['executions']['pgd_copy'] = dict(action='evaluate_attack', status='completed',
        path='executions/pgd_copy', seeds=[1, 2])
    (root / 'experiment_manifest.json').write_text(json.dumps(registry))
    _refresh_registered_outputs(root)
    with pytest.raises(ValueError, match='duplicate|Duplicate'):
        summarize_comparisons(experiment_dir=root, expected_seeds=[1, 2], discover=True)
    explicit = summarize_comparisons(experiment_dir=root, expected_seeds=[1, 2], runs=runs)
    assert len(explicit['attack_groups']) == 1


def test_relocation_and_no_missing_seed(tmp_path):
    root, runs = _fixture(tmp_path)
    moved = tmp_path / 'moved'
    root.rename(moved)
    result = summarize_native_runs({'pgd': moved / 'executions/pgd',
                                    'fgsm': moved / 'executions/fgsm'},
                                   experiment_dir=moved, expected_seeds=[1, 2])
    assert len(result['per_seed']) == 2
    with pytest.raises(ValueError, match='seeds|seed'):
        summarize_comparisons(experiment_dir=moved, expected_seeds=[1, 2, 3], discover=True)


def test_seed_roles_and_complete_engine_metrics(tmp_path):
    root, runs = _fixture(tmp_path)
    def metrics(d):
        d['metrics'].update({'all_attempts_total_queries': 19,
            'surrogate_generation_gradient_forward_calls': 4,
            'query_telemetry_available': 0,
            'realizability_rate_eligible': 0.5,
            'final_hard_budget_checked': 1,
            'final_hard_budget_epsilon': 0.04,
            'final_hard_budget_failure_count': 2,
            'inference_latency_ms_per_sample': 3.2,
            'asr_eligible_count_class_1': 2})
    _update_report(runs['pgd'], 1, metrics)
    r = summarize_native_runs(runs, experiment_dir=root, expected_seeds=[1, 2], reference='pgd')
    row = r['per_seed'][0]['pgd']
    assert row['seed_roles']['attack'] == 1
    assert row['realizability_rate_eligible'] == .5
    assert row['reported_metrics']['all_attempts_total_queries'] == 19
    assert row['reported_metrics']['surrogate_generation_gradient_forward_calls'] == 4
    assert row['reported_metrics']['final_hard_budget_failure_count'] == 2
    assert row['reported_metrics']['inference_latency_ms_per_sample'] == 3.2
    assert row['reported_metrics']['asr_eligible_count_class_1'] == 2
    _update_report(runs['fgsm'], 1, lambda d: d['protocol']['seed_roles'].update(attack=222))
    with pytest.raises(ValueError, match='attack.*seed|seed.*attack'):
        summarize_native_runs(runs, experiment_dir=root, expected_seeds=[1, 2])


def test_reference_is_not_input_order(tmp_path):
    root, runs = _fixture(tmp_path)
    swapped = {'fgsm': runs['fgsm'], 'pgd': runs['pgd']}
    r = summarize_native_runs(swapped, experiment_dir=root, expected_seeds=[1, 2], reference='pgd')
    assert r['reference_attack'] == 'pgd'
    assert r['paired_deltas'][0]['fgsm_minus_pgd'] == -.5


def _defense_fixture(tmp_path, *, detector=False):
    root, runs = _fixture(tmp_path)
    run = root / 'executions' / 'trades'
    shutil.copytree(runs['pgd'], run)
    registry = _registered(root)
    registry['executions']['trades'] = dict(action='evaluate_attack', status='completed',
          path='executions/trades', seeds=[1, 2])
    for seed in (1, 2):
        target_sha = f'trades_target_{seed}' if not detector else json.loads((runs['pgd'] / 'per_seed' / f'evaluate_seed_{seed}.json').read_text())['protocol']['target_checkpoint_sha256']
        if not detector:
            registry['artifacts'][f'model:checkpoints/targets/mlp/trades/seed{seed}/nids.pt'] = dict(
                kind='model', seed=seed, split_seed=seed, sha256=target_sha)
        def mutate(d):
            d['protocol']['target_checkpoint_sha256'] = target_sha
            d['protocol']['target_defense_mode'] = 'none' if detector else 'trades'
            d['metrics']['detection_auroc'] = 0.72 if detector else None
            d['protocol']['detector_artifact'] = {'checkpoint_sha256': f'detector_{seed}', 'name': 'mahalanobis'} if detector else None
            d['protocol']['seed_roles']['detector'] = seed if detector else None
        _update_report(run, seed, mutate)
        if not detector:
            npz = run / 'per_seed' / f'matched_outcomes_seed{seed}.npz'
            with np.load(npz) as z: arrays = {k: z[k] for k in z.files}
            arrays['clean_predictions'] = np.array([1, 1, 2, 0])
            arrays['constraint_gated_defended_predictions'] = np.array([0, 1, 2, 0])
            np.savez_compressed(npz, **arrays)
            def correct(d):
                d['metrics']['attack_eligible_sample_count'] = 3
                d['metrics']['feasible_eligible_sample_count'] = 2
                d['metrics']['successful_sample_count'] = 1
                d['metrics']['asr'] = 1/3
            _update_report(run, seed, correct)
    if detector:
        for seed in (1, 2):
            registry['artifacts'][f'detector:checkpoints/targets/mlp/none/seed{seed}/detector.pt'] = dict(
                kind='detector', seed=seed, split_seed=seed, sha256=f'detector_{seed}')
    (root / 'experiment_manifest.json').write_text(json.dumps(registry))
    cfg = json.loads((run / 'resolved_config.json').read_text())
    cfg['model']['training']['defense_mode'] = 'none' if detector else 'trades'
    cfg['detector']['name'] = 'mahalanobis' if detector else 'none'
    (run / 'resolved_config.json').write_text(json.dumps(cfg))
    _refresh_registered_outputs(root)
    return root, {'clean': runs['pgd'], 'defense': run}


def test_training_defense_different_targets_denominators(tmp_path):
    root, runs = _defense_fixture(tmp_path)
    r = summarize_comparisons(experiment_dir=root, runs=runs, mode='defense',
                              reference='clean', expected_seeds=[1, 2])
    g = r['defense_groups'][0]
    assert g['per_seed'][0]['clean']['eligible'] == 2
    assert g['per_seed'][0]['defense']['eligible'] == 3
    assert g['per_seed'][0]['defense']['asr'] == pytest.approx(1/3)
    assert g['paired_deltas'][0]['defense_minus_clean']['feasible_asr_policy_specific'] == pytest.approx(-1/6)


def test_defense_rejects_incompatible_attack_and_seed(tmp_path):
    root, runs = _defense_fixture(tmp_path)
    _update_report(runs['defense'], 1, lambda d: d['protocol']['seed_roles'].update(attack=888))
    with pytest.raises(ValueError, match='attack.*seed|seed.*attack'):
        summarize_comparisons(experiment_dir=root, runs=runs, mode='defense',
                              reference='clean', expected_seeds=[1, 2])


def test_detector_auroc_is_auxiliary(tmp_path):
    root, runs = _defense_fixture(tmp_path, detector=True)
    r = summarize_comparisons(experiment_dir=root, runs=runs, mode='defense',
                              reference='clean', expected_seeds=[1, 2])
    g = r['defense_groups'][0]
    assert g['per_seed'][0]['defense']['reported_metrics']['detection_auroc'] == .72
    assert g['detector_classification_effect'] == 'no_detector_interception_or_relabeling'
    assert g['paired_deltas'][0]['defense_minus_clean']['full_test_constraint_gated_defended_accuracy'] == 0


def test_outputs_strict_and_stable(tmp_path):
    root, runs = _fixture(tmp_path)
    r = summarize_comparisons(experiment_dir=root, runs=runs, mode='attack',
                              reference='pgd', expected_seeds=[1, 2])
    out = tmp_path / 'reports' / 'comparison.json'
    write_report(r, out)
    x = json.loads(out.read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    assert x['inference']['p_value'] is None and x['inference']['ci95'] is None
    assert (out.parent / 'attack_per_seed.csv').is_file()
    assert (out.parent / 'attack_summary.csv').is_file()
    assert (out.parent / 'comparison_summary.md').is_file()
    with (out.parent / 'attack_per_seed.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert rows[0]['seed'] == '1'
    assert rows[0]['eligible_count'] == '2'
    assert 'target_checkpoint_sha256' in rows[0]
    assert 'full_test_clean_accuracy' in rows[0]
    assert not (root / 'attack_summary.csv').exists()


def test_discovery_separates_architectures_and_reports_unfinished(tmp_path):
    root, runs = _fixture(tmp_path)
    registry = _registered(root)
    for attack in ('pgd', 'fgsm'):
        dest = root / 'executions' / f'{attack}_cnn'
        shutil.copytree(runs[attack], dest)
        registry['executions'][f'{attack}_cnn'] = dict(action='evaluate_attack',
            path=f'executions/{attack}_cnn', status='completed', seeds=[1, 2])
        config_path = dest / 'resolved_config.json'
        config = json.loads(config_path.read_text())
        config['model']['name'] = 'cnn'
        config_path.write_text(json.dumps(config))
        for seed in (1, 2):
            sha = f'cnn_{seed}'
            registry['artifacts'][f'model:checkpoints/targets/cnn/none/seed{seed}/nids.pt'] = dict(
                kind='model', seed=seed, split_seed=seed, sha256=sha)
            def change(d):
                d['target_model'] = 'cnn'
                d['protocol']['target_checkpoint_sha256'] = sha
                d['protocol']['target_architecture_params_sha256'] = 'cnn_params'
            _update_report(dest, seed, change)
    registry['executions']['failed'] = dict(action='evaluate_attack',
        path='executions/failed', status='failed', seeds=[1, 2])
    (root / 'experiment_manifest.json').write_text(json.dumps(registry))
    _refresh_registered_outputs(root)
    report = summarize_comparisons(experiment_dir=root, expected_seeds=[1, 2], discover=True, mode='all')
    assert len(report['attack_groups']) == 2
    assert {g['context'].split('/')[0] for g in report['attack_groups']} == {'mlp', 'cnn'}
    assert not report['defense_groups']
    assert any(r.get('reason') == 'evaluation_not_completed' for r in report['skipped_groups'])


def test_saved_per_class_support_mismatch_fails(tmp_path):
    root, runs = _fixture(tmp_path)
    _update_report(runs['fgsm'], 1, lambda d: d['metrics'].update(asr_eligible_count_class_1=99))
    with pytest.raises(ValueError, match='class ASR support'):
        summarize_native_runs(runs, experiment_dir=root, expected_seeds=[1, 2])


def test_detector_cannot_falsely_claim_classification_change(tmp_path):
    root, runs = _defense_fixture(tmp_path, detector=True)
    npz = runs['defense'] / 'per_seed' / 'matched_outcomes_seed1.npz'
    with np.load(npz) as z: fields = {k: z[k] for k in z.files}
    fields['constraint_gated_defended_predictions'][0] = 2
    np.savez_compressed(npz, **fields)
    _update_report(runs['defense'], 1, lambda d: d['metrics'].update(successful_sample_count=0, asr=0.0))
    with pytest.raises(ValueError, match='Detector-only'):
        summarize_comparisons(experiment_dir=root, runs=runs, mode='defense',
                              reference='clean', expected_seeds=[1, 2])


def test_write_rejects_inside_experiment_and_keeps_bytes(tmp_path):
    root, runs = _fixture(tmp_path)
    report = summarize_comparisons(experiment_dir=root, runs=runs, expected_seeds=[1, 2],
                                   reference='pgd')
    before = (root / 'experiment_manifest.json').read_bytes()
    with pytest.raises(ValueError, match='outside'):
        write_report(report, root / 'experiment_manifest.json')
    assert (root / 'experiment_manifest.json').read_bytes() == before


def test_auto_and_explicit_same_core_observations(tmp_path):
    root, runs = _fixture(tmp_path)
    explicit = summarize_comparisons(experiment_dir=root, runs=runs, expected_seeds=[1, 2],
                                     reference='pgd')
    auto = summarize_comparisons(experiment_dir=root, discover=True, expected_seeds=[1, 2],
                                 reference='pgd')
    assert explicit['attack_groups'][0]['per_seed'] == auto['attack_groups'][0]['per_seed']
    assert explicit['attack_groups'][0]['across_seed_descriptive'] == auto['attack_groups'][0]['across_seed_descriptive']


def test_finite_pair_n_and_no_inferential_pvalues(tmp_path):
    root, runs = _fixture(tmp_path, n_seeds=5)
    for run in runs.values():
        npz = run / 'per_seed/matched_outcomes_seed3.npz'
        with np.load(npz) as z: fields = {k: z[k] for k in z.files}
        fields['clean_predictions'] = np.array([0, 0, 0, 0])
        fields['constraint_gated_defended_predictions'] = np.array([0, 0, 0, 0])
        np.savez_compressed(npz, **fields)
        _update_report(run, 3, lambda d: d['metrics'].update(attack_eligible_sample_count=0,
            feasible_eligible_sample_count=0, successful_sample_count=0, asr=None))
    report = summarize_comparisons(experiment_dir=root, runs=runs, expected_seeds=[1,2,3,4,5],
                                   reference='pgd')
    group = report['attack_groups'][0]
    assert group['across_seed_descriptive']['fgsm_minus_pgd']['n_finite_pairs'] == 4
    assert group['inference']['p_value'] is None and group['inference']['ci95'] is None


def test_auto_all_produces_attack_and_training_defense(tmp_path):
    root, _ = _defense_fixture(tmp_path)
    result = summarize_comparisons(experiment_dir=root, expected_seeds=[1, 2], discover=True,
                                   mode='all', reference='pgd')
    assert len(result['attack_groups']) == 1
    assert len(result['defense_groups']) == 1
    defense = result['defense_groups'][0]
    assert defense['reference'] == 'mlp/none/no_detector'
    assert sorted(defense['arm_labels']) == ['mlp/none/no_detector', 'mlp/trades/no_detector']


def test_cli_discover_json_csv_markdown(tmp_path):
    import os
    import subprocess
    import sys
    root, _ = _fixture(tmp_path)
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'native_recipe_report.py'
    output = tmp_path / 'external_reports' / 'comparison.json'
    proc = subprocess.run([sys.executable, str(script), '--experiment-dir', str(root),
                           '--discover', '--mode', 'all', '--reference', 'pgd',
                           '--seeds', '1', '2', '--out', str(output)],
                          env={**os.environ, 'PYTHONPATH': str(script.parents[1])},
                          text=True, capture_output=True, check=True)
    assert 'comparison_summary.md' in proc.stdout
    result = json.loads(output.read_text())
    assert len(result['attack_groups']) == 1
    assert not result['defense_groups']
    assert (output.parent / 'attack_per_seed.csv').is_file()
    assert not (output.parent / 'defense_summary.csv').exists()

# Metric-completion regressions: deliberately added before production edits.

def test_unknown_explicit_reference_rejected_even_with_pgd_default(tmp_path):
    root, runs = _fixture(tmp_path)
    with pytest.raises(ValueError, match='does_not_exist.*(fgsm|pgd)'):
        summarize_comparisons(experiment_dir=root, runs=runs, expected_seeds=[1, 2],
                              mode='attack', reference='does_not_exist')


def test_unknown_reference_all_mode_not_satisfied_by_fallback(tmp_path):
    root, _ = _defense_fixture(tmp_path)
    with pytest.raises(ValueError, match='nonexistent.*(pgd|no_detector)'):
        summarize_comparisons(experiment_dir=root, discover=True, mode='all',
                              reference='nonexistent', expected_seeds=[1, 2])


def test_pgds_explicit_reference_all_mode_defense_fallback(tmp_path):
    root, _ = _defense_fixture(tmp_path)
    report = summarize_comparisons(experiment_dir=root, discover=True, mode='all',
                                   reference='pgd', expected_seeds=[1, 2])
    assert report['attack_groups'][0]['reference'] == 'pgd'
    assert report['defense_groups'][0]['reference'] == 'mlp/none/no_detector'
    assert report['attack_groups'][0]['paired_deltas'][0]['fgsm_minus_pgd'] == -.5


def test_markdown_shows_attack_signed_delta_sd_queries_and_two_seeds(tmp_path):
    root, runs = _fixture(tmp_path)
    for seed in (1, 2):
        _update_report(runs['pgd'], seed, lambda d: d['metrics'].update({
            'physical_successful_sample_count': 1, 'physical_successful_mean_l0': 2.0,
            'physical_successful_mean_l2': .11, 'physical_successful_mean_linf': .07,
            'surrogate_generation_gradient_forward_records': 16,
            'surrogate_generation_inference_calls': 2, 'surrogate_generation_gradient_forward_calls': 4,
        }))
    r = summarize_comparisons(experiment_dir=root, runs=runs, expected_seeds=[1,2], reference='pgd')
    out = tmp_path / 'reports' / 'comparison.json'
    write_report(r, out)
    md = (out.parent / 'comparison_summary.md').read_text()
    assert '-0.5000' in md and 'fgsm_minus_pgd' in md
    assert '2 aligned replicate seeds' in md and 'Five aligned seed numbers' not in md
    assert 'sample SD' in md and 'physical_successful_mean_l2' in md
    assert 'gradient-forward records' in md and 'surrogate inference records' in md
    assert 'not equal-resource' in md


def test_defense_markdown_has_signed_asr_clean_accuracy_and_mcc(tmp_path):
    root, runs = _defense_fixture(tmp_path)
    for seed in (1, 2):
        _update_report(runs['clean'], seed, lambda d: d['metrics'].update({
            'full_test_clean_mcc': .5, 'full_test_constraint_gated_defended_mcc': .4,
            'full_test_clean_f1_macro': .6, 'full_test_constraint_gated_defended_f1_macro': .5,
        }))
        _update_report(runs['defense'], seed, lambda d: d['metrics'].update({
            'full_test_clean_mcc': .7, 'full_test_constraint_gated_defended_mcc': .6,
            'full_test_clean_f1_macro': .8, 'full_test_constraint_gated_defended_f1_macro': .7,
        }))
    r = summarize_comparisons(experiment_dir=root, runs=runs, mode='defense',
                              reference='clean', expected_seeds=[1,2])
    out = tmp_path / 'reports' / 'comparison.json'
    write_report(r, out)
    md = (out.parent / 'comparison_summary.md').read_text()
    assert '-0.1667' in md and '+0.2500' in md
    assert 'macro-F1' in md and 'MCC' in md and 'distinct eligible' in md
    assert 'n=2' in md


def test_detector_markdown_auroc_not_classifier_blocking(tmp_path):
    root, runs = _defense_fixture(tmp_path, detector=True)
    r = summarize_comparisons(experiment_dir=root, runs=runs, mode='defense',
                              reference='clean', expected_seeds=[1,2])
    out = tmp_path / 'reports' / 'comparison.json'
    write_report(r, out)
    md = (out.parent / 'comparison_summary.md').read_text()
    assert '0.7200' in md and 'AUROC' in md
    assert 'no' in md.lower() and 'relabeling' in md.lower()
    assert 'detector_' in md or 'mahalanobis' in md.lower()


def _change_npz(run, seed, changes):
    path = run / 'per_seed' / f'matched_outcomes_seed{seed}.npz'
    with np.load(path, allow_pickle=False) as z:
        fields = {k: z[k] for k in z.files}
    fields.update(changes)
    np.savez_compressed(path, **fields)


def test_binary_operational_support_and_malicious_family_flip(tmp_path):
    root, runs = _fixture(tmp_path)
    true = np.array([0, 1, 2, 2])
    clean = np.array([0, 2, 2, 0])  # 1->2 is detected malicious, but wrong family
    for name, run in runs.items():
        gated = np.array([0, 2, 0, 0]) if name == 'pgd' else clean.copy()
        _change_npz(run, 1, {'true_labels': true, 'clean_predictions': clean,
                             'constraint_gated_defended_predictions': gated})
        def set_metrics(d):
            d['metrics'].update(attack_eligible_sample_count=1,
                feasible_eligible_sample_count=1,
                successful_sample_count=1 if name == 'pgd' else 0,
                asr=1.0 if name == 'pgd' else 0.0,
                full_test_clean_mcc=.6, full_test_constraint_gated_defended_mcc=.2,
                full_test_clean_benign_false_alarm_rate=0.0,
                full_test_clean_dr=.5)
        _update_report(run, 1, set_metrics)
    report = summarize_comparisons(experiment_dir=root, runs=runs, reference='pgd',
                                   expected_seeds=[1, 2])
    pgd = report['attack_groups'][0]['per_seed'][0]['pgd']
    d = pgd['derived_operational_metrics']
    assert d['full_test_malicious_support'] == 3
    assert d['full_test_benign_support'] == 1
    assert d['full_test_clean_malicious_detection_rate'] == pytest.approx(2/3)
    assert d['full_test_clean_malicious_false_negative_rate'] == pytest.approx(1/3)
    assert d['full_test_constraint_gated_defended_malicious_detection_rate'] == pytest.approx(1/3)
    assert d['full_test_constraint_gated_defended_malicious_false_negative_rate'] == pytest.approx(2/3)
    assert d['full_test_clean_to_gated_accuracy_drop'] == pytest.approx(.25)
    assert d['full_test_clean_to_gated_mcc_drop'] == pytest.approx(.4)
    assert pgd['asr'] == 1.0 and pgd['reported_metrics']['full_test_clean_dr'] == .5
    assert report['attack_groups'][0]['arms']['pgd']['metrics']['full_test_clean_malicious_detection_rate']['n_finite'] == 2
    out = tmp_path / 'reports' / 'comparison.json'
    write_report(report, out)
    stored = json.loads(out.read_text())
    assert stored['attack_groups'][0]['per_seed'][0]['pgd']['derived_operational_metrics'] == d
    with (out.parent / 'attack_per_seed.csv').open() as fh:
        rows = list(csv.DictReader(fh))
    assert next(row for row in rows if row['arm'] == 'pgd' and row['seed'] == '1')['full_test_clean_malicious_detection_rate'] == str(2/3)
    assert 'binary malicious DR' in (out.parent / 'comparison_summary.md').read_text()


def test_zero_support_and_all_rejected_clean_fallback(tmp_path):
    root, runs = _fixture(tmp_path)
    for name, run in runs.items():
        true = np.array([0, 0, 0, 0])
        clean = np.array([0, 0, 0, 0])
        rejected = np.zeros(4, dtype=bool)
        _change_npz(run, 1, {'true_labels': true, 'clean_predictions': clean,
            'constraint_gated_defended_predictions': clean.copy(),
            'accepted_mask': rejected, 'scored_mask': rejected})
        _update_report(run, 1, lambda d: d['metrics'].update({
            'attack_eligible_sample_count': 0, 'feasible_eligible_sample_count': 0,
            'successful_sample_count': 0, 'asr': None}))
    report = summarize_comparisons(experiment_dir=root, runs=runs, reference='pgd',
                                   expected_seeds=[1, 2])
    d = report['attack_groups'][0]['per_seed'][0]['pgd']['derived_operational_metrics']
    assert d['full_test_malicious_support'] == 0
    assert d['full_test_benign_support'] == 4
    assert d['full_test_clean_malicious_detection_rate'] is None
    assert d['full_test_clean_malicious_false_negative_rate'] is None
    assert d['full_test_constraint_gated_defended_malicious_detection_rate'] is None
    assert d['full_test_clean_to_gated_accuracy_drop'] == 0.0
    assert report['attack_groups'][0]['per_seed'][0]['pgd']['asr'] is None
    # Fully malicious held-out membership has undefined benign FAR; no fabricated rate.
    for run in runs.values():
        true = np.array([1, 1, 1, 1]); clean = true.copy()
        _change_npz(run, 1, {'true_labels': true, 'clean_predictions': clean,
                             'constraint_gated_defended_predictions': clean.copy()})
        _update_report(run, 1, lambda d: d['metrics'].update({
            'attack_eligible_sample_count': 4, 'feasible_eligible_sample_count': 0,
            'successful_sample_count': 0, 'asr': 0.0}))
    report = summarize_comparisons(experiment_dir=root, runs=runs, reference='pgd', expected_seeds=[1,2])
    d = report['attack_groups'][0]['per_seed'][0]['pgd']['derived_operational_metrics']
    assert d['full_test_benign_support'] == 0
    assert d['full_test_clean_malicious_detection_rate'] == 1.0


def test_defense_paired_operational_differences_supports(tmp_path):
    root, runs = _defense_fixture(tmp_path)
    report = summarize_comparisons(experiment_dir=root, runs=runs, mode='defense',
                                   reference='clean', expected_seeds=[1, 2])
    group = report['defense_groups'][0]
    assert group['per_seed'][0]['defense']['derived_operational_metrics']['full_test_malicious_support'] == 3
    delta = group['paired_deltas'][0]['defense_minus_clean']
    assert 'full_test_clean_malicious_detection_rate' in delta
    assert 'full_test_constraint_gated_defended_malicious_false_negative_rate' in delta
    assert 'full_test_clean_to_gated_accuracy_drop' in delta
    assert group['inference']['p_value'] is None


def test_undefined_and_single_finite_mcc_sample_sd(tmp_path):
    root, runs = _fixture(tmp_path)
    _update_report(runs['pgd'], 1, lambda d: d['metrics'].update(
        full_test_clean_mcc=.6, full_test_constraint_gated_defended_mcc=.5))
    result = summarize_comparisons(experiment_dir=root, runs=runs,
                                   reference='pgd', expected_seeds=[1,2])
    arms = result['attack_groups'][0]['arms']
    a = arms['pgd']['metrics']['full_test_clean_to_gated_mcc_drop']
    assert a['n_finite'] == 1 and a['mean'] == pytest.approx(.1) and a['std'] is None
    b = arms['fgsm']['metrics']['full_test_clean_to_gated_mcc_drop']
    assert b == {'n_finite': 0, 'mean': None, 'std': None}
    out = tmp_path / 'reports' / 'comparison.json'
    write_report(result, out)
    md = (out.parent / 'comparison_summary.md').read_text()
    assert '0.1000 ± undefined (n=1)' in md
    assert 'undefined (n=0)' in md
    with (out.parent / 'attack_summary.csv').open() as f:
        records = list(csv.DictReader(f))
    record = next(r for r in records if r['arm'] == 'fgsm' and r['metric'] == 'full_test_clean_to_gated_mcc_drop')
    assert record['n_finite'] == '0' and record['mean'] == '' and record['std'] == ''


# Minimal follow-up: presentation-only precision and worker seed labels.
@pytest.mark.parametrize(('number', 'expected'), [
    (1e-9, '1.000e-09'), (-1e-9, '-1.000e-09'),
    (1e-190, '1.000e-190'), (-1e-190, '-1.000e-190'),
    (0.0, '0.0000'),
])
def test_nonzero_tiny_values_never_format_as_zero(number, expected):
    assert _md_value(number) == expected


def test_tiny_signed_delta_and_undefined_sd_are_distinct():
    text = _md_stat({'mean': -1e-11, 'std': None, 'n_finite_pairs': 1},
                    signed=True, paired=True)
    assert '-1.000e-11 ± undefined (n=1)' == text
    assert _md_value(1e-190, signed=True) == '+1.000e-190'
    assert _md_value(-1e-190, signed=True) == '-1.000e-190'
    assert _md_value(0.0, signed=True) == '+0.0000'
    assert _md_value(None) == 'undefined'
    assert _md_value(float('nan')) == 'undefined'


def test_tiny_physical_and_normalized_budget_survive_markdown(tmp_path):
    root, runs = _fixture(tmp_path)
    for seed in (1, 2):
        _update_report(runs['pgd'], seed, lambda d: (
            d['metrics'].update(physical_successful_sample_count=1,
                                physical_successful_mean_linf=1e-190),
            d['protocol']['final_hard_budget'].update(epsilon=1e-8)))
    # Keep the synthetic native config and recorded budget consistent.
    config_path = runs['pgd'] / 'resolved_config.json'
    config = json.loads(config_path.read_text())
    config['attack']['epsilon'] = 1e-8
    config_path.write_text(json.dumps(config))
    _refresh_registered_outputs(root)
    result = summarize_comparisons(experiment_dir=root, runs=runs, mode='attack',
                                   expected_seeds=[1, 2], reference='pgd')
    group = result['attack_groups'][0]
    assert group['arms']['pgd']['native_budget_by_seed'][0]['epsilon'] == 1e-8
    assert group['arms']['pgd']['metrics']['physical_successful_mean_linf']['mean'] == 1e-190
    out = tmp_path / 'reports' / 'comparison.json'
    write_report(result, out)
    md = (out.parent / 'comparison_summary.md').read_text()
    assert '1.000e-190' in md
    assert 'ε=1.000e-08' in md
    assert 'ε=0.0000' not in md
    machine = json.loads(out.read_text())
    assert machine['attack_groups'][0]['arms']['pgd']['native_budget_by_seed'][0]['epsilon'] == 1e-8
    assert machine['attack_groups'][0]['arms']['pgd']['metrics']['physical_successful_mean_linf']['mean'] == 1e-190
    with (out.parent / 'attack_summary.csv').open() as f:
        metric = next(x for x in csv.DictReader(f) if
                      x['arm'] == 'pgd' and x['metric'] == 'physical_successful_mean_linf')
    assert float(metric['mean']) == 1e-190


def test_tiny_paired_delta_is_visible_in_markdown(tmp_path):
    root, runs = _fixture(tmp_path)
    result = summarize_comparisons(experiment_dir=root, runs=runs, mode='attack',
                                   expected_seeds=[1, 2], reference='pgd')
    # Isolate the Markdown projection: use a synthesized descriptive statistic
    # rather than modifying the genuine discrete feasible-ASR arithmetic.
    summary = result['attack_groups'][0]['across_seed_descriptive']['fgsm_minus_pgd']
    summary.update(mean=-1e-11, std=1e-190)
    out = tmp_path / 'reports' / 'comparison.json'
    write_report(result, out)
    md = (out.parent / 'comparison_summary.md').read_text()
    assert '-1.000e-11 ± 1.000e-190 (n=2)' in md
    assert '+0.0000' not in _md_stat({'mean': -1e-11, 'std': None,
                                     'n_finite_pairs': 1}, signed=True, paired=True)


def test_varying_native_budgets_show_actual_worker_seed_ids(tmp_path):
    root, runs = _fixture(tmp_path)
    result = summarize_comparisons(experiment_dir=root, runs=runs, mode='attack',
                                   expected_seeds=[1, 2], reference='pgd')
    group = result['attack_groups'][0]
    # Test the presentation independently of the registered fixture IDs.
    group['seeds'] = [7, 13]
    budgets = group['arms']['pgd']['native_budget_by_seed']
    budgets[1] = dict(budgets[1], epsilon=0.02)
    out = tmp_path / 'reports' / 'comparison.json'
    write_report(result, out)
    md = (out.parent / 'comparison_summary.md').read_text()
    assert 'seed 7:' in md and 'seed 13:' in md
    assert 'seed 1:' not in md and 'seed 2:' not in md
    assert 'ε=0.0400' in md and 'ε=0.0200' in md


def _paired_fixture(tmp_path: Path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    arms = []
    for name in ('left', 'right'):
        run = store.root / 'executions' / name
        (run / 'per_seed').mkdir(parents=True)
        (run / 'resolved_config.json').write_text('{}', encoding='utf-8')
        report = {'protocol': {key: 'same' for key in _COMMON_PROTOCOL_KEYS}}
        report['protocol'].update(target_label=0, strict_constraints=True,
                                  comparable_budget_id='same_locked_budget', final_hard_budget=None)
        (run / 'per_seed/evaluate_seed_1.json').write_text(json.dumps(report), encoding='utf-8')
        np.savez_compressed(run / 'per_seed/matched_outcomes_seed1.npz',
                            sample_ids=np.array(['a', 'b', 'c']),
                            true_labels=np.array([1, 1, 0]),
                            clean_predictions=np.array([1, 1, 0]),
                            constraint_gated_defended_predictions=np.array([0, 1, 0]) if name == 'right'
                            else np.array([1, 1, 0]),
                            accepted_mask=np.array([True, True, True]),
                            scored_mask=np.array([True, True, True]),
                            group_ids=np.array([], dtype=str))
        store.record_execution(name, action='evaluate_attack', seeds=[1], output_dir=run)
        store.finish_execution(name, success=True)
        arms.append(run)
    return store, arms


def test_paired_comparison_authenticates_registered_outcomes(tmp_path):
    _store, (left, right) = _paired_fixture(tmp_path)
    assert compare_run_dirs(left, right, replicates=20)['per_seed'][0]['eligible'] == 2
    file = right / 'per_seed/matched_outcomes_seed1.npz'
    with np.load(file) as saved:
        fields = {name: saved[name] for name in saved.files}
    fields['constraint_gated_defended_predictions'][0] = 1
    np.savez_compressed(file, **fields)
    with pytest.raises(ValueError, match='SHA-256'):
        compare_run_dirs(left, right, replicates=20)


def test_paired_comparison_refuses_running_execution(tmp_path):
    store, (left, right) = _paired_fixture(tmp_path)
    manifest = store.read()
    manifest['executions']['right']['status'] = 'running'
    store.manifest_file.write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='completed'):
        compare_run_dirs(left, right, replicates=10)


def _commit_outputs(root: Path) -> None:
    """Simulate the existing ExperimentStore.finish_execution commitment format."""
    manifest_path = root / 'experiment_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest['executions'].values():
        directory = root / entry['path']
        paths = [directory / 'resolved_config.json']
        paths.extend(sorted((directory / 'per_seed').glob('evaluate_seed_*.json')))
        paths.extend(sorted((directory / 'per_seed').glob('matched_outcomes_seed*.npz')))
        entry['output_sha256'] = {
            path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths
        }
    manifest_path.write_text(json.dumps(manifest))


def test_registered_reporting_accepts_unchanged_bytes(tmp_path):
    root, runs = _fixture(tmp_path, n_seeds=1)
    _commit_outputs(root)
    result = summarize_native_runs(runs, experiment_dir=root, expected_seeds=(1,))
    assert len(result['per_seed']) == 1


def test_reporter_refuses_tampered_oracle_measurement(tmp_path):
    root, runs = _fixture(tmp_path, n_seeds=1)
    _commit_outputs(root)
    path = runs['pgd'] / 'per_seed/evaluate_seed_1.json'
    report = json.loads(path.read_text())
    report['metrics']['surrogate_generation_inference_records'] += 10
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='SHA-256.*evaluate_seed_1'):
        summarize_native_runs(runs, experiment_dir=root, expected_seeds=(1,))


def test_reporter_refuses_uncommitted_outputs(tmp_path):
    root, runs = _fixture(tmp_path, n_seeds=1)
    # Completed synthetic entries lacking producer commitments must not be trusted.
    manifest_path = root / 'experiment_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest['executions'].values():
        entry.pop('output_sha256', None)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='registered output SHA-256'):
        summarize_native_runs(runs, experiment_dir=root, expected_seeds=(1,))


def test_reporter_refuses_mismatched_outcome_npz(tmp_path):
    root, runs = _fixture(tmp_path, n_seeds=1)
    _commit_outputs(root)
    path = runs['pgd'] / 'per_seed/matched_outcomes_seed1.npz'
    with path.open('ab') as stream:
        stream.write(b'unregistered extra bytes')
    with pytest.raises(ValueError, match='SHA-256.*matched_outcomes_seed1'):
        summarize_native_runs(runs, experiment_dir=root, expected_seeds=(1,))


def test_discovery_refuses_tampered_resolved_config(tmp_path):
    root, runs = _fixture(tmp_path, n_seeds=1)
    _commit_outputs(root)
    path = runs['pgd'] / 'resolved_config.json'
    config = json.loads(path.read_text())
    config['unregistered_note'] = 'edited'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='SHA-256.*resolved_config'):
        select_completed_executions(root, expected_seeds=(1,))
