"""Read-only, matched native-configuration comparison (not equal-budget inference)."""
from __future__ import annotations

from core.exceptions import ConfigurationError

import copy
import hashlib
import json

import numpy as np
import pytest

from core.provenance import _digest_strings
from scripts.native_recipe_report import summarize_native_runs


def _refresh_registered_outputs(root):
    """Commit each synthetic completed execution exactly as the production store does."""
    manifest_path = root / 'experiment_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest['executions'].values():
        if entry['status'] != 'completed':
            continue
        directory = root / entry['path']
        if not (directory / 'resolved_config.json').is_file():
            continue
        outputs = [directory / 'resolved_config.json']
        outputs.extend(sorted((directory / 'per_seed').glob('evaluate_seed_*.json')))
        outputs.extend(sorted((directory / 'per_seed').glob('matched_outcomes_seed*.npz')))
        entry['output_sha256'] = {
            path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in outputs
        }
    manifest_path.write_text(json.dumps(manifest))


def _fixture(tmp_path, *, n_seeds=2):
    root = tmp_path / 'experiment'
    (root / 'splits').mkdir(parents=True)
    runs = {'pgd': root / 'executions' / 'pgd', 'fgsm': root / 'executions' / 'fgsm'}
    registry = {
        'experiment_id': root.name, 'source_revision_sha256': 'revision',
        'splits': {}, 'artifacts': {},
        'executions': {name: {'action': 'evaluate_attack', 'status': 'completed',
                             'seeds': list(range(1, n_seeds + 1)),
                             'path': f'executions/{name}'} for name in runs},
    }
    for seed in range(1, n_seeds + 1):
        ids = [f's{seed}_a', f's{seed}_b', f's{seed}_c', f's{seed}_d']
        split = {
            'seed': seed, 'train_ids': [f'train{seed}'],
            'validation_ids': [f'valid{seed}'], 'test_ids': ids,
            'physical_identity': {'source_sha256': 'source', 'group_ids_sha256': None},
        }
        sp = root / 'splits' / f'seed{seed}.json'
        sp.write_text(json.dumps(split))
        canonical = json.dumps(split, sort_keys=True, separators=(',', ':')).encode()
        registry['splits'][str(seed)] = {
            'path': f'splits/seed{seed}.json',
            'sha256': hashlib.sha256(canonical).hexdigest(),
        }
        target_sha = hashlib.sha256(f'target{seed}'.encode()).hexdigest()
        registry['artifacts'][f'model:checkpoints/targets/mlp/none/seed{seed}/nids.pt'] = {
            'kind': 'model', 'seed': seed, 'split_seed': seed, 'sha256': target_sha,
        }
        for attack_name, run in runs.items():
            per_seed = run / 'per_seed'
            per_seed.mkdir(parents=True, exist_ok=True)
            epsilon = .04 if attack_name == 'pgd' else .01
            protocol = {
                'experiment_id': root.name, 'source_revision_sha256': 'revision',
                'budget_profile': 'research', 'strict_constraints': True,
                'evaluation_status': 'strict_feasible_benchmark',
                'target_checkpoint_sha256': target_sha,
                'surrogate_checkpoint_sha256': 'trained_surrogate',
                'dataset_source_sha256': 'source', 'manifest_sha256': f'manifest{seed}',
                'selected_test_ids_sha256': _digest_strings(ids),
                'class_mapping_sha256': 'class', 'physical_transformation_sha256': 'transform',
                'target_architecture_params_sha256': 'model_params',
                'threat_model_id': 'feature_space', 'attack_access': 'transfer',
                'strict_multiclass': True, 'target_label': 0,
                'sequence_policy': 'first_20_real_packets',
                'final_budget_policy_version': 'post_projection_hard_budget_v1',
                'padding_occupancy_policy_version': 'canonical_prefix_v1',
                'query_accounting_policy_version': 'observed_oracle_operations_v1',
                'classification_metric_policy_version': 'support_aware_multiclass_v1',
                'split_policy_version': 'audited_class_coverage_v1',
                'seed_roles': {'split': seed, 'target_model': seed, 'worker_replica': seed,
                               'surrogate': seed, 'attack': seed, 'detector': None},
                'target_defense_mode': 'none', 'detector_artifact': None,
                'attack_name': attack_name,
                'final_hard_budget': {'norm': 'linf', 'epsilon': epsilon, 'domain': 'normalized',
                                      'normalization_sha256': 'normalizer'},
                'comparable_budget_id': None,
            }
            # Two eligible attacks, including a rejected one. PGD succeeds once;
            # FGSM never succeeds. A malicious-to-malicious flip is not evasion.
            accepted = np.array([True, False, True, True])
            defended = np.array([0, 1, 1, 0]) if attack_name == 'pgd' else np.array([1, 1, 2, 0])
            true = np.array([1, 1, 2, 0])
            clean = np.array([1, 1, 1, 0])
            # True malicious labels 1,1,2: eligible only first two.
            report = {'seed': seed, 'protocol': protocol, 'target_model': 'mlp',
                      'metrics': {'full_test_sample_count': 4, 'attack_eligible_sample_count': 2,
                                  'feasible_eligible_sample_count': 1,
                                  'successful_sample_count': 1 if attack_name == 'pgd' else 0,
                                  'asr': .5 if attack_name == 'pgd' else 0.,
                                  'mean_l2': .2, 'surrogate_generation_inference_records': 4}}
            (per_seed / f'evaluate_seed_{seed}.json').write_text(json.dumps(report))
            np.savez_compressed(per_seed / f'matched_outcomes_seed{seed}.npz',
                                sample_ids=np.array(ids), true_labels=true, clean_predictions=clean,
                                constraint_gated_defended_predictions=defended,
                                accepted_mask=accepted, scored_mask=accepted,
                                group_ids=np.array([], dtype=str))
    (root / 'experiment_manifest.json').write_text(json.dumps(registry))
    for attack, run in runs.items():
        (run / 'resolved_config.json').write_text(json.dumps({
            'attack': {'name': attack, 'epsilon': .04 if attack == 'pgd' else .01,
                       'steps': 40 if attack == 'pgd' else 1, 'targeted': attack == 'pgd'},
            'budget': {'name': 'research'}, 'seeds': list(range(1, n_seeds + 1)),
            'evaluation': {'strict_constraints': True, 'max_samples': None},
            'model': {'name': 'mlp', 'params': {'hidden': 32}, 'training': {'defense_mode': 'none'}},
            'detector': {'name': 'none'},
            'experiment_dir': str(root),
        }))
    _refresh_registered_outputs(root)
    return root, runs


def test_native_different_epsilon_paired_and_rejected_counted_as_failures(tmp_path):
    root, runs = _fixture(tmp_path)
    report = summarize_native_runs(runs, experiment_dir=root, expected_seeds=(1, 2))
    assert report['status'] == 'descriptive_native_configuration_comparison'
    assert report['inference']['status'] == 'descriptive_overlapping_or_unverified_units'
    assert report['recipes']['pgd']['resolved_attack']['epsilon'] == .04
    assert report['recipes']['fgsm']['resolved_attack']['epsilon'] == .01
    pgd = report['per_seed'][0]['pgd']
    assert pgd['eligible'] == 2 and pgd['accepted_eligible'] == 1
    assert pgd['successes'] == 1 and pgd['asr'] == .5
    assert pgd['conditional_asr'] == 1.
    assert report['paired_deltas'][0]['fgsm_minus_pgd'] == -.5


@pytest.mark.parametrize('mutation', ['target_sha', 'test_ids', 'strict', 'smoke',
                                      'source', 'mask_mismatch', 'bad_digest', 'incomplete'])
def test_native_report_refuses_unmatched_or_invalid_research(tmp_path, mutation):
    root, runs = _fixture(tmp_path)
    if mutation == 'incomplete':
        with np.load(runs['fgsm'] / 'per_seed/matched_outcomes_seed1.npz') as inp:
            fields = {name: inp[name] for name in inp.files}
        for key in ('sample_ids', 'true_labels', 'clean_predictions',
                    'constraint_gated_defended_predictions', 'accepted_mask', 'scored_mask'):
            fields[key] = fields[key][:-1]
        np.savez_compressed(runs['fgsm'] / 'per_seed/matched_outcomes_seed1.npz', **fields)
    elif mutation in {'test_ids', 'mask_mismatch'}:
        path = runs['fgsm'] / 'per_seed/matched_outcomes_seed1.npz'
        with np.load(path) as inp:
            fields = {name: inp[name] for name in inp.files}
        if mutation == 'test_ids':
            fields['sample_ids'][0] = 'wrong'
        else:
            fields['scored_mask'][1] = True
        np.savez_compressed(path, **fields)
    else:
        path = runs['fgsm'] / 'per_seed/evaluate_seed_1.json'
        report = json.loads(path.read_text())
        p = report['protocol']
        if mutation == 'target_sha': p['target_checkpoint_sha256'] = 'different'
        if mutation == 'strict': p['strict_constraints'] = False
        if mutation == 'smoke': p['budget_profile'] = 'smoke'
        if mutation == 'source': p['dataset_source_sha256'] = 'other'
        if mutation == 'bad_digest': p['selected_test_ids_sha256'] = 'wrong_digest'
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        summarize_native_runs(runs, experiment_dir=root, expected_seeds=(1, 2))


def test_native_report_ignores_descriptive_source_revision(tmp_path):
    root, runs = _fixture(tmp_path)
    registry = json.loads((root / 'experiment_manifest.json').read_text())
    registry['source_revision_sha256'] = 'source-at-creation'
    (root / 'experiment_manifest.json').write_text(json.dumps(registry))
    for index, run in enumerate(runs.values()):
        for seed in (1, 2):
            path = run / 'per_seed' / f'evaluate_seed_{seed}.json'
            report = json.loads(path.read_text())
            report['protocol']['source_revision_sha256'] = f'code-revision-{index}'
            path.write_text(json.dumps(report))
    _refresh_registered_outputs(root)
    result = summarize_native_runs(runs, experiment_dir=root, expected_seeds=(1, 2))
    assert result['per_seed']


def test_native_zero_eligible_rate_is_json_null_not_zero(tmp_path):
    root, runs = _fixture(tmp_path, n_seeds=1)
    for run in runs.values():
        npz = run / 'per_seed/matched_outcomes_seed1.npz'
        with np.load(npz) as saved:
            arrays = {key: saved[key] for key in saved.files}
        # No malicious records are correctly classified at baseline.
        arrays['clean_predictions'] = np.array([0, 0, 0, 0], dtype=np.int64)
        arrays['constraint_gated_defended_predictions'] = np.array([0, 0, 0, 0], dtype=np.int64)
        np.savez_compressed(npz, **arrays)
        report_path = run / 'per_seed/evaluate_seed_1.json'
        report = json.loads(report_path.read_text())
        report['metrics'].update({'attack_eligible_sample_count': 0,
                                  'feasible_eligible_sample_count': 0,
                                  'successful_sample_count': 0, 'asr': None})
        report_path.write_text(json.dumps(report))
    _refresh_registered_outputs(root)
    result = summarize_native_runs(runs, experiment_dir=root, expected_seeds=(1,))
    assert result['per_seed'][0]['pgd']['asr'] is None
    assert result['per_seed'][0]['fgsm']['conditional_asr'] is None
    assert result['paired_deltas'][0]['fgsm_minus_pgd'] is None
    json.dumps(result, allow_nan=False)


def test_native_report_refuses_explicit_bounded_native_population(tmp_path):
    root, runs = _fixture(tmp_path, n_seeds=1)
    selected = runs['pgd'] / 'per_seed' / 'evaluate_seed_1.json'
    report = json.loads(selected.read_text())
    report['protocol']['evaluation_population'] = 'selected_registered_test_nonbenign'
    report['protocol']['evaluation_status'] = 'native_registered_operational_bounded'
    selected.write_text(json.dumps(report))
    _refresh_registered_outputs(root)
    with pytest.raises(ValueError, match='incomplete native cohort'):
        summarize_native_runs(runs, experiment_dir=root, expected_seeds=(1,))


def test_paired_report_refuses_explicit_bounded_native_population(tmp_path):
    from scripts.paired_compare import compare_run_dirs

    _, runs = _fixture(tmp_path, n_seeds=1)
    selected = runs['pgd'] / 'per_seed' / 'evaluate_seed_1.json'
    report = json.loads(selected.read_text())
    report['protocol']['evaluation_population'] = 'selected_registered_test_nonbenign'
    selected.write_text(json.dumps(report))
    # This historical fixture has a descriptive, not ExperimentStore-managed
    # registry. Registered paired comparison now refuses it before protocol use.
    with pytest.raises(ConfigurationError, match='Unsupported experiment manifest version'):
        compare_run_dirs(runs['pgd'], runs['fgsm'], replicates=10)
