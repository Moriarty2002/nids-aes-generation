"""Registered A2PM training/evaluation admission: no stale source or target oracle."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from core.exceptions import ConfigurationError
from runtime.experiment import ExperimentStore
from workflow.preflight import preflight_action
from test_experiment_run import _publish_fake, _manifest
from test_post_audit import trained_active_pair


ROOT = Path(__file__).resolve().parents[1]


def _attack(tmp_path, **changes):
    config = OmegaConf.create({'experiment_dir': str(tmp_path),
                               'attack': OmegaConf.load(ROOT / 'configs/attack/a2pm.yaml')})
    for name, value in changes.items():
        OmegaConf.update(config, 'attack.params.' + ('patterns.0.ratio' if name=='interval_ratio' else name), value)
    return OmegaConf.to_container(config, resolve=True)['attack']


def test_a2pm_variant_and_checkpoint_are_resolved_and_registry_safe(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    a = _attack(store.root)
    b = _attack(store.root, interval_ratio=0.2)
    c = _attack(store.root, patience=3)
    assert len({a['variant'], b['variant'], c['variant']}) == 3
    for config in (a, b, c):
        expected = store.generator_path('a2pm', config['variant'], 7)
        assert store.validate_template(config['checkpoint'], expected, 7, role='attack') == expected
        assert '{' not in config['variant'] and '}' not in config['variant']


def test_a2pm_preflight_demands_registered_generator_before_evaluation(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    _publish_fake(store, 'mlp', seed=7, split=_manifest(seed=7))
    _publish_fake(store, 'jmila_surrogate', seed=7, split=_manifest(seed=7), role='surrogates')
    attack = _attack(store.root)
    config = {'model': {'name': 'mlp', 'training': {'defense_mode': 'none'},
                        'checkpoint': str(store.root / 'checkpoints/targets/mlp/none/seed{seed}/nids.pt')},
              'surrogate_model': {'name': 'jmila_surrogate', 'enabled': True,
                                  'checkpoint': str(store.root / 'checkpoints/surrogates/jmila_surrogate/none/seed{seed}/nids.pt')},
              'attack': attack, 'evaluation': {'attack_access': 'transfer'}}
    with pytest.raises(ConfigurationError, match='(Unregistered generator|generator checkpoint)'):
        preflight_action(store, config, 'evaluate_attack', [7])


def test_a2pm_requires_registered_provenance_and_v5_payload(tmp_path):
    from attacks.feature_space.a2pm import A2PMAttack, _FORMAT_VERSION
    assert _FORMAT_VERSION == 5
    path = tmp_path / 'seed7.pt'
    state = {'attack_name': 'a2pm', 'format_version': 5, 'seed': 7,
             'feature_names': ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL'),
             'artifact_provenance': {'authorized_source_state_sha256': 'other'}}
    torch.save(state, path)
    attack = A2PMAttack(feature_names=state['feature_names'], checkpoint=str(path))
    attack.expected_provenance = {'authorized_source_state_sha256': 'actual'}
    with pytest.raises(ConfigurationError, match='provenance'):
        attack._load_patterns(7)
    assert attack._loaded_path is None
    # Old v3 artifacts are explicitly incompatible, even when their patterns look usable.
    state['format_version'] = 3
    state['artifact_provenance'] = attack.expected_provenance
    torch.save(state, path)
    with pytest.raises(ValueError, match='format'):
        attack._load_patterns(7)


@pytest.mark.parametrize('field', [
    'authorized_source_state_sha256', 'authorized_source_checkpoint_sha256',
    'training_ids_sha256', 'split_manifest_sha256', 'dataset_identity',
    'class_mapping', 'feature_names', 'input_shape', 'algorithm_config_sha256',
])
def test_a2pm_loader_rejects_wrong_provenance_component_before_pattern_inference(tmp_path, field):
    from attacks.feature_space.a2pm import A2PMAttack
    names = ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')
    expected = dict(
        authorized_source_state_sha256='a' * 64,
        authorized_source_checkpoint_sha256='b' * 64,
        training_ids_sha256='c' * 64,
        split_manifest_sha256='d' * 64,
        dataset_identity={'source_sha256': 'fixture'},
        class_mapping={'benign': 0, 'attack': 1},
        feature_names=list(names), input_shape=[120], algorithm_config_sha256='e' * 64,
    )
    actual = copy.deepcopy(expected)
    actual[field] = 'wrong-recorded-source'  # Rejects even if the physical pattern arrays look valid.
    path = tmp_path / 'seed4.pt'
    torch.save(dict(attack_name='a2pm', format_version=5, seed=4,
                    artifact_provenance=actual, feature_names=names), path)
    attack = A2PMAttack(feature_names=names, checkpoint=str(path))
    attack.expected_provenance = expected
    with pytest.raises(ConfigurationError, match='provenance'):
        attack._load_patterns(4)
    assert attack._loaded_path is None


def test_a2pm_train_evaluate_registered_synthetic_split(trained_active_pair):
    from workflow.train import train_attack_seed
    from workflow.evaluate import evaluate_attack_seed
    cfg, surrogate, location = trained_active_pair
    store = ExperimentStore(location / 'experiment', dataset='ciciomt2024')
    # Variant must identify the new iteration setting and be fully resolved.
    cfg['attack'] = _attack(store.root, max_iterations=2)
    cfg['attack']['immutable_features'] = ['DIR', 'FLG']
    cfg['output_dir'] = str(location / 'a2pm_training')
    result = train_attack_seed(config=cfg, seed=4, gpu='cpu')
    path = store.generator_path('a2pm', cfg['attack']['variant'], 4)
    assert result['a2pm_trained_classes'] >= 1
    assert store.require('generator', path, seed=4, configuration=cfg['attack'])['seed'] == 4
    payload = torch.load(path, map_location='cpu', weights_only=True)
    assert payload['format_version'] == 5
    origin = payload['artifact_provenance']
    assert origin['source_role'] == 'surrogate_model'
    assert origin['training_ids_sha256'] and origin['split_manifest_sha256']
    assert origin['authorized_source_state_sha256']
    cfg['output_dir'] = str(location / 'a2pm_evaluation')
    outcome = evaluate_attack_seed(config=cfg, seed=4, gpu='cpu')
    assert outcome['full_test_sample_count'] == 8
    assert outcome['target_adversarial_scored_inference_records'] >= 0
    assert outcome['surrogate_generation_inference_records'] >= 0
    events = []
    with_progress = copy.deepcopy(cfg)
    with_progress['output_dir'] = str(location / 'a2pm_evaluation_with_progress')
    traced = evaluate_attack_seed(config=with_progress, seed=4, gpu='cpu',
                                  progress=lambda *args, **kw: events.append((args, kw)))
    assert events
    for key in ('asr', 'attack_eligible_sample_count', 'successful_sample_count',
                'surrogate_generation_inference_calls', 'surrogate_generation_inference_records',
                'surrogate_generation_gradient_forward_records',
                'target_clean_inference_records', 'target_adversarial_scored_inference_records',
                'scored_sample_count', 'rejected_sample_count'):
        assert traced[key] == outcome[key], key
    base_npz = Path(cfg['output_dir']) / 'per_seed' / 'matched_outcomes_seed4.npz'
    traced_npz = Path(with_progress['output_dir']) / 'per_seed' / 'matched_outcomes_seed4.npz'
    with np.load(base_npz, allow_pickle=False) as baseline, np.load(traced_npz, allow_pickle=False) as enabled:
        assert baseline.files == enabled.files
        for key in baseline.files:
            np.testing.assert_array_equal(baseline[key], enabled[key], err_msg=key)
    # No model can be used for a generator without independent surrogate admission.
    no_surrogate = copy.deepcopy(cfg)
    no_surrogate.pop('surrogate_model')
    with pytest.raises(ConfigurationError, match='surrogate'):
        train_attack_seed(config=no_surrogate, seed=5, gpu='cpu')


def test_a2pm_source_state_provenance_is_not_a_pattern_parameter(tmp_path):
    from attacks.feature_space.a2pm import A2PMAttack
    attack = A2PMAttack(feature_names=('PL','IAT','DIR','WIN','FLG','TTL'))
    with pytest.raises((ValueError, ConfigurationError), match='(checkpoint|registered)'):
        attack._checkpoint_for_seed(5)


def test_matrix_schedules_a2pm_as_offline_with_correct_counts_and_fails_fast(tmp_path):
    runner = ROOT / 'scripts/run_matrix_benchmark.sh'
    source = tmp_path / 'dummy.parquet'
    source.write_bytes(b'fixture, not real Parquet')
    fake_python = tmp_path / 'fake_python.sh'
    log = tmp_path / 'commands.log'
    fake_python.write_text('#!/usr/bin/env bash\n'
                           'if [[ "$1" == "-c" ]]; then exit 0; fi\n'
                           'printf "%s\\n" "$*" >> "$CAPTURE"\n'
                           'if [[ "${FAIL_TRAIN_A2PM:-0}" == 1 && " $* " == *"action=train_attack"* ]]; then exit 11; fi\n')
    fake_python.chmod(0o755)
    for profile in ('smoke', 'research'):
        env = {**os.environ, 'PYTHON_BIN': str(fake_python), 'CAPTURE': str(log),
               'TARGET_MODELS': 'mlp', 'ATTACK_MATRIX': 'a2pm pgd',
               'BUDGET_PROFILE': profile, 'DATASET_PARQUET': str(source),
               'EXPERIMENT_DIR': str(tmp_path / profile), 'AUTO_COMPARE': '0',
               'PROGRESS': 'off'}
        log.unlink(missing_ok=True)
        output = subprocess.run(['bash', str(runner)], env=env, capture_output=True, text=True)
        assert output.returncode == 0, output.stderr
        commands = log.read_text().splitlines()
        assert len(commands) == 5  # surrogate + target + A2PM fit + two evaluations
        fit = [i for i, command in enumerate(commands) if 'action=train_attack' in command]
        assert len(fit) == 1 and 'attack=a2pm' in commands[fit[0]]
        assert 'model=jmila_surrogate' in commands[fit[0]]
        assert fit[0] > 0 and fit[0] < next(i for i,c in enumerate(commands) if 'action=evaluate_attack' in c and 'attack=a2pm' in c)
        assert '5 commands' in output.stdout
        env['FAIL_TRAIN_A2PM'] = '1'
        log.unlink(missing_ok=True)
        failed = subprocess.run(['bash', str(runner)], env=env, capture_output=True, text=True)
        assert failed.returncode == 11
        assert not any('action=evaluate_attack' in c for c in log.read_text().splitlines())


def test_a2pm_research_profile_registered_evaluation_and_native_report(trained_active_pair):
    """Synthetic research-policy membership and complete registered outputs, not real efficacy."""
    from workflow.train import train_nids_seed, train_attack_seed
    from workflow.evaluate import evaluate_attack_seed
    from scripts.native_recipe_report import summarize_comparisons

    cfg, original_source, root = trained_active_pair
    store = ExperimentStore(root / 'separate_research_experiment', dataset='ciciomt2024', create=True)
    source = copy.deepcopy(original_source)
    source['experiment_dir'] = str(store.root)
    source['model']['checkpoint'] = str(store.model_path('jmila_surrogate', 'none', 4, role='surrogates'))
    source['budget'] = {'name': 'research'}
    source['output_dir'] = str(root / 'research_surrogate_training')
    target = copy.deepcopy(cfg)
    target['experiment_dir'] = str(store.root)
    target['model']['checkpoint'] = str(store.model_path('mlp', 'none', 4))
    target['surrogate_model']['checkpoint'] = source['model']['checkpoint']
    target['budget'] = {'name': 'research'}
    target['output_dir'] = str(root / 'research_target_training')
    train_nids_seed(config=source, seed=4, gpu='cpu')
    train_nids_seed(config=target, seed=4, gpu='cpu')
    target['attack'] = _attack(store.root, max_iterations=2)
    target['attack']['immutable_features'] = ['DIR', 'FLG']
    target['output_dir'] = str(root / 'research_a2pm_fit')
    train_attack_seed(config=target, seed=4, gpu='cpu')

    original_metrics = {}
    for attack_name in ('a2pm', 'pgd'):
        run = copy.deepcopy(target)
        if attack_name == 'pgd':
            run['attack'] = {'name': 'pgd', 'variant': 'small_strict', 'epsilon': .01,
                             'alpha': .005, 'steps': 1, 'targeted': True,
                             'target_label': 0, 'immutable_features': ['DIR','FLG']}
        run['output_dir'] = str(store.root / 'executions' / attack_name)
        run['seeds'] = [4]
        run['evaluation']['max_samples'] = None
        directory = Path(run['output_dir'])
        directory.mkdir(parents=True)
        store.record_execution(attack_name, action='evaluate_attack', seeds=[4], output_dir=directory)
        (directory / 'resolved_config.json').write_text(json.dumps(run, sort_keys=True))
        metrics = evaluate_attack_seed(config=run, seed=4, gpu='cpu')
        assert metrics['full_test_sample_count'] == 8
        assert metrics['target_adversarial_scored_inference_records'] == metrics['scored_sample_count']
        if attack_name == 'a2pm':
            assert metrics['surrogate_generation_gradient_forward_records'] == 0
        original_metrics[attack_name] = metrics
        store.finish_execution(attack_name, success=True)
    result = summarize_comparisons(experiment_dir=store.root, expected_seeds=[4],
                                   discover=True, mode='attack', reference='pgd')
    assert len(result['attack_groups']) == 1
    group = result['attack_groups'][0]
    assert set(group['arm_labels']) == {'a2pm', 'pgd'}
    assert group['per_seed'][0]['a2pm']['test_count'] == 8
    assert group['per_seed'][0]['a2pm']['scored_count'] == int(original_metrics['a2pm']['scored_sample_count'])
    assert group['inference']['p_value'] is None
