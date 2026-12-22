"""Regression checks for immutable, paired, versioned experiment runs."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil

import pytest
from omegaconf import OmegaConf

from core.exceptions import ConfigurationError
from runtime.experiment import ExperimentStore, create_experiment_dir
from test_registered_model_and_source_contracts import trained_active_pair
import torch
from runtime.checkpoints import _load_checkpoint
from runtime.factory import _build_model


def _manifest(seed=7, *, flatten=False, test_ids=('flow-8', 'flow-9')):
    return {
        'seed': seed,
        'identity': {
            'source_sha256': 'ab' * 32,
            'group_ids_sha256': None,
            'feature_names': ['PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL'],
            'transformation': {'sequence_length': 20, 'flatten': flatten,
                               'sequence_policy': 'first_20_real_packets'},
        },
        'train_ids': ['flow-1', 'flow-2'],
        'validation_ids': ['flow-3'],
        'test_ids': list(test_ids),
    }


def _publish_fake(store, name='mlp', *, seed=7, split=None, role=None):
    path = store.model_path(name, 'none', seed, role=role)
    staging = store.new_staging_directory(path.parent)
    (staging / 'nids.pt').write_bytes(b'dummy model bytes (unit test only)')
    (staging / 'training_provenance.json').write_text('{"classes": ["benign", "attack"]}')
    (staging / 'split_manifest.json').write_text('{"seed": 7}')
    store.publish_model(staging, path, split or _manifest(),
                        state_sha256='fake-model-state', seed=seed,
                        split_hash='fake-source-manifest-hash')
    return path


def test_versioned_experiment_initialization_requires_explicit_selection(tmp_path):
    first = create_experiment_dir(tmp_path)
    second = create_experiment_dir(tmp_path)
    assert first != second and first.name.startswith('experiment_')
    with pytest.raises(ConfigurationError, match='Missing experiment_manifest'):
        ExperimentStore(first)
    store = ExperimentStore(first, dataset='ciciomt2024', create=True)
    assert store.read()['schema_version'] == 1
    with pytest.raises(ConfigurationError, match='dataset differs'):
        ExperimentStore(first, dataset='other')
    with pytest.raises(ConfigurationError, match='Missing experiment_manifest'):
        ExperimentStore(second)


def test_model_registration_and_relocation_preserve_seed_identity(tmp_path):
    original = ExperimentStore(tmp_path / 'expA', dataset='ciciomt2024', create=True)
    path = _publish_fake(original)
    entry = original.require('model', path, seed=7)
    assert entry['split_seed'] == 7
    assert original.read()['splits']['7']['path'] == 'splits/seed7.json'
    with pytest.raises(ConfigurationError, match='seed mismatch'):
        original.require('model', path, seed=8)
    with pytest.raises(ConfigurationError, match='already exists'):
        original.new_staging_directory(path.parent)
    new_root = tmp_path / 'moved_experiment'
    shutil.copytree(original.root, new_root)
    moved = ExperimentStore(new_root, dataset='ciciomt2024')
    moved.require('model', moved.model_path('mlp', 'none', 7), seed=7)


def test_cross_topology_shared_split_accepts_only_identical_membership(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    _publish_fake(store, 'mlp', seed=7, split=_manifest(flatten=True))
    _publish_fake(store, 'jmila_surrogate', seed=7, split=_manifest(flatten=False), role='surrogates')
    invalid = store.model_path('random_forest', 'none', 7)
    stage = store.new_staging_directory(invalid.parent)
    (stage / 'nids.pt').write_bytes(b'new training state')
    (stage / 'split_manifest.json').write_text('{}')
    with pytest.raises(ConfigurationError, match='Incompatible split'):
        store.publish_model(stage, invalid, _manifest(test_ids=('different',)),
                            state_sha256='changed', seed=7, split_hash='other')
    assert not invalid.exists()


def test_immutable_registry_rejects_mutated_model_sidecar_and_split(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    path = _publish_fake(store)
    path.write_bytes(b'modified learned weights')
    with pytest.raises(ConfigurationError, match='bytes changed'):
        store.require('model', path, seed=7)
    path.write_bytes(b'dummy model bytes (unit test only)')
    (path.parent / 'training_provenance.json').write_text('tampered')
    with pytest.raises(ConfigurationError, match='sidecar changed'):
        store.require('model', path, seed=7)
    (path.parent / 'training_provenance.json').write_text('{"classes": ["benign", "attack"]}')
    (store.root / 'splits/seed7.json').write_text('{}')
    with pytest.raises(ConfigurationError, match='Canonical experiment split'):
        store.require('model', path, seed=7)


def test_generator_single_writer_and_configuration_binding(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    path = store.generator_path('transformer_gan', 'v1', 9)
    settings = {'name': 'transformer_gan', 'variant': 'v1', 'epochs': 2}
    with store.claim_generator(path):
        with pytest.raises(ConfigurationError, match='another writer'):
            with store.claim_generator(path):
                pass
        path.write_bytes(b'generator bytes')
        store.publish_generator(path, seed=9, configuration=settings)
    store.require('generator', path, seed=9, configuration=settings)
    with pytest.raises(ConfigurationError, match='configuration differs'):
        store.require('generator', path, seed=9,
                      configuration={**settings, 'epochs': 3})
    with pytest.raises(ConfigurationError, match='already exists'):
        with store.claim_generator(path):
            pass
    path.write_bytes(b'overwritten')
    with pytest.raises(ConfigurationError, match='bytes changed'):
        store.require('generator', path, seed=9)


def test_execution_log_registry_and_status(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    directory = store.root / 'executions' / 'evaluate_pgd_20261105_001'
    directory.mkdir(parents=True)
    store.record_execution('exec001', action='evaluate_attack', seeds=[1, 2], output_dir=directory)
    assert store.read()['executions']['exec001']['status'] == 'running'
    with pytest.raises(ConfigurationError, match='Duplicate execution'):
        store.record_execution('exec001', action='evaluate_attack', seeds=[1, 2], output_dir=directory)
    store.finish_execution('exec001', success=False)
    assert store.read()['executions']['exec001']['status'] == 'failed'


def test_hydra_style_checkpoint_templates_are_seed_scoped(tmp_path):
    root = Path(__file__).resolve().parents[1] / 'configs'
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    for model in ('mlp', 'lstm', 'random_forest', 'jmila_surrogate'):
        model_cfg = OmegaConf.load(root / 'model' / f'{model}.yaml')
        context = OmegaConf.create({
            'experiment_dir': str(store.root),
            'model': {'training': {'defense_mode': 'none'}},
        })
        context.model = OmegaConf.merge(context.model, model_cfg)
        template = OmegaConf.select(context, 'model.checkpoint')
        expected = store.model_path(model, 'none', 42)
        assert store.validate_template(template, expected, 42, role='model') == expected
    for name in ('amd_gan', 'transformer_gan', 'nids_gan', 'tdtce'):
        attack_cfg = OmegaConf.load(root / 'attack' / f'{name}.yaml')
        context = OmegaConf.create({'experiment_dir':str(store.root),
                                    'attack':attack_cfg})
        configured = OmegaConf.select(context, 'attack.checkpoint')
        if configured is None:
            configured = OmegaConf.select(context, 'attack.params.checkpoint')
        expected = store.generator_path(name, str(OmegaConf.select(context, 'attack.variant')), 42)
        assert store.validate_template(configured, expected, 42, role='attack') == expected


def test_real_training_two_seeds_use_distinct_models_and_test_ids(trained_active_pair):
    """CPU active-CICIoMT fixture; independent train/test memberships per seed."""
    from workflow.evaluate import evaluate_attack_seed
    from workflow.train import train_nids_seed
    cfg, surrogate, directory = trained_active_pair
    store = ExperimentStore(directory / 'experiment', dataset='ciciomt2024')
    train_nids_seed(config=surrogate, seed=5, gpu='cpu')
    train_nids_seed(config=cfg, seed=5, gpu='cpu')
    m4 = store.require('model', store.model_path('mlp', 'none', 4), seed=4)
    m5 = store.require('model', store.model_path('mlp', 'none', 5), seed=5)
    assert m4['sha256'] != m5['sha256']
    assert m4['split_membership_sha256'] != m5['split_membership_sha256']
    assert {'4','5'} <= set(store.read()['splits'])
    cfg['attack']={'name':'pgd','epsilon':.01,'alpha':.005,'steps':1,
                   'targeted':True,'target_label':0,'immutable_features':['DIR','FLG']}
    result4 = evaluate_attack_seed(config=cfg,seed=4,gpu='cpu')
    result5 = evaluate_attack_seed(config=cfg,seed=5,gpu='cpu')
    assert result4['full_test_sample_count'] == result5['full_test_sample_count'] == 8
    with pytest.raises(ConfigurationError, match='must resolve to registered'):
        wrong=copy.deepcopy(cfg)
        wrong['model']['checkpoint']=str(store.model_path('mlp','none',4))
        evaluate_attack_seed(config=wrong,seed=5,gpu='cpu')


def test_main_orchestration_selects_one_experiment_for_multiple_seeds(tmp_path, monkeypatch):
    """Exercise the real parent entrypoint with deterministic worker results."""
    import main as module

    store = ExperimentStore(tmp_path / 'versioned', dataset='ciciomt2024', create=True)
    _publish_fake(store, 'mlp', seed=1, split=_manifest(seed=1))
    _publish_fake(store, 'mlp', seed=2, split=_manifest(seed=2, test_ids=('flow-7',)))
    observed = {}

    def fake_workers(**kwargs):
        observed.update(kwargs)
        return [{'seed': 1, 'gpu': 'cpu', 'asr': .25},
                {'seed': 2, 'gpu': 'cpu', 'asr': .5}]

    class FakeReporter:
        def __init__(self, output_dir, **_kw):
            self.directory = Path(output_dir)
        def save_aggregated_report(self, *_args):
            pass

    monkeypatch.setattr(module, 'discover_all', lambda: None)
    monkeypatch.setattr(module, 'resolve_device', lambda _gpu: None)
    monkeypatch.setattr(module, 'run_seed_jobs', fake_workers)
    monkeypatch.setattr(module, 'ExperimentReporter', FakeReporter)

    cfg = OmegaConf.create({
        'action': 'evaluate_attack', 'gpu': 'cpu', 'gpu_partitions': ['cpu'],
        'seeds': [1, 2], 'parallel_workers': 1,
        'experiment_dir': str(store.root), 'output_dir': None,
        'dataset': {'name': 'ciciomt2024'},
        'model': {'name': 'mlp', 'training': {'defense_mode': 'none'},
                  'checkpoint': '${experiment_dir}/checkpoints/targets/mlp/none/seed{seed}/nids.pt'},
        'attack': {'name': 'pgd', 'variant': 'v1'},
        'budget': {'name': 'research'},
        'evaluation': {'attack_access': 'model_independent'},
        'seed_roles': {'split': None, 'target': None, 'surrogate': None,
                       'attack': None, 'detector': None},
    })
    module._action(cfg)
    assert observed['seeds'] == [1, 2]
    worker_dir = Path(observed['config']['output_dir'])
    assert worker_dir.is_relative_to(store.root / 'executions')
    assert (worker_dir / 'resolved_config.json').is_file()
    assert (worker_dir / 'summary.json').is_file()
    assert observed['config']['model']['checkpoint'].startswith(str(store.root))
    registered = store.read()['executions']
    assert len(registered) == 1
    assert next(iter(registered.values()))['status'] == 'completed'


def test_multi_seed_preflight_rejects_missing_target_without_substitution(tmp_path):
    from workflow.preflight import preflight_action
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    _publish_fake(store, seed=1, split=_manifest(seed=1))
    _publish_fake(store, seed=2, split=_manifest(seed=2))
    config = {
        'model': {'name': 'mlp', 'training': {'defense_mode': 'none'},
                  'checkpoint': str(store.root / 'checkpoints/targets/mlp/none/seed{seed}/nids.pt')},
        'attack': {'name': 'pgd'},
        'evaluation': {'attack_access': 'model_independent'},
    }
    preflight_action(store, config, 'evaluate_attack', [1, 2])
    with pytest.raises(ConfigurationError, match='Unregistered model'):
        preflight_action(store, config, 'evaluate_attack', [1, 2, 3])
    # A deliberately fixed-target research experiment may reuse one checkpoint
    # across attack seeds, but it must be explicitly identified by seed_roles.
    config['seed_roles'] = {'target': 1}
    preflight_action(store, config, 'evaluate_attack', [4, 5])
    config['seed_roles'] = {}
    with pytest.raises(ConfigurationError, match='must resolve to registered'):
        config['model']['checkpoint'] = str(store.model_path('mlp', 'none', 1))
        preflight_action(store, config, 'evaluate_attack', [1, 2])


def test_detector_bytes_registered_and_tampering_rejected(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    path = store.model_path('lstm', 'none', 7)
    staged = store.new_staging_directory(path.parent)
    (staged / 'nids.pt').write_bytes(b'fake model')
    (staged / 'split_manifest.json').write_text('{"seed": 7}')
    (staged / 'training_provenance.json').write_text('{"classes": [0, 1]}')
    (staged / 'detector.pt').write_bytes(b'detector fitted on training only')
    store.publish_model(staged, path, _manifest(), state_sha256='modelA',
                        seed=7, split_hash='splitA')
    detector = store.detector_path(path)
    store.require('detector', detector, seed=7)
    detector.write_bytes(b'altered detector')
    with pytest.raises(ConfigurationError, match='bytes changed'):
        store.require('detector', detector, seed=7)


def test_concurrent_different_seed_publication_preserves_both_entries(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)

    def write_one(seed):
        split = _manifest(seed=seed, test_ids=(f'test-{seed}',))
        return _publish_fake(store, 'random_forest', seed=seed, split=split)

    with ThreadPoolExecutor(max_workers=3) as executor:
        paths = list(executor.map(write_one, (11, 12, 13)))
    assert len(store.read()['artifacts']) == 3
    assert len(store.read()['splits']) == 3
    for seed, path in zip((11,12,13), paths):
        store.require('model', path, seed=seed)


def test_replicate_seed_validation_is_fail_closed():
    from core.seed_roles import validated_worker_seeds
    assert validated_worker_seeds([1, 2, 3]) == [1, 2, 3]
    for invalid in ([1, 1], [-1], [True], [1.9], ['2'], [], [1, False]):
        with pytest.raises(ConfigurationError, match='seeds|seed|Worker'):
            validated_worker_seeds(invalid)


def test_split_mismatch_detected_before_training(tmp_path):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    _publish_fake(store, 'mlp', seed=7, split=_manifest())
    store.validate_partition(_manifest(flatten=True))
    with pytest.raises(ConfigurationError, match='split membership'):
        store.validate_partition(_manifest(test_ids=('other',)))


def test_generator_round_trip_after_relocation_ignores_locator_not_hyperparameters(tmp_path):
    store = ExperimentStore(tmp_path / 'original', dataset='ciciomt2024', create=True)
    first = store.generator_path('transformer_gan', 'v1', 2)
    training_config = {'name': 'transformer_gan', 'variant': 'v1', 'epochs': 5,
                       'checkpoint': str(first.parent / 'seed{seed}.pt')}
    with store.claim_generator(first):
        first.write_bytes(b'generator state and allowed-membership evidence')
        store.publish_generator(first, seed=2, configuration=training_config)
    moved_root = tmp_path / 'moved'
    shutil.copytree(store.root, moved_root)
    moved_store = ExperimentStore(moved_root, dataset='ciciomt2024')
    moved_path = moved_store.generator_path('transformer_gan', 'v1', 2)
    evaluation_config = {**training_config, 'checkpoint': str(moved_path.parent / 'seed{seed}.pt')}
    moved_store.require('generator', moved_path, seed=2, configuration=evaluation_config)
    with pytest.raises(ConfigurationError, match='configuration differs'):
        moved_store.require('generator', moved_path, seed=2,
                            configuration={**evaluation_config, 'epochs': 6})


def test_transformer_head_count_is_bound_to_frozen_checkpoint():
    torch.manual_seed(29)
    base = {'name': 'transformer', 'params': {'d_model': 32, 'heads': 4, 'layers': 1}}
    shape = (2, 20, 6)
    trained = _build_model(base, shape, device=torch.device('cpu'), num_classes=2)
    checkpoint = {'model_name': 'transformer', 'model_params': base['params'],
                  'model_state': trained.model.state_dict()}
    matching = _build_model(base, shape, device=torch.device('cpu'), num_classes=2)
    _load_checkpoint(matching, 'synthetic.pt', checkpoint_data=checkpoint)
    changed = _build_model({'name': 'transformer',
                            'params': {'d_model': 32, 'heads': 8, 'layers': 1}},
                           shape, device=torch.device('cpu'), num_classes=2)
    with pytest.raises(ConfigurationError, match='architecture parameters'):
        _load_checkpoint(changed, 'synthetic.pt', checkpoint_data=checkpoint)


def test_transformer_implicit_default_heads_equal_explicit_default():
    torch.manual_seed(4)
    default = {'name': 'transformer', 'params': {'d_model': 32, 'layers': 1}}
    source = _build_model(default, (1, 20, 6), device=torch.device('cpu'), num_classes=2)
    configured = _build_model({'name': 'transformer', 'params':
                               {'d_model': 32, 'layers': 1, 'heads': 4}},
                              (1, 20, 6), device=torch.device('cpu'), num_classes=2)
    _load_checkpoint(configured, 'synthetic.pt', checkpoint_data={
        'model_name': 'transformer', 'model_params': default['params'],
        'model_state': source.model.state_dict()})


def test_generator_claim_refuses_waiting_writer_after_publication(tmp_path, monkeypatch):
    store = ExperimentStore(tmp_path / 'exp', dataset='ciciomt2024', create=True)
    path = store.generator_path('a2pm', 'v1', 3)
    configuration = {'name': 'a2pm', 'variant': 'v1'}
    original = store.preflight_new
    initial = True

    def interleaved(kind, candidate):
        nonlocal initial
        if initial:
            initial = False
            original(kind, candidate)
            # Writer A finishes between writer B's first preflight and claim.
            with store.claim_generator(candidate):
                candidate.write_bytes(b'first publication')
                store.publish_generator(candidate, seed=3, configuration=configuration)
            return
        return original(kind, candidate)

    monkeypatch.setattr(store, 'preflight_new', interleaved)
    with pytest.raises(ConfigurationError, match='already exists'):
        with store.claim_generator(path):
            path.write_bytes(b'forbidden second publication')
    assert path.read_bytes() == b'first publication'
    assert store.require('generator', path, seed=3, configuration=configuration)['seed'] == 3
    assert not path.with_suffix(path.suffix + '.claim').exists()
