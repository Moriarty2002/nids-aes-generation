"""Registered full-TEST reload and generator reuse between model topologies."""
from copy import deepcopy
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core.exceptions import ConfigurationError
from core.registry import discover_all
from runtime.experiment import ExperimentStore
from workflow.split_artifacts import prepare_split_seeds
from workflow.train import train_nids_seed
from test_ciciomt2024_curated_source import make_training_miniature
from test_learned_feature_method_workflow import native_attack


@pytest.fixture(scope='module')
def registered(tmp_path_factory):
    directory = tmp_path_factory.mktemp('registered-layouts')
    fields = ['PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL']
    discover_all()
    torch.set_num_threads(1)
    for collection, options, _, _ in make_training_miniature(
            directory / 'collection', ('benign', 'attack_a', 'attack_b', 'attack_c', 'attack_d'), 65):
        store = ExperimentStore(directory / 'experiment', dataset='ciciomt2024', create=True)
        configs = {}
        for name in ('jmila_surrogate', 'mlp', 'cnn', 'random_forest'):
            role = 'surrogates' if name == 'jmila_surrogate' else 'targets'
            params = ({'channels': [4, 8], 'dropout': 0.} if name == 'cnn' else
                      {'n_estimators': 3, 'max_depth': 3, 'n_jobs': 1} if name == 'random_forest' else
                      {'hidden_dims': [8, 4], 'dropout': 0.})
            config = dict(dataset=dict(name='ciciomt2024', immutable_features=['DIR', 'FLG'],
                params=dict(options, collection_root=str(collection), split_seed=None, fields=fields)),
                model=dict(name=name, requires_flatten=name != 'cnn', params=params,
                    checkpoint=str(store.root / 'checkpoints' / role / name / 'none' / 'seed{seed}' / 'nids.pt'),
                    training=dict(defense_mode='none', strategy='sklearn' if name == 'random_forest' else 'pytorch',
                                  epochs=1, batch_size=64, lr=.001, early_stopping_patience=0)),
                budget={'name': 'research'}, data_split=dict(test_fraction=.2, validation_fraction=.2),
                seed_roles={'split': 42}, experiment_dir=str(store.root), detector={'enabled': False})
            prepare_split_seeds(store, config, [1, 5])
            for seed in (1, 5):
                cfg = copy.deepcopy(config)
                cfg['output_dir'] = str(directory / f'fit-{name}-{seed}')
                train_nids_seed(config=cfg, seed=seed, gpu='cpu')
                configs[name, seed] = cfg
        yield SimpleNamespace(directory=directory, configs=configs)


@pytest.mark.parametrize('name', ['mlp', 'cnn', 'random_forest'])
def test_evaluation_reload_preserves_full_ordered_test_ids(registered, name):
    from workflow.evaluate import evaluate_attack_seed
    expected = None
    for seed in (1, 5):
        cfg = copy.deepcopy(registered.configs[name, seed])
        cfg['surrogate_model'] = {**registered.configs['jmila_surrogate', seed]['model'], 'enabled': True}
        cfg['attack'] = dict(name='fgsm', params={'epsilon': .001}, immutable_features=['DIR', 'FLG'],
            physical_finalizer='auto',
            clip_ranges=dict(PL=(0,1500), IAT=(0,1e6), WIN=(0,65535), TTL=(0,255)))
        cfg['evaluation'] = dict(attack_access='transfer', strict_constraints=True, strict_multiclass=True,
                                 max_samples=None, benign_label=0, batch_size=32)
        cfg['output_dir'] = str(registered.directory / f'evaluate-{name}-{seed}')
        result = evaluate_attack_seed(config=cfg, seed=seed, gpu='cpu')
        path = Path(cfg['model']['checkpoint'].format(seed=seed))
        manifest = json.loads(path.with_name('split_manifest.json').read_text())
        with np.load(Path(cfg['output_dir']) / 'per_seed' / f'matched_outcomes_seed{seed}.npz') as outcomes:
            ids = outcomes['sample_ids'].tolist()
            assert ids == manifest['test_ids']
            expected = expected or ids
            assert ids == expected
        assert result['full_test_sample_count'] == 65
        assert result['target_adversarial_scored_inference_records'] == result['scored_sample_count']
        assert result['scored_sample_count'] + result['rejected_sample_count'] == 65
        bad = copy.deepcopy(cfg)
        bad['seed_roles']['split'] = 99
        with pytest.raises(ConfigurationError, match='split seed|prepared split|split.*committed|committed.*split artifacts|split.*registered'):
            evaluate_attack_seed(config=bad, seed=seed, gpu='cpu')



@pytest.mark.parametrize('name', ['a2pm', 'nids_gan', 'tdtce'])
def test_one_source_generator_reused_across_target_layouts(registered, name):
    """Controlled registered generator reuse across model layouts.

    The source checkpoint owns generator coordinates and normalization. Reuse
    must survive actual registered reload into flat and sequence target routes,
    rather than assuming equally sized tensors have interchangeable identities.
    """
    from core.provenance import _file_sha256
    from workflow.train import train_attack_seed
    from workflow.evaluate import evaluate_attack_seed

    cfg = copy.deepcopy(registered.configs['mlp', 1])
    cfg['surrogate_model'] = {**registered.configs['jmila_surrogate', 1]['model'], 'enabled': True}
    # Use the shared reduced synthetic generator recipe.
    cfg['attack'] = native_attack(cfg, name)
    cfg['output_dir'] = str(registered.directory / f'layout-{name}-fit')
    train_attack_seed(config=cfg, seed=1, gpu='cpu')
    store = ExperimentStore(cfg['experiment_dir'], dataset='ciciomt2024')
    generator = store.generator_path(name, cfg['attack']['variant'], 1)
    generator_hash = _file_sha256(generator)
    source = Path(cfg['surrogate_model']['checkpoint'].format(seed=1))
    source_hash = _file_sha256(source)
    payload = torch.load(generator, map_location='cpu', weights_only=False)
    assert payload['artifact_provenance']['authorized_source_checkpoint_sha256'] == source_hash
    assert payload['artifact_provenance']['input_shape'] == [120]
    membership = None
    for target in ('mlp', 'cnn', 'random_forest'):
        arm = copy.deepcopy(registered.configs[target, 1])
        arm['surrogate_model'] = cfg['surrogate_model']
        arm['attack'] = cfg['attack']
        arm['evaluation'] = dict(attack_access='transfer', strict_constraints=True,
            strict_multiclass=True, benign_label=0, max_samples=None, batch_size=16)
        arm['output_dir'] = str(registered.directory / f'layout-{name}-{target}-reload')
        target_path = Path(arm['model']['checkpoint'].format(seed=1))
        target_hash = _file_sha256(target_path)
        result = evaluate_attack_seed(config=arm, seed=1, gpu='cpu')
        with np.load(Path(arm['output_dir']) / 'per_seed/matched_outcomes_seed1.npz') as outcomes:
            ids = outcomes['sample_ids'].tolist()
            membership = membership or ids
            assert ids == membership
            np.testing.assert_array_equal(outcomes['accepted_mask'], outcomes['scored_mask'])
        assert result['full_test_sample_count'] == 65
        assert result['scored_sample_count'] + result['rejected_sample_count'] == 65
        assert result['target_adversarial_scored_inference_records'] == result['scored_sample_count']
        assert _file_sha256(generator) == generator_hash
        assert _file_sha256(source) == source_hash
        assert _file_sha256(target_path) == target_hash
        store.require('generator', generator, seed=1, configuration=cfg['attack'])

