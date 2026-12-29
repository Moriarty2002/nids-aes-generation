"""Bounded registered synthetic qualifications for separate RF augmentation objectives."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.ensemble import RandomForestClassifier

from core.exceptions import ConfigurationError
from core.provenance import _file_sha256
from models.wrapper import SklearnModelWrapper
from runtime.checkpoints import _load_checkpoint
from runtime.experiment import ExperimentStore
from workflow.train import train_nids_seed
from test_training_defense_workflow import empirical_config, registered_defense_pair
from test_registered_model_and_source_contracts import trained_active_pair

pytestmark = pytest.mark.held_workstream

VARIANTS = (("rf_empirical_pgd_ce", "pgd"), ("rf_empirical_trades_kl", "trades"))


def variant_config(baseline, directory, mode, attack):
    cfg = empirical_config(baseline, directory)
    cfg['model']['training']['defense_mode'] = mode
    cfg['model']['checkpoint'] = str(directory / 'experiment' / 'checkpoints' / 'targets'
                                         / 'random_forest' / mode / 'seed{seed}' / 'nids.pt')
    cfg['model']['training']['empirical_at']['attack']['name'] = attack
    cfg['model']['training']['empirical_at']['attack']['steps'] = 1
    cfg['model']['training']['empirical_at']['augmentation']['ratio'] = .5
    cfg['model']['training']['empirical_at']['augmentation']['physical_projection'] = True
    return cfg


def test_rf_modes_have_independent_registered_paths_generator_receipts_and_deep_reloads(
        registered_defense_pair, monkeypatch):
    from attacks.feature_space import pgd, trades
    from defenses import empirical_at
    baseline, _, directory = registered_defense_pair
    store = ExperimentStore(baseline['experiment_dir'], dataset=baseline['dataset']['name'])
    observations = []
    inner_objectives = []
    original_ce = pgd.classification_loss
    original_kl = trades.F.kl_div

    def ce_spy(*args, **kwargs):
        inner_objectives.append('pgd_cross_entropy')
        return original_ce(*args, **kwargs)

    def kl_spy(*args, **kwargs):
        inner_objectives.append('trades_clean_perturbed_kl')
        return original_kl(*args, **kwargs)

    monkeypatch.setattr(pgd, 'classification_loss', ce_spy)
    monkeypatch.setattr(trades.F, 'kl_div', kl_spy)
    original_fit = SklearnModelWrapper.fit

    def observe_fit(self, train, validation, config, **kwargs):
        observations.append((config['defense_mode'], train.dataset.tensors[0].clone(),
                             train.dataset.tensors[1].clone(), validation.dataset.tensors[0].clone()))
        return original_fit(self, train, validation, config, **kwargs)

    monkeypatch.setattr(SklearnModelWrapper, 'fit', observe_fit)
    checkpoints = []
    selected_ids = []
    for mode, attack in VARIANTS:
        inner_objectives.clear()
        cfg = variant_config(baseline, directory, mode, attack)
        stats = train_nids_seed(config=cfg, seed=7, gpu='cpu')
        path = Path(cfg['model']['checkpoint'].format(seed=7))
        store.require('model', path, seed=7)
        payload = torch.load(path, weights_only=False)
        receipt = json.loads((path.parent / 'empirical_at_provenance.json').read_text())
        surrogate = torch.load(path.parent/'empirical_at_surrogate'/'nids.pt', weights_only=False)
        training = json.loads((path.parent / 'training_provenance.json').read_text())
        assert payload['defense_mode'] == training['defense_mode'] == receipt['defense_mode'] == mode
        assert payload['empirical_generator'] == training['empirical_generator'] == receipt['generator_attack_name'] == attack
        assert receipt['surrogate_checkpoint_sha256'] == _file_sha256(path.parent/'empirical_at_surrogate'/'nids.pt')
        assert surrogate['model_state_sha256'] != payload['model_state_sha256']
        assert receipt['surrogate_model_state_sha256'] != payload['model_state_sha256']
        assert receipt['rf_trades_beta_weighted_outer_loss'] is False
        assert receipt['rf_outer_objective'] == 'supervised_tree_fit_on_clean_plus_admitted_train'
        projection = receipt['augmentation_training_physical_projection']
        assert projection['enabled'] is True
        assert projection['policy'] == 'hard_linf_budget_aware_v1'
        assert projection['gatekeeper_admission'] is False
        assert sum(projection['row_counts'].values()) == receipt['population_counts']['attempted']
        assert projection['row_counts'].get('source_effective', 0) >= receipt['population_counts']['admitted']
        assert stats['eat_training_projection_rows_adjusted'] >= 0
        assert set(receipt['selected_sample_ids']).issubset(receipt['training_sample_ids'])
        assert set(receipt['accepted_sample_ids']).issubset(receipt['training_sample_ids'])
        assert len(receipt['accepted_sample_ids']) == int(stats['eat_samples_realizable'])
        assert int(stats['eat_samples_realizable']) > 0, (mode, receipt['population_counts'])
        counts = receipt['population_counts']
        assert counts['attempted'] == counts['admitted'] + counts['physical_noop'] + counts['rejected']
        assert counts['attempted'] == len(receipt['selected_sample_ids'])
        assert (inner_objectives.count('pgd_cross_entropy') > 0) == (attack == 'pgd')
        assert (inner_objectives.count('trades_clean_perturbed_kl') > 0) == (attack == 'trades')
        assert stats[f'defense_mode_{mode}'] == 1
        # Reload registered estimator without TEST scoring or a new training fit.
        loaded = SklearnModelWrapper(RandomForestClassifier(n_estimators=4, n_jobs=1))
        _load_checkpoint(loaded, path, checkpoint_data=payload)
        np.testing.assert_array_equal(loaded.predict(observations[-1][1].numpy()[:2]),
                                      payload['estimator'].predict(observations[-1][1].numpy()[:2]))
        checkpoints.append(path)
        selected_ids.append(receipt['selected_sample_ids'])
    assert checkpoints[0] != checkpoints[1]
    assert _file_sha256(checkpoints[0]) != _file_sha256(checkpoints[1])
    assert selected_ids[0] == selected_ids[1]  # Same attack seed and TRAIN population.
    assert observations[0][0] != observations[1][0]
    np.testing.assert_array_equal(observations[0][3], observations[1][3])  # Clean VAL.


@pytest.mark.parametrize('mode,attack', VARIANTS)
def test_rf_mode_rejects_cross_objective_and_wrong_target_before_training(
        registered_defense_pair, mode, attack):
    baseline, _, directory = registered_defense_pair
    cfg = variant_config(baseline, directory, mode, 'trades' if attack == 'pgd' else 'pgd')
    with pytest.raises(ConfigurationError, match='variant and inner attack'):
        train_nids_seed(config=cfg, seed=7, gpu='cpu')
    cfg['model']['training']['empirical_at']['attack']['name'] = attack
    cfg['model']['name'] = 'mlp'
    with pytest.raises(ConfigurationError, match='random_forest target'):
        train_nids_seed(config=cfg, seed=7, gpu='cpu')


def test_rf_publisher_refuses_cross_variant_receipt_even_with_valid_original_bytes(
        registered_defense_pair, tmp_path):
    import shutil
    baseline, _, directory = registered_defense_pair
    cfg = variant_config(baseline, directory, *VARIANTS[0])
    train_nids_seed(config=cfg, seed=7, gpu='cpu')
    original = Path(cfg['model']['checkpoint'].format(seed=7))
    payload = torch.load(original, weights_only=False)
    manifest = json.loads((original.parent / 'split_manifest.json').read_text())
    store = ExperimentStore(tmp_path/'new_experiment', dataset=baseline['dataset']['name'], create=True)
    target = store.model_path('random_forest', VARIANTS[1][0], 7)
    staged = tmp_path / 'stage'
    shutil.copytree(original.parent, staged)
    with pytest.raises(ConfigurationError, match='RF variant'):
        store.publish_model(staged, target, manifest, seed=7,
                            state_sha256=payload['model_state_sha256'],
                            split_hash=payload['split_manifest_sha256'],
                            defense_mode=VARIANTS[1][0])
    assert not target.exists()


@pytest.mark.parametrize('mode,attack', VARIANTS)
def test_independent_surrogate_accepts_same_numeric_seed_role_as_target(
        registered_defense_pair, mode, attack):
    """Role seeds label RNG streams; equal integers do not merge two fitted models."""
    baseline, _, directory = registered_defense_pair
    cfg = variant_config(baseline, directory, mode, attack)
    cfg['seed_roles']['surrogate'] = cfg['seed_roles']['target']
    train_nids_seed(config=cfg, seed=7, gpu='cpu')
    target = Path(cfg['model']['checkpoint'].format(seed=7))
    receipt = json.loads((target.parent/'empirical_at_provenance.json').read_text())
    checkpoint = torch.load(target, weights_only=False)
    assert receipt['seed_roles']['surrogate'] == receipt['seed_roles']['target'] == 7
    assert receipt['surrogate_model_state_sha256'] != checkpoint['model_state_sha256']


def test_rf_projector_cannot_launder_inconsistent_generator_pair(registered_defense_pair, monkeypatch):
    """Bad source encodings must fail before projection and independent gate admission."""
    from attacks.feature_space.trades import TRADESAttack
    baseline, _, directory = registered_defense_pair
    cfg = variant_config(baseline, directory, 'rf_empirical_trades_kl', 'trades')
    original_generate = TRADESAttack.generate

    def corrupt_encoding(self, x, y, **kwargs):
        result = original_generate(self, x, y, **kwargs)
        result.adversarial = np.array(result.adversarial, dtype=np.float32, copy=True)
        result.adversarial.reshape(len(x), -1)[:, 0] += np.float32(0.125)
        return result

    monkeypatch.setattr(TRADESAttack, 'generate', corrupt_encoding)
    with pytest.raises(ConfigurationError, match='physical and normalized candidates disagree'):
        train_nids_seed(config=cfg, seed=7, gpu='cpu')
    target = Path(cfg['model']['checkpoint'].format(seed=7))
    assert not target.exists()


def test_rf_reporting_uses_generator_variant_not_unrelated_top_level_attack():
    from defenses.rf_variants import reported_attack_name
    base = {'attack': {'name': 'pgd'},
            'model': {'training': {'defense_mode': 'rf_empirical_trades_kl'}}}
    assert reported_attack_name(base, 'train_nids') == 'rf_empirical_trades_kl'
    assert reported_attack_name(base, 'evaluate_attack') == 'pgd'
    base['model']['training']['defense_mode'] = 'trades'
    assert reported_attack_name(base, 'train_nids') == 'pgd'
