"""Registered native entrypoints must share worker admission without opening legacy paths."""

from pathlib import Path

import pytest

from ciciomt_evidence.barrier import is_registered_native_evaluation, require_action_release
from core.exceptions import ConfigurationError
from workflow.preflight import preflight_action


class FakeStore:
    def __init__(self):
        self.required = []
        self.preflight = []

    def model_path(self, name, defense, seed, *, role=None):
        family = role or ('surrogates' if name == 'jmila_surrogate' else 'targets')
        return Path('/accepted') / family / name / defense / f'seed{seed}' / 'nids.pt'

    def generator_path(self, name, variant, seed):
        return Path('/accepted/generators') / name / variant / f'seed{seed}.pt'

    def validate_template(self, configured, expected, seed, *, role):
        assert Path(str(configured).format(seed=seed)) == expected, role

    def require(self, kind, path, *, seed, **kwargs):
        self.required.append((kind, path, seed))

    def preflight_new(self, kind, path):
        self.preflight.append((kind, path))


def config(method='tantra', *, native_mode=None, access='model_independent',
           surrogate=None):
    root = Path('/accepted')
    return {
        'dataset': {'name': 'ciciomt2024', 'params': {'fields':
                    ['PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL']}},
        'attack': {'name': method, 'budget_mode': 'native', 'variant': 'native_dispatch_fixture',
                   'params': {'checkpoint': str(root / 'generators' / method /
                                                  'native_dispatch_fixture' / 'seed{seed}.pt')}},
        'model': {'name': 'mlp', 'checkpoint': str(root / 'targets/mlp/none/seed{seed}/nids.pt'),
                  'training': {'defense_mode': 'none'}},
        'surrogate_model': surrogate,
        'evaluation': {'attack_access': access, 'strict_constraints': True,
                       **({'native_mode': native_mode} if native_mode is not None else {})},
        'detector': {'enabled': False},
    }


def test_legacy_native_evaluation_remains_held():
    cfg = config('tantra')
    assert not is_registered_native_evaluation(cfg, 'evaluate_attack')
    with pytest.raises(ConfigurationError, match='DEFERRED_WORKSTREAM'):
        require_action_release('ciciomt2024', 'evaluate_attack', cfg['dataset']['params']['fields'],
                               attack_name='tantra')


@pytest.mark.held_workstream
def test_diagnostic_native_preflight_reaches_target_without_generator_or_surrogate():
    store = FakeStore()
    cfg = config(native_mode='tcp_physical_diagnostic')
    assert is_registered_native_evaluation(cfg, 'evaluate_attack')
    preflight_action(store, cfg, 'evaluate_attack', [1])
    assert [(kind, path.parts[3], seed) for kind, path, seed in store.required] == [
        ('model', 'mlp', 1)]


@pytest.mark.held_workstream
def test_registered_native_learned_missing_generator_is_worker_owned_hold():
    store = FakeStore()
    cfg = config(native_mode='registered_generator_operational')
    preflight_action(store, cfg, 'evaluate_attack', [1])
    assert [kind for kind, _, _ in store.required] == ['model']


@pytest.mark.held_workstream
def test_tantra_train_uses_registered_model_not_surrogate():
    store = FakeStore()
    cfg = config()
    preflight_action(store, cfg, 'train_attack', [1])
    assert [(kind, path.parts[3]) for kind, path, _ in store.required] == [('model', 'mlp')]
    assert store.preflight[0][0] == 'generator'


@pytest.mark.held_workstream
def test_tantra_train_forbids_surrogate_even_when_present():
    cfg = config(surrogate={'enabled': True, 'name': 'jmila_surrogate'})
    with pytest.raises(ConfigurationError, match='model-independent'):
        preflight_action(FakeStore(), cfg, 'train_attack', [1])


@pytest.mark.held_workstream
def test_deepred_train_still_requires_independent_surrogate():
    cfg = config('deepred', access='transfer')
    with pytest.raises(ConfigurationError, match='independent authorized surrogate'):
        preflight_action(FakeStore(), cfg, 'train_attack', [1])


def test_invalid_native_mode_does_not_open_legacy_barrier():
    cfg = config(native_mode='unbounded_raw_physical')
    assert not is_registered_native_evaluation(cfg, 'evaluate_attack')
    with pytest.raises(ConfigurationError, match='DEFERRED_WORKSTREAM'):
        preflight_action(FakeStore(), cfg, 'evaluate_attack', [1])
