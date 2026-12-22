"""An offline CICIoMT2024 training/evaluation run is no longer globally held.

These tests exercise dispatch admission, not model training or attack generation.
"""

import pytest

from ciciomt_evidence.barrier import require_action_release, require_problem_space_review
from core.exceptions import ConfigurationError
from core.packet_schema import CICIOMT2024_FIELDS
from test_registered_model_and_source_contracts import trained_active_pair


@pytest.mark.parametrize('action', ['train_nids', 'evaluate_attack', 'train_attack'])
def test_active_local_research_actions_are_admitted(action):
    require_action_release('ciciomt2024', action, CICIOMT2024_FIELDS, attack_name='fgsm')


@pytest.mark.parametrize('action', ['evaluate_distribution_stress'])
def test_deferred_workstreams_stay_out_of_scope(action):
    with pytest.raises(ConfigurationError, match='DEFERRED'):
        require_action_release('ciciomt2024', action, CICIOMT2024_FIELDS)


@pytest.mark.held_workstream
def test_lee_action_is_released_without_releasing_distribution_stress():
    require_action_release('ciciomt2024', 'calibrate_detector', CICIOMT2024_FIELDS)


@pytest.mark.parametrize('attack', ['amd_gan', 'deepred', 'mirage', 'tantra'])
def test_deferred_attack_families_stay_out_of_scope(attack):
    with pytest.raises(ConfigurationError, match='DEFERRED'):
        require_action_release('ciciomt2024', 'evaluate_attack', CICIOMT2024_FIELDS, attack_name=attack)


@pytest.mark.parametrize('attack', ['a2pm', 'tdtce'])
def test_active_trainable_generators_are_not_blanket_held(attack):
    require_action_release('ciciomt2024', 'train_attack',
                           CICIOMT2024_FIELDS, attack_name=attack)


def test_deferred_attack_is_denied_before_checkpoint_lookup():
    from workflow.preflight import preflight_action
    config = {'dataset': {'name': 'ciciomt2024'},
              'attack': {'name': 'amd_gan'}}
    with pytest.raises(ConfigurationError, match='DEFERRED_WORKSTREAM'):
        preflight_action(None, config, 'evaluate_attack', [1])


def test_native_problem_space_stays_unavailable():
    with pytest.raises(ConfigurationError, match='raw-capture'):
        require_problem_space_review(True)


def test_standard_nids_training_reaches_device_setup(monkeypatch):
    """The old blanket hold no longer aborts a normal training worker."""
    import workflow.train as training

    class ReachedTraining(Exception):
        pass

    def stop_before_resources(_gpu):
        raise ReachedTraining

    monkeypatch.setattr(training, 'configure_process_device', stop_before_resources)
    config = {'dataset': {'name': 'ciciomt2024'},
              'model': {'training': {'defense_mode': 'none'}}}
    with pytest.raises(ReachedTraining):
        training.train_nids_seed(config=config, seed=1, gpu='cpu')


def test_fresh_synthetic_nids_training_creates_separate_checkpoints(trained_active_pair):
    """Run actual one-epoch target and surrogate fits on disposable TEST DATA."""
    from pathlib import Path
    target, surrogate, _ = trained_active_pair
    for config in (target, surrogate):
        path = Path(config['model']['checkpoint'].format(seed=4))
        assert path.is_file()
        assert (path.parent / 'training_provenance.json').is_file()
        assert (path.parent / 'split_manifest.json').is_file()


def test_nidsgan_is_released_without_other_deferred_attack_families():
    for action in ('train_attack', 'evaluate_attack'):
        require_action_release('ciciomt2024', action, CICIOMT2024_FIELDS, attack_name='nids_gan')
    with pytest.raises(ConfigurationError, match='DEFERRED_WORKSTREAM'):
        require_action_release('ciciomt2024', 'evaluate_attack', CICIOMT2024_FIELDS, attack_name='amd_gan')
