"""F2/F3: generator objectives and fitted interval support use registered truth."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from attacks.feature_space import a2pm, tdtce
from core.exceptions import ConfigurationError
from core.packet_schema import CICIOMT2024_FIELDS
from attacks.feature_space.a2pm import _fit_patterns, _transform_patterns


class _SelectedView:
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)

    def bind_reference(self, physical, occupied, sample_ids):
        np.testing.assert_array_equal(physical, self.dataset.physical[self.indices])
        np.testing.assert_array_equal(occupied, self.dataset.valid_mask[self.indices])
        assert tuple(sample_ids) == tuple(self.dataset.sample_ids[i] for i in self.indices)
        return self


class _RawView:
    def __init__(self, dataset):
        self.dataset = dataset

    def select(self, indices):
        return _SelectedView(self.dataset, indices)


class _Dataset:
    def __init__(self, flat):
        physical = np.zeros((3, 20, 6), dtype=np.float64)
        physical[:, :, 2] = -1
        physical[:, :, 3:5] = -1
        physical[0, 0] = [100, 0, 0, -1, -1, 64]  # UDP: WIN is inapplicable
        physical[1, 0] = [100, 0, 0, 0, 0, 64]    # TCP: WIN=0 is applicable
        physical[2, 0] = [110, 0, 0, 0, 0, 64]    # benign, not fitted to class 1
        self.physical = physical.reshape(3, 120) if flat else physical
        self.labels = np.array([1, 1, 0], dtype=np.int64)
        self.valid_mask = np.zeros((3, 20), dtype=np.bool_)
        self.valid_mask[:, 0] = True
        self.applicable = np.broadcast_to(self.valid_mask[..., None], physical.shape).copy()
        self.applicable[0, 0, 3:5] = False
        self.sample_ids = ('malicious_udp', 'malicious_tcp', 'benign_tcp')
        self.feature_names = CICIOMT2024_FIELDS
        self.class_mapping = {'benign': 0, 'malicious': 1}
        self.raw_traffic = _RawView(self)

    def raw_arrays(self):
        return self.physical, self.labels


def _a2pm_train_case(monkeypatch, tmp_path, flat):
    dataset = _Dataset(flat)
    width = 120 if flat else 6
    shape = (120,) if flat else (20, 6)
    monkeypatch.setattr(a2pm, '_read_classifier_schema', lambda config, seed:
                        (shape, np.zeros(width, dtype=np.float32),
                         np.ones(width, dtype=np.float32), CICIOMT2024_FIELDS))
    monkeypatch.setattr(a2pm.DATASETS, 'get', lambda name: lambda: None)
    monkeypatch.setattr(a2pm, '_instantiate_dataset', lambda config, worker_seed: dataset)
    monkeypatch.setattr(a2pm, 'authorized_attack_training_indices',
                        lambda dataset, labels, config, seed, role:
                        np.array([0, 1], dtype=np.int64))
    monkeypatch.setattr(a2pm, 'trained_generator_provenance',
                        lambda *args, **kwargs: {'attested_training': True})
    attested = []

    def verify(view, physical, occupied, sample_ids):
        assert isinstance(view, _SelectedView)
        attested.extend(view.indices.tolist())
        assert tuple(sample_ids) == tuple(dataset.sample_ids[i] for i in view.indices)
        return dataset.applicable[view.indices]

    monkeypatch.setattr(a2pm, 'verified_applicability', verify, raising=False)
    config = {
        'attack': {
            'name': 'a2pm',
            'params': {
                'patterns': [{'type': 'interval', 'features': [3],
                              'probability': 1.0, 'ratio': 0.1}],
                'target_label': 0,
            },
            'checkpoint': str(tmp_path / 'a2pm_seed{seed}.pt'),
        },
        'dataset': {'name': 'ciciomt2024', 'params': {}},
        'surrogate_model': {'enabled': True, 'checkpoint': str(tmp_path / 'source_seed{seed}.pt')},
        'evaluation': {'benign_label': 0, 'attack_access': 'transfer'},
    }
    return dataset, attested, config


@pytest.mark.parametrize('method', ['a2pm', 'tdtce'])
def test_fitting_rejects_nonbenign_attack_target_before_source_access(method, tmp_path):
    config = {
        'attack': {'name': method, 'target_label': 1,
                   'params': {'target_label': 1},
                   'checkpoint': str(tmp_path / '{seed}.pt')},
        'evaluation': {'benign_label': 0},
    }
    with pytest.raises(ConfigurationError, match='fitting target must equal registered benign'):
        if method == 'a2pm':
            a2pm.A2PMAttack.train(config=config, seed=3, gpu='cpu')
        else:
            tdtce.TDTCEAttack.train(config=config, seed=3, gpu='cpu')
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('method', ['a2pm', 'tdtce'])
def test_fitting_refuses_noncanonical_benign_label(method, tmp_path):
    config = {
        'attack': {'name': method, 'target_label': 1,
                   'params': {'target_label': 1},
                   'checkpoint': str(tmp_path / '{seed}.pt')},
        'evaluation': {'benign_label': 1},
    }
    with pytest.raises(ConfigurationError, match='registered benign label 0'):
        if method == 'a2pm':
            a2pm.A2PMAttack.train(config=config, seed=3, gpu='cpu')
        else:
            tdtce.TDTCEAttack.train(config=config, seed=3, gpu='cpu')
    assert not list(tmp_path.iterdir())


def test_tdtce_loader_refuses_mismatched_fitted_target_before_weights(tmp_path):
    path = tmp_path / 'tdtce_seed3.pt'
    torch.save({'attack_name': 'tdtce', 'format_version': 3,
                'source_recipe_status': 'paper_table1_GI_packet_adaptation',
                'artifact_provenance': {'source': 'synthetic'},
                'target_label': 1, 'input_shape': [120],
                'feature_dim': 6}, path)
    attack = tdtce.TDTCEAttack(
        feature_names=CICIOMT2024_FIELDS, target_label=0,
        checkpoint=str(path))
    attack.expected_provenance = {'source': 'synthetic'}
    with pytest.raises(ConfigurationError, match='fitted target differs from runtime benign target'):
        attack._load_generator(torch.device('cpu'), seed=3)
    assert attack._generator_checkpoint is None


def test_a2pm_loader_refuses_mismatched_fitted_target_before_patterns(tmp_path):
    path = tmp_path / 'a2pm_seed3.pt'
    configured = a2pm.A2PMAttack(
        feature_names=CICIOMT2024_FIELDS, target_label=0, checkpoint=str(path))
    state = {
        'attack_name': 'a2pm', 'format_version': a2pm._FORMAT_VERSION,
        'artifact_provenance': {'source': 'synthetic'}, 'seed': 3,
        'target_label': 1, 'feature_names': CICIOMT2024_FIELDS,
        'patterns': deepcopy(configured.patterns), 'class_patterns': {},
        'states': {1: []}, 'class_specs': {1: []},
        'normalization_mean': torch.zeros(6),
        'normalization_std': torch.ones(6), 'input_shape': [20, 6],
    }
    torch.save(state, path)
    configured.expected_provenance = {'source': 'synthetic'}
    with pytest.raises(ConfigurationError, match='fitted target differs from runtime benign target'):
        configured._load_patterns(3)
    assert configured._loaded_path is None


@pytest.mark.parametrize('flat', [False, True])
def test_a2pm_train_interval_uses_attested_tcp_only_support(monkeypatch, tmp_path, flat):
    dataset, attested, config = _a2pm_train_case(monkeypatch, tmp_path, flat)
    result = a2pm.A2PMAttack.train(config=config, seed=3, gpu='cpu')
    assert result['a2pm_training_packets'] == 2
    assert attested == [0, 1]
    path = tmp_path / 'a2pm_seed3.pt'
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert state['target_label'] == 0
    interval = state['states'][1][0]
    np.testing.assert_array_equal(interval['minimum'].numpy(), [0.0])
    np.testing.assert_array_equal(interval['maximum'].numpy(), [0.0])
    # The source-attested bounds cannot propose the invalid negative WIN to
    # a separate TCP record. The original, sentinel-contaminated interval can.
    values = np.array([[10., 0., 0., 0., 0., 64.]], dtype=np.float64)
    changed = a2pm._transform_patterns(values, state['class_specs'][1],
                                        state['states'][1], [np.random.default_rng(3)],
                                        np.ones_like(values, dtype=bool))
    np.testing.assert_array_equal(changed[:, 3], [0.0])


@pytest.mark.parametrize('flat', [False, True])
def test_a2pm_missing_source_view_holds_without_checkpoint(monkeypatch, tmp_path, flat):
    dataset, _, config = _a2pm_train_case(monkeypatch, tmp_path, flat)
    dataset.raw_traffic = None
    with pytest.raises(ConfigurationError, match='EVIDENCE_HOLD: A2PM pattern fitting requires registered source view'):
        a2pm.A2PMAttack.train(config=config, seed=3, gpu='cpu')
    assert not (tmp_path / 'a2pm_seed3.pt').exists()


@pytest.mark.parametrize('flat', [False, True])
def test_a2pm_invalid_source_attestation_blocks_publication(monkeypatch, tmp_path, flat):
    _, _, config = _a2pm_train_case(monkeypatch, tmp_path, flat)
    def refuse(*args, **kwargs):
        raise ConfigurationError('EVIDENCE_HOLD: source occurrence failed')
    monkeypatch.setattr(a2pm, 'verified_applicability', refuse, raising=False)
    with pytest.raises(ConfigurationError, match='source occurrence failed'):
        a2pm.A2PMAttack.train(config=config, seed=3, gpu='cpu')
    assert not (tmp_path / 'a2pm_seed3.pt').exists()


def test_a2pm_interval_multi_column_uses_independent_applicability():
    observations = np.array([[100, 1, 0, -1, -1, 64],
                             [200, 2, 0, 0, 0, 64]], dtype=np.float64)
    applicable = np.ones_like(observations, dtype=bool)
    applicable[0, 3:5] = False
    state = a2pm._fit_patterns(observations,
        [{'type': 'interval', 'features': [0, 3]}], applicable)[0]
    np.testing.assert_array_equal(state['minimum'], [100, 0])
    np.testing.assert_array_equal(state['maximum'], [200, 0])
    applicable[:, 3] = False
    with pytest.raises(ConfigurationError, match='no applicable TRAIN support'):
        a2pm._fit_patterns(observations,
            [{'type': 'interval', 'features': [0, 3]}], applicable)


class _FirstChoice:
    def random(self):
        return 0.0

    def choice(self, values, size=None, replace=False):
        return int(values[0])

    def integers(self, low, high, endpoint=False):
        return 0


def test_a2pm_combination_does_not_import_inapplicable_udp_win():
    # The unoccupied stream is irrelevant: these are occupied physical TRAIN rows.
    observations = np.asarray([[100., 0., 0., -1., -1., 64.],
                               [100., 0., 0., 0., 0., 64.]], dtype=np.float64)
    applicable = np.ones_like(observations, dtype=bool)
    applicable[0, 3:5] = False
    specs = [{'type': 'combination', 'features': [3], 'probability': 1.0}]
    states = _fit_patterns(observations, specs, applicable)
    assert np.any(states[0]['combinations'][:, 0] == -1.)  # Preserve source context.
    permitted = np.zeros_like(observations[1:], dtype=bool)
    permitted[:, 3] = True
    out = _transform_patterns(observations[1:], specs, states, [_FirstChoice()], permitted)
    assert out[0, 3] == 0.0, 'TCP WIN must never import non-TCP sentinel as an edit'


def test_a2pm_locked_protocol_context_preserves_non_tcp_patterns():
    observations = np.asarray([[100., 0., 0., -1., -1., 64.],
                               [100., 0., 0., 0., 0., 64.]], dtype=np.float64)
    applicable = np.ones_like(observations, dtype=bool)
    applicable[0, 3:5] = False
    specs = [{'type': 'combination', 'features': [3, 4],
              'locked_features': [4], 'probability': 1.0}]
    states = _fit_patterns(observations, specs, applicable)
    assert len(states[0]['combinations']) == 2
    permitted = np.zeros((2, 6), dtype=bool)
    permitted[1, 3] = True
    out = _transform_patterns(observations, specs, states, [_FirstChoice()], permitted)
    np.testing.assert_array_equal(out, observations)


@pytest.mark.parametrize('flat', [False, True])
def test_a2pm_combination_only_training_attests_source(monkeypatch, tmp_path, flat):
    from attacks.feature_space import a2pm
    dataset, selected, config = _a2pm_train_case(monkeypatch, tmp_path, flat)
    config['attack']['params']['patterns'] = [
        {'type': 'combination', 'features': [3], 'probability': 1.0}]
    a2pm.A2PMAttack.train(config=config, seed=3, gpu='cpu')
    assert selected == [0, 1]
    payload = torch.load(tmp_path / 'a2pm_seed3.pt', map_location='cpu', weights_only=True)
    combination = payload['states'][1][0]
    assert len(combination['combinations']) == 2
    assert combination['combination_applicable'].shape == combination['combinations'].shape
    assert combination['combination_applicable'][0, 0].item() is False
