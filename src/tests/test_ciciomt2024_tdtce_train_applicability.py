"""TDTCE TRAIN adversarial inputs must honor registered protocol applicability."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from attacks.feature_space import tdtce
from core.exceptions import ConfigurationError
from core.packet_schema import CICIOMT2024_FIELDS


class _SelectedView:
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = np.asarray(indices)

    def bind_reference(self, physical, occupied, sample_ids):
        indices = self.indices
        np.testing.assert_array_equal(physical, self.dataset.physical[indices])
        np.testing.assert_array_equal(occupied, self.dataset.valid_mask[indices])
        assert tuple(sample_ids) == tuple(self.dataset.sample_ids[i] for i in indices)
        return self


class _RawView:
    def __init__(self, dataset):
        self.dataset = dataset

    def select(self, indices):
        return _SelectedView(self.dataset, indices)


class _Dataset:
    def __init__(self, flat):
        # One UDP attacker packet, one TCP victim packet, and a TCP attacker
        # packet with WIN=0/FLG=0; all remaining positions are real padding.
        original = np.empty((2, 20, 6), dtype=np.float64)
        original[:] = [0, 0, -1, -1, -1, 0]
        original[0, 0] = [100, 0, 0, -1, -1, 64]
        original[0, 1] = [70, 1, 1, 400, 16, 64]
        original[1, 0] = [90, 0, 0, 0, 0, 64]
        self.physical = original.reshape(2, 120) if flat else original
        self.labels = np.array([1, 1], dtype=np.int64)
        self.valid_mask = np.zeros((2, 20), dtype=np.bool_)
        self.valid_mask[0, :2] = True
        self.valid_mask[1, :1] = True
        self.applicable = np.broadcast_to(
            self.valid_mask[..., None], original.shape).copy()
        self.applicable[0, 0, 3:5] = False
        self.sample_ids = ('udp_train', 'tcp_train')
        self.feature_names = CICIOMT2024_FIELDS
        self.class_mapping = {'benign': 0, 'malicious': 1}
        self.raw_traffic = _RawView(self)

    def raw_arrays(self):
        return self.physical, self.labels


class _Surrogate:
    def __init__(self):
        self.model = torch.nn.Linear(120, 2)
        self.received = []

    def forward_differentiable(self, features, *, valid_mask):
        self.received.append((features.detach().cpu().clone(),
                              valid_mask.detach().cpu().clone()))
        return self.model(features.reshape(len(features), -1))


def _run_training(monkeypatch, tmp_path, flat, *, source_present=True):
    torch.set_num_threads(1)
    dataset = _Dataset(flat)
    if not source_present:
        dataset.raw_traffic = None
    surrogate = _Surrogate()
    metadata = {
        'input_shape': (120,) if flat else (20, 6),
        'num_classes': 2,
        'feature_names': CICIOMT2024_FIELDS,
        'normalization_mean': np.zeros(120 if flat else 6, dtype=np.float32),
        'normalization_std': np.ones(120 if flat else 6, dtype=np.float32),
    }
    monkeypatch.setattr(tdtce, 'configure_process_device',
                        lambda gpu: SimpleNamespace(torch_device=torch.device('cpu')))
    monkeypatch.setattr(tdtce, '_load_classifier_checkpoint',
                        lambda config, seed, device: ({'name': 'mock_surrogate'}, metadata, surrogate))
    monkeypatch.setattr(tdtce, '_instantiate_training_dataset',
                        lambda config, input_shape, seed: dataset)
    monkeypatch.setattr(tdtce, 'authorized_attack_training_indices',
                        lambda dataset, labels, config, seed, role: np.array([0, 1], dtype=np.int64))
    monkeypatch.setattr(tdtce, 'trained_generator_provenance',
                        lambda *args, **kwargs: {'attested_synthetic_smoke': True})
    attested = []

    def verify(view, physical, occupied, ids):
        assert isinstance(view, _SelectedView)
        assert tuple(ids) == tuple(dataset.sample_ids[i] for i in view.indices)
        np.testing.assert_array_equal(physical, dataset.physical[view.indices])
        np.testing.assert_array_equal(occupied, dataset.valid_mask[view.indices])
        attested.extend(int(i) for i in view.indices)
        return dataset.applicable[view.indices].copy()

    # The controlled fixture supplies a mock attester; actual source-decoder
    # authorization remains covered by the registered-source tests separately.
    monkeypatch.setattr(tdtce, 'verified_applicability', verify, raising=False)
    decode = tdtce.TrafficVAE.decode

    def force_visible_edit(self, *args, **kwargs):
        # Force proposals to differ at both applicable and inapplicable WIN.
        return decode(self, *args, **kwargs) + 50.0

    monkeypatch.setattr(tdtce.TrafficVAE, 'decode', force_visible_edit)
    config = {
        'attack': {
            'name': 'tdtce', 'epochs': 1, 'batch_size': 2,
            'timesteps': 2, 'num_blocks': 6, 'patch_size': 4,
            'hidden_dim': 16, 'latent_dim': 8, 'num_heads': 2,
            'attention_window': 4, 'target_label': 0,
            'immutable_features': ['DIR', 'FLG'],
            'checkpoint': str(tmp_path / 'tdtce_seed{seed}.pt'),
        },
        'output_dir': str(tmp_path),
    }
    return dataset, surrogate, attested, config


@pytest.mark.parametrize('flat', [False, True])
def test_attested_train_applicability_reaches_actual_surrogate(monkeypatch, tmp_path, flat):
    dataset, surrogate, attested, config = _run_training(monkeypatch, tmp_path, flat)
    result = tdtce.TDTCEAttack.train(config=config, seed=7, gpu='cpu')
    assert result['surrogate_training_gradient_forward_records'] == 2
    assert sorted(attested) == [0, 1]
    assert len(surrogate.received) == 1
    generated, mask = surrogate.received[0]
    candidates = generated.numpy().reshape(2, 20, 6)
    occupancy = mask.numpy()
    for packet, occupied, record_index in zip(candidates, occupancy, attested):
        if record_index == 0:
            # UDP WIN sentinel and immutable FLG are bitwise unchanged;
            # DIR=1 victim packet and all padding are untouched.
            np.testing.assert_array_equal(packet[0, 3:5], [-1, -1])
            np.testing.assert_array_equal(packet[1], dataset.physical[0].reshape(20, 6)[1])
            np.testing.assert_array_equal(packet[2:], dataset.physical[0].reshape(20, 6)[2:])
            np.testing.assert_array_equal(occupied, dataset.valid_mask[0])
        else:
            assert record_index == 1
            assert packet[0, 3] > 1  # Legitimate TCP zero WIN remains editable.
            assert packet[0, 4] == 0  # FLG remains immutable for all protocols.
            np.testing.assert_array_equal(packet[1:], dataset.physical[1].reshape(20, 6)[1:])
            np.testing.assert_array_equal(occupied, dataset.valid_mask[1])


@pytest.mark.parametrize('flat', [False, True])
def test_missing_registered_train_source_holds_before_fitting(monkeypatch, tmp_path, flat):
    _, surrogate, attested, config = _run_training(
        monkeypatch, tmp_path, flat, source_present=False)
    with pytest.raises(ConfigurationError, match='registered TDTCE source view required'):
        tdtce.TDTCEAttack.train(config=config, seed=7, gpu='cpu')
    assert not attested
    assert not surrogate.received
    assert not (tmp_path / 'tdtce_seed7.pt').exists()


@pytest.mark.parametrize('flat', [False, True])
def test_source_attestation_failure_prevents_training_loss(monkeypatch, tmp_path, flat):
    _, surrogate, _, config = _run_training(monkeypatch, tmp_path, flat)

    def reject(*args, **kwargs):
        raise ConfigurationError('EVIDENCE_HOLD: source occurrence does not match')

    monkeypatch.setattr(tdtce, 'verified_applicability', reject, raising=False)
    with pytest.raises(ConfigurationError, match='source occurrence does not match'):
        tdtce.TDTCEAttack.train(config=config, seed=7, gpu='cpu')
    assert not surrogate.received
    assert not (tmp_path / 'tdtce_seed7.pt').exists()
