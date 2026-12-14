"""NIDSGAN registered-TEST benign eligibility regression (synthetic only)."""

import numpy as np
import pytest
import torch

from attacks.feature_space.nids_gan import NIDSGANAttack, _Generator
from core.packet_schema import CICIOMT2024_FIELDS
from models.wrapper import PyTorchModelWrapper


NAMES = CICIOMT2024_FIELDS
MEAN = np.zeros(6, dtype=np.float32)
STD = np.ones(6, dtype=np.float32)


def _batch():
    # Separate benign and malicious non-TCP flows; no mixed-protocol flows.
    raw = np.tile(np.array([0., 0., -1., -1., -1., 0.], dtype=np.float32), (2, 20, 1))
    raw[:, 0] = [100., 1., 0., -1., -1., 64.]
    occupancy = np.zeros((2, 20), dtype=np.bool_)
    occupancy[:, :1] = True
    applicable = np.broadcast_to(occupancy[..., None], (2, 20, 6)).copy()
    applicable[:, :, 3:5] = False
    return torch.from_numpy(raw.reshape(2, 120).copy()), occupancy, applicable


def _attack():
    attack = NIDSGANAttack(feature_names=NAMES, hidden_dim=8, depth=1)
    attack._class_field_support = {1: torch.tensor([True, True, True, False, False, True])}
    attack._class_bounds = {1: (torch.full((120,), -100.), torch.full((120,), 200.))}
    return attack


def test_heldout_benign_and_malicious_masks_are_distinct():
    attack = _attack()
    x, occupied, applicable = _batch()
    labels = torch.tensor([0, 1], dtype=torch.long)
    mask = attack._mask(x, NAMES, normalization_mean=MEAN, normalization_std=STD,
                        valid_mask=occupied, source_applicable=applicable, labels=labels)
    assert not mask[0].any(), 'benign row is not a GAN evasion candidate'
    assert mask[1].reshape(20, 6)[0, 0].item() == 1.
    assert not mask.reshape(2, 20, 6)[..., 3:5].any(), 'non-TCP WIN/FLG protected'
    assert not mask.reshape(2, 20, 6)[:, 1:].any(), 'padding protected'


def test_unknown_malicious_class_still_fails_closed():
    attack = _attack()
    x, occupied, applicable = _batch()
    with pytest.raises(ValueError, match='Unknown NIDSGAN class field support'):
        attack._mask(x, NAMES, normalization_mean=MEAN, normalization_std=STD,
                     valid_mask=occupied, source_applicable=applicable,
                     labels=torch.tensor([0, 999]))


def test_checkpoint_reload_and_mixed_heldout_labels_without_benign_envelope(tmp_path):
    attack = NIDSGANAttack(feature_names=NAMES, checkpoint=str(tmp_path / 'generator-seed{seed}.pt'),
                           hidden_dim=8, depth=1)
    wrapper = PyTorchModelWrapper(torch.nn.Linear(120, 2))
    attack.bind_model(wrapper)
    provenance = {'test_only_source_sha256': 'c' * 64}
    attack.expected_provenance = provenance
    checkpoint = tmp_path / 'generator-seed1.pt'
    torch.save({
        'format_version': 3, 'attack_name': 'nids_gan', 'seed': 1,
        'feature_names': NAMES, 'input_shape': (120,), 'hidden_dim': 8, 'depth': 1,
        'epsilon': attack.epsilon, 'target_label': attack.target_label,
        'class_bounds': {1: (torch.full((120,), -100.), torch.full((120,), 200.))},
        'class_field_support': {1: torch.tensor([True, True, True, False, False, True])},
        'training_applicability_sha256': 'b' * 64,
        'generator_state': _Generator(120, 8, 1).state_dict(),
        'artifact_provenance': provenance,
    }, checkpoint)
    x, occupied, applicable = _batch()
    # Exercise the actual generator/checkpoint path. The accepted physical
    # finalizer is independently exercised by the registered gate run.
    result = NIDSGANAttack.generate.__wrapped__(
        attack, x, torch.tensor([0, 1]), seed=1,
        valid_mask=occupied, _source_applicable=applicable,
        normalization_mean=MEAN, normalization_std=STD,
        feature_names=NAMES,
    )
    torch.testing.assert_close(result.adversarial[0], x[0])
    assert result.adversarial.shape == x.shape
    packets = result.adversarial.reshape(2, 20, 6)
    torch.testing.assert_close(packets[..., 3:5], x.reshape(2, 20, 6)[..., 3:5])
    assert not result.adversarial.requires_grad
