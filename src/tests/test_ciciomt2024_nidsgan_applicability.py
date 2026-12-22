"""Synthetic non-TCP controls; no claim of registered TRAIN or evaluation execution."""

import numpy as np
import pytest
import torch

from attacks.feature_space.nids_gan import NIDSGANAttack, _training_class_envelopes
from core.dual_representation import encode_normalized32
from core.exceptions import ConfigurationError
from core.packet_schema import CICIOMT2024_FIELDS
from test_ciciomt2024_curated_source import miniature


NAMES = CICIOMT2024_FIELDS
CLIPS = {'PL': (0., 1500.), 'IAT': (0., 1e6), 'WIN': (0., 65535.), 'TTL': (0., 255.)}
MEAN = np.zeros(6, dtype=np.float32)
STD = np.ones(6, dtype=np.float32)
PAD = (0., 0., -1., -1., -1., 0.)


def source_fixture(*, flat: bool):
    # Each row represents a distinct flow; no flow mixes protocols.
    raw = np.tile(np.asarray(PAD, dtype=np.float64), (4, 20, 1))
    valid = np.zeros((4, 20), dtype=np.bool_)
    valid[:, :2] = True
    applicable = np.broadcast_to(valid[..., None], (4, 20, 6)).copy()
    for i, win in enumerate((-1., -1., 0., 256.)):
        raw[i, 0] = (100. + i, 0., 0., win, -1. if win == -1. else 0., 64.)
        raw[i, 1] = (120. + i, 1., 0., win, -1. if win == -1. else 256., 60.)
        if win == -1.:
            applicable[i, :2, 3:5] = False
    labels = np.asarray([1, 1, 2, 2], dtype=np.int64)
    physical = raw.reshape(4, 120) if flat else raw.copy()
    return raw, physical, valid, applicable, labels


@pytest.mark.parametrize('flat', [False, True])
def test_occupied_non_tcp_is_supported_without_win_envelope(flat):
    packets, original, occupied, applicable, labels = source_fixture(flat=flat)
    bounds, support = _training_class_envelopes(
        packets, occupied, applicable, labels, NAMES, CLIPS, MEAN, STD,
        tuple(original.shape[1:]),
    )
    assert tuple(support[1].tolist()) == (True, True, True, False, False, True)
    assert tuple(support[2].tolist()) == (True, True, True, True, True, True)
    assert bounds[2][0].reshape(20, 6)[0, 3].item() == pytest.approx(0.)
    assert bounds[2][1].reshape(20, 6)[0, 3].item() == pytest.approx(256.)
    attack = NIDSGANAttack(feature_names=NAMES, clip_ranges=CLIPS)
    attack._class_bounds = bounds
    attack._class_field_support = support
    x = torch.from_numpy(encode_normalized32(original, NAMES, MEAN, STD))
    masked = attack._mask(x, NAMES, valid_mask=occupied,
        source_applicable=applicable, normalization_mean=MEAN, normalization_std=STD,
        labels=torch.tensor(labels))
    edit = masked.reshape(4, 20, 6)
    assert not edit[:2, :, 3:5].any()
    assert not edit[:, 2:].any()
    assert not edit[:, :, 2].any() and not edit[:, :, 4].any()
    assert bool(edit[0, 0, 0])
    delta = torch.full_like(x, 100.)
    changed = attack._constrained_candidate(x, delta, masked, torch.tensor(labels))
    before = x.reshape(4, 20, 6)
    after = changed.reshape(4, 20, 6)
    torch.testing.assert_close(after[:2, :, 3:5], before[:2, :, 3:5])
    torch.testing.assert_close(after[:, 2:], before[:, 2:])
    torch.testing.assert_close(after[..., 2], before[..., 2])
    torch.testing.assert_close(after[..., 4], before[..., 4])


def test_class_can_contain_distinct_tcp_and_non_tcp_flows():
    packets, _, occupied, applicable, labels = source_fixture(flat=False)
    labels[:] = 1
    bounds, support = _training_class_envelopes(
        packets, occupied, applicable, labels, NAMES, CLIPS, MEAN, STD, (20, 6))
    assert bool(support[1][3])
    assert bounds[1][0][0, 3].item() == pytest.approx(0.)
    assert bounds[1][1][0, 3].item() == pytest.approx(256.)


def test_missing_or_contradictory_authority_fails_closed():
    packets, original, occupied, applicable, labels = source_fixture(flat=False)
    attack = NIDSGANAttack(feature_names=NAMES, clip_ranges=CLIPS)
    x = torch.from_numpy(encode_normalized32(original, NAMES, MEAN, STD))
    with pytest.raises(ConfigurationError, match='EVIDENCE_HOLD'):
        attack._mask(x, NAMES, valid_mask=occupied,
            normalization_mean=MEAN, normalization_std=STD, labels=torch.tensor(labels))
    broken = applicable.copy()
    broken[0, 2, 0] = True
    with pytest.raises(ConfigurationError, match='EVIDENCE_HOLD'):
        _training_class_envelopes(packets, occupied, broken, labels, NAMES,
            CLIPS, MEAN, STD, (20, 6))


def test_all_non_tcp_class_has_no_false_empty_win_range():
    packets, _, occupied, applicable, labels = source_fixture(flat=False)
    labels[:] = 1
    applicable[:, :2, 3:5] = False
    packets[:, :2, 3:5] = -1.
    bounds, support = _training_class_envelopes(
        packets, occupied, applicable, labels, NAMES, CLIPS, MEAN, STD, (20, 6))
    assert 1 in bounds
    assert not bool(support[1][3]) and not bool(support[1][4])


def test_v3_checkpoint_roundtrip_preserves_class_support_and_rejects_v2(tmp_path):
    from attacks.feature_space.nids_gan import _Generator
    store = tmp_path / 'seed7.pt'
    expected = {'authorized_source_checkpoint_sha256': 'b' * 64}
    attack = NIDSGANAttack(feature_names=NAMES, checkpoint=str(store), hidden_dim=8, depth=1)
    net = _Generator(120, 8, 1)
    support = torch.tensor([True, True, True, False, False, True])
    payload = {
        'artifact_provenance': expected,
        'format_version': 3, 'attack_name': 'nids_gan', 'seed': 7,
        'feature_names': NAMES, 'input_shape': (120,), 'hidden_dim': 8, 'depth': 1,
        'epsilon': attack.epsilon, 'target_label': attack.target_label,
        'class_bounds': {1: (torch.zeros(120), torch.ones(120))},
        'class_field_support': {1: support},
        'training_applicability_sha256': 'c' * 64,
        'generator_state': net.state_dict(),
    }
    attack.expected_provenance = expected
    torch.save(payload, store)
    loaded = attack._load_generator_once(7, (120,), torch.device('cpu'))
    assert loaded is attack._load_generator_once(99, (120,), torch.device('cpu'))
    torch.testing.assert_close(attack._class_field_support[1], support)
    invalid = NIDSGANAttack(feature_names=NAMES, checkpoint=str(store), hidden_dim=8, depth=1)
    invalid.expected_provenance = expected
    payload['format_version'] = 2
    torch.save(payload, store)
    with pytest.raises(ValueError, match='retrain legacy'):
        invalid._load_generator_once(7, (120,), torch.device('cpu'))


@pytest.mark.parametrize('flat', [False, True])
def test_bound_registered_synthetic_udp_authority(flat, miniature):
    """Use the curated miniature's independent PCAP occurrence verification."""
    from data.ciciomt2024_source import verified_applicability
    from test_ciciomt2024_curated_source import dataset_for
    with dataset_for(miniature, flatten=flat) as dataset:
        full, _ = dataset.raw_arrays()
        selected = np.asarray([3, 0, 4], dtype=np.int64)
        x = full[selected]
        occupancy = np.asarray(dataset.valid_mask)[selected]
        ids = [dataset.sample_ids[int(i)] for i in selected]
        bound = dataset.raw_traffic.select(selected).bind_reference(x, occupancy, ids)
        fields = verified_applicability(bound, x, occupancy, ids)
        assert fields.dtype == np.bool_ and not fields.flags.writeable
        assert fields.shape == (3, 20, 6)
        assert not fields[..., 3:5].any()  # All selected flows are UDP.
        assert fields[0, 0, 0] and fields[1, 0, 0]
        with pytest.raises(ConfigurationError, match='EVIDENCE_HOLD'):
            verified_applicability(bound, x, occupancy, ids[::-1])


def test_repeated_generator_steps_return_only_detached_losses():
    from attacks.feature_space.nids_gan import _Generator, _Critic
    packets, original, occupied, applicable, labels = source_fixture(flat=True)
    x = torch.from_numpy(encode_normalized32(original, NAMES, MEAN, STD))
    attack = NIDSGANAttack(feature_names=NAMES, clip_ranges=CLIPS,
                           hidden_dim=8, depth=1, gradient_penalty=1.)
    bounds, support = _training_class_envelopes(
        packets, occupied, applicable, labels, NAMES, CLIPS, MEAN, STD, (120,))
    attack._class_bounds, attack._class_field_support = bounds, support
    mask = attack._mask(x, NAMES, normalization_mean=MEAN, normalization_std=STD,
                        valid_mask=occupied, source_applicable=applicable,
                        labels=torch.tensor(labels))
    generator = _Generator(120, 8, 1)
    critic = _Critic(120, 8, 1)
    optimizer = torch.optim.Adam(generator.parameters(), lr=.001)
    attack._surrogate_logits = lambda a, _: torch.stack((a[:, 0], -a[:, 0]), dim=1)
    critic.requires_grad_(False)
    for _ in range(12):
        metrics = attack._generator_step(generator, critic, optimizer, x, mask,
                                         torch.tensor(occupied), torch.tensor(labels))
        assert len(metrics) == 4
        assert all(not value.requires_grad and value.grad_fn is None for value in metrics)
        del metrics
    assert all(not p.requires_grad for p in critic.parameters())
