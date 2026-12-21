"""Focused model-free fidelity and source-contract tests for benign centroid drift."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from attacks.budget_mode import contract, training_configuration
from attacks.feature_space import benign_centroid_drift as method
from attacks.feature_space.benign_centroid_drift import (
    BenignCentroidDriftAttack,
    _benign_centroid,
)
from core.dual_representation import encode_normalized32
from core.exceptions import ConfigurationError
from core.packet_schema import CICIOMT2024_FIELDS


@pytest.fixture
def original() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    physical = np.zeros((3, 20, 6), dtype=np.float64)
    physical[..., 2] = -1
    physical[..., 3:5] = -1
    physical[0, 0] = [100, 0, 0, 400, 16, 64]
    physical[0, 1] = [90, 2, 1, 150, 18, 60]  # victim packet: immutable
    physical[1, 0] = [70, 0, 0, 500, 16, 50]  # benign: never altered
    physical[2, 0] = [110, 0, 0, -1, -1, 60]  # non-TCP sentinels
    valid = np.zeros((3, 20), dtype=np.bool_)
    valid[0, :2] = True
    valid[1:, :1] = True
    applicable = np.broadcast_to(valid[..., None], physical.shape).copy()
    applicable[2, 0, 3:5] = False
    labels = np.array([3, 0, 2], dtype=np.int64)
    return physical, labels, valid, applicable


def _fitted_attack(tmp_path: Path, strength: float, support: np.ndarray | None = None):
    center = np.zeros((20, 6), dtype=np.float64)
    center[0] = [20, 1, 0, 100, 0, 80]
    counts = np.zeros((20, 6), dtype=np.int64)
    counts[0, [0, 1, 3, 5]] = 5
    if support is not None:
        counts = support.copy()
    path = tmp_path / 'centroid_seed7.pt'
    torch.save({
        'attack_name': 'benign_centroid_drift',
        'format_version': 1,
        'seed': 7,
        'input_shape': (20, 6),
        'feature_names': CICIOMT2024_FIELDS,
        'target_label': 0,
        'artifact_provenance': {'source': 'verified_training'},
        'centroid': torch.from_numpy(center),
        'support_counts': torch.from_numpy(counts),
    }, path)
    attack = BenignCentroidDriftAttack(
        strength=strength, feature_names=CICIOMT2024_FIELDS,
        immutable_features=('DIR', 'FLG'), physical_finalizer='lattice',
        clip_ranges={'PL': (0, 1500), 'IAT': (0, 1e6),
                     'WIN': (0, 65535), 'TTL': (0, 255)},
        checkpoint=str(path),
    )
    attack.expected_provenance = {'source': 'verified_training'}
    return attack


def _generate(attack, original, layout):
    physical, labels, valid, applicable = original
    clean = physical.copy().reshape((3, 120) if layout == 'flat' else (3, 20, 6))
    pristine = clean.copy()
    result = attack.generate(
        clean, labels, seed=7, valid_mask=valid, _source_applicable=applicable,
        _clean_authoritative_physical=clean.copy(),
        normalization_mean=np.zeros(6, dtype=np.float64),
        normalization_std=np.ones(6, dtype=np.float64),
    )
    np.testing.assert_array_equal(clean.view(np.uint64), pristine.view(np.uint64))
    return result


@pytest.mark.parametrize('layout', ['flat', 'sequence'])
def test_exact_interpolation_physical_finalizer_and_protection(original, tmp_path, layout):
    result = _generate(_fitted_attack(tmp_path, .25), original, layout)
    actual = result.authoritative_physical.reshape(3, 20, 6)
    # PL=round(100+.25*(20-100)), TTL=round(64+.25*(80-64)).
    # IAT is still continuous; only the shared physical finalizer rounds PL/WIN/TTL.
    np.testing.assert_array_equal(actual[0, 0], [80, .25, 0, 325, 16, 68])
    np.testing.assert_array_equal(actual[0, 1], original[0][0, 1])
    np.testing.assert_array_equal(actual[1], original[0][1])
    np.testing.assert_array_equal(actual[2, 0, 3:5], [-1, -1])
    np.testing.assert_array_equal(actual[:, 2:], original[0][:, 2:])
    np.testing.assert_array_equal(result.adversarial,
        encode_normalized32(result.authoritative_physical, CICIOMT2024_FIELDS,
                            np.zeros(6), np.ones(6)))
    assert result.adversarial.dtype == np.float32
    assert result.queries.tolist() == [0, 0, 0]
    assert result.success_mask is None
    assert result.metadata['method_diagnostics']['supported_rows'] == 2
    assert contract('benign_centroid_drift')['support_status'] == 'natively_no_hard_norm'
    assert _fitted_attack(tmp_path, .25).final_budget_contract() is None


@pytest.mark.parametrize('strength', [0, 1])
def test_strength_endpoints_are_literal_interpolation(original, tmp_path, strength):
    result = _generate(_fitted_attack(tmp_path, strength), original, 'sequence')
    out = result.authoritative_physical.reshape(3, 20, 6)
    if strength == 0:
        np.testing.assert_array_equal(out, original[0])
        assert result.metadata['method_diagnostics']['proposal_changed_rows'] == 0
    else:
        assert out[0, 0, 0] == 20
        assert out[0, 0, 5] == 80
        np.testing.assert_array_equal(out[0, 1], original[0][0, 1])
        # No global endpoint collapse can be claimed: masks differ by protocol.
        assert out[2, 0, 3] == -1


def test_no_observed_support_causes_no_op(original, tmp_path):
    result = _generate(_fitted_attack(tmp_path, .4, np.zeros((20, 6), dtype=np.int64)),
                       original, 'flat')
    np.testing.assert_array_equal(result.authoritative_physical.reshape(3, 20, 6), original[0])
    assert result.metadata['method_diagnostics']['unsupported_or_protected_rows'] == 2


def test_source_masks_required_and_checkpoint_provenance_fails_closed(original, tmp_path):
    attack = _fitted_attack(tmp_path, .25)
    x, y, valid, applicable = original
    with pytest.raises(ConfigurationError, match='occupancy and applicability'):
        attack.generate(x, y, seed=7, valid_mask=valid,
                        normalization_mean=np.zeros(6), normalization_std=np.ones(6),
                        _clean_authoritative_physical=x.copy())
    attack.expected_provenance = {'source': 'different_partition'}
    with pytest.raises(ConfigurationError, match='provenance'):
        _generate(attack, original, 'sequence')
    bad = applicable.copy()
    bad[:, 2, 0] = True  # asserts applicability to padding
    with pytest.raises(ConfigurationError, match='applicable padding'):
        attack.generate(x, y, seed=7, valid_mask=valid, _source_applicable=bad,
                        normalization_mean=np.zeros(6), normalization_std=np.ones(6),
                        _clean_authoritative_physical=x.copy())


def test_centroid_training_excludes_padding_victim_and_tcp_sentinels():
    packets = np.zeros((2, 20, 6), dtype=np.float64)
    packets[0, 0] = [10, 0, 0, 100, 16, 64]
    packets[1, 0] = [30, 0, 0, -1, -1, 128]
    packets[1, 1] = [999, 3, 1, 200, 16, 200]
    real = np.zeros((2, 20), dtype=np.bool_)
    real[:, 0] = True
    real[1, 1] = True
    applicable = np.broadcast_to(real[..., None], packets.shape).copy()
    applicable[1, 0, 3:5] = False  # legitimate non-TCP non-applicability
    sums, counts = _benign_centroid(packets, real, applicable)
    assert counts[0, 0] == 2 and sums[0, 0] == 40
    assert counts[0, 3] == 1 and sums[0, 3] == 100
    assert not counts[1].any() and not counts[2:].any()
    assert not counts[:, 2].any() and not counts[:, 4].any()


@pytest.mark.parametrize('layout', ['sequence', 'flat'])
def test_train_attack_checkpoint_uses_only_authorized_train_benign(monkeypatch, tmp_path, layout):
    # Artificial source: the withheld benign 9000-value would poison the fit
    # if TRAIN membership were ignored. This tests the train_attack plugin path.
    x = np.zeros((4, 20, 6), dtype=np.float64)
    x[..., 2] = -1
    x[0, 0] = [10, 0, 0, 200, 16, 60]
    x[1, 0] = [30, 0, 0, -1, -1, 80]
    x[2, 0] = [9000, 0, 0, 300, 16, 200]  # withheld benign: VAL/TEST
    x[3, 0] = [123, 0, 0, 400, 16, 100]  # TRAIN malicious
    valid = np.zeros((4, 20), dtype=np.bool_)
    valid[:, 0] = True
    applicable = np.broadcast_to(valid[..., None], x.shape).copy()
    applicable[1, 0, 3:5] = False

    class Bound:
        def __init__(self, indices):
            self.indices = indices

        def bind_reference(self, physical, occupied, ids):
            assert ids == tuple(f'id{i}' for i in self.indices)
            required = (len(self.indices), 120) if layout == 'flat' else (len(self.indices), 20, 6)
            assert physical.shape == required
            assert physical.dtype == np.float64
            assert occupied.shape == (len(self.indices), 20)
            assert occupied.dtype == np.bool_
            return self

    class Source:
        def select(self, indices):
            return Bound(indices)

    class Dataset:
        feature_names = CICIOMT2024_FIELDS
        class_mapping = {'benign': 0, 'malicious': 1}
        valid_mask = valid
        raw_traffic = Source()
        sample_ids = tuple(f'id{i}' for i in range(4))

        def __init__(self, *, flatten=False):
            self.flatten = flatten

        def raw_arrays(self):
            raw = x.reshape(4, 120) if self.flatten else x
            return raw, np.array([0, 0, 0, 1], dtype=np.int64)

        def close(self):
            pass

    def _shape(cfg):
        cfg['dataset']['params']['flatten'] = layout == 'flat'

    def _dataset(cfg, seed):
        assert seed == 7
        assert cfg['dataset']['params']['flatten'] == (layout == 'flat')
        return Dataset(flatten=layout == 'flat')

    def _split(manifest, dataset, partition):
        assert partition == 'train'
        return np.array([0, 1, 3], dtype=np.int64)

    def _provenance(**kwargs):
        assert kwargs['source_role'] == 'dataset'
        assert kwargs['access_mode'] == 'model_independent'
        assert kwargs['input_shape'] == ((120,) if layout == 'flat' else (20, 6))
        return {'train': 'only', 'source_role': 'dataset'}

    Dataset.committed_split_manifest = lambda self: {'seed': 7, 'train_ids': ['id0', 'id1', 'id3']}
    monkeypatch.setattr(method, '_inject_dynamic_dataset_shape', _shape)
    monkeypatch.setattr(method, '_instantiate_dataset', _dataset)
    monkeypatch.setattr(method, 'split_indices', _split)
    monkeypatch.setattr(method, 'validate_registered_split_protocol',
                        lambda manifest, config, seed: None)
    monkeypatch.setattr(method, 'generator_artifact_provenance', _provenance)
    monkeypatch.setattr(method, 'verified_applicability',
                        lambda bound, physical, occupied, ids: applicable[bound.indices])
    destination = tmp_path / 'centroid_{seed}.pt'
    config = {
        'attack': {'name': 'benign_centroid_drift', 'checkpoint': str(destination),
                   'params': {'strength': .2}},
        'dataset': {'name': 'ciciomt2024', 'params': {}},
        'model': {'name': 'mlp', 'requires_flatten': layout == 'flat'},
        'surrogate_model': {'enabled': False},
        'evaluation': {'attack_access': 'model_independent'},
        'seed_roles': {'split': 7},
    }
    metrics = BenignCentroidDriftAttack.train(config=config, seed=7, gpu='cpu')
    payload = torch.load(str(destination).format(seed=7), map_location='cpu', weights_only=True)
    assert payload['artifact_provenance']['source_role'] == 'dataset'
    assert metrics['benign_centroid_train_flows'] == 2
    assert payload['support_counts'][0, 0] == 2
    assert payload['support_counts'][0, 3] == 1
    assert payload['centroid'][0, 0] == 20
    assert payload['centroid'][0, 3] == 200
    assert payload['centroid'][0, 5] == 70
    assert payload['centroid'][1, 0] == 0  # unsupported, never used


def test_training_artifact_reusable_across_paper_strength_sweep():
    first = {'name': 'benign_centroid_drift', 'variant': 'masked_packet_centroid_v1',
             'budget_mode': 'native', 'physical_finalizer': 'lattice',
             'params': {'strength': .2, 'target_label': 0}}
    second = {**first, 'params': {'strength': .7, 'target_label': 0}}
    assert training_configuration(first) == training_configuration(second)


def test_read_only_masks_tcp_zero_window_and_nine_bit_flags(original, tmp_path):
    physical, labels, occupied, applicable = original
    physical[0, 0, 3] = 0  # valid TCP zero, not a non-TCP sentinel
    physical[0, 0, 4] = 511  # legal 9-bit TCP flags remain immutable
    occupied.setflags(write=False)
    applicable.setflags(write=False)
    before_occupied = occupied.copy()
    before_applicable = applicable.copy()
    result = _generate(_fitted_attack(tmp_path, .25), original, 'sequence')
    out = result.authoritative_physical.reshape(3, 20, 6)
    assert out[0, 0, 3] == 25
    assert out[0, 0, 4] == 511
    np.testing.assert_array_equal(occupied, before_occupied)
    np.testing.assert_array_equal(applicable, before_applicable)


@pytest.mark.parametrize('bad_strength', [-0.01, 1.01, np.nan, np.inf, True])
def test_invalid_interpolation_strength_fails_before_generation(bad_strength):
    with pytest.raises(ValueError, match='strength'):
        BenignCentroidDriftAttack(strength=bad_strength,
                                  feature_names=CICIOMT2024_FIELDS)


def test_registry_factory_and_yaml_constructor():
    from omegaconf import OmegaConf
    from core.registry import ATTACKS, discover_all
    from runtime.factory import _instantiate_attack

    discover_all()
    assert ATTACKS.get('benign_centroid_drift') is BenignCentroidDriftAttack
    yaml_path = Path(__file__).resolve().parents[1] / 'configs/attack/benign_centroid_drift.yaml'
    block = OmegaConf.to_container(OmegaConf.load(yaml_path), resolve=False)
    cls, params = _instantiate_attack(
        {'attack': block, 'dataset': {'params': {'include_padding_indicator': False}}},
        CICIOMT2024_FIELDS, target_label=0)
    instance = cls(**params)
    assert instance.strength == .2
    assert instance.final_budget_contract() is None
    assert instance.physical_finalizer == 'lattice'
