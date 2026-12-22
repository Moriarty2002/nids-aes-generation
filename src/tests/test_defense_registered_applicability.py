"""Source-attested TRAIN masks and distinct PGD-AT/TRADES objectives.

The miniature is a registered synthetic corpus. It is not production evidence.
"""

import copy
import warnings

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from core.dual_representation import encode_normalized32
from core.exceptions import ConfigurationError
from core.packet_schema import CICIOMT2024_FIELDS, CICIOMT2024_PAD_VALUES
from defenses import robust_optimization as optimization
from defenses.empirical_at import (
    _make_endpoint_perturbation_mask_fn,
    _registered_applicability_for_indices,
)
from models.trainer import _batch_packet_mask, train_classifier
from models.wrapper import PyTorchModelWrapper
from test_ciciomt2024_curated_source import miniature, dataset_for

pytestmark = pytest.mark.held_workstream


NAMES = CICIOMT2024_FIELDS
PAD = [CICIOMT2024_PAD_VALUES[name] for name in NAMES]


def clean_pair(flat):
    physical = np.broadcast_to(np.array(PAD, np.float64), (2, 20, 6)).copy()
    physical[0, 0] = [100., 0., 0., -1., -1., 64.]  # UDP
    physical[1, 0] = [100., 0., 0., 0., 0., 64.]    # TCP WIN/FLG=0
    occupied = np.zeros((2, 20), dtype=np.bool_)
    occupied[:, 0] = True
    applicable = np.zeros((2, 20, 6), dtype=np.bool_)
    applicable[:, 0, [0, 1, 2, 5]] = True
    applicable[1, 0, [3, 4]] = True
    normalized = encode_normalized32(physical, NAMES, np.zeros(6), np.ones(6))
    if flat:
        normalized = normalized.reshape(2, 120)
    return torch.from_numpy(normalized), torch.from_numpy(occupied), torch.from_numpy(applicable)


@pytest.mark.parametrize('flat', [False, True])
def test_mixed_batch_masks_udp_tcp_zero_and_padding(flat):
    x, valid, applicable = clean_pair(flat)
    norm = type('N', (), {'mean': np.zeros(6), 'std': np.ones(6)})()
    endpoint = _make_endpoint_perturbation_mask_fn(NAMES, norm)
    y = torch.tensor([1, 1], dtype=torch.long)
    effective = _batch_packet_mask(
        x, y, base_mask_fn=endpoint, packet_valid_mask=valid,
        packet_applicable_mask=applicable,
    ).reshape(2, 20, 6)
    assert effective[0, 0].tolist() == [1., 1., 0., 0., 0., 1.]
    assert effective[1, 0].tolist() == [1., 1., 0., 1., 0., 1.]
    assert not effective[:, 1:].any()
    with pytest.raises(ValueError, match='boolean'):
        _batch_packet_mask(x, y, base_mask_fn=endpoint,
                           packet_valid_mask=valid,
                           packet_applicable_mask=applicable.int())
    contradiction = applicable.clone()
    contradiction[0, 1, 0] = True
    with pytest.raises(ValueError, match='padded'):
        _batch_packet_mask(x, y, base_mask_fn=endpoint,
                           packet_valid_mask=valid,
                           packet_applicable_mask=contradiction)


@pytest.mark.parametrize('flat', [False, True])
def test_inner_optimizers_preserve_inapplicable_and_keep_distinct_losses(flat):
    x, valid, applicable = clean_pair(flat)
    y = torch.tensor([1, 0], dtype=torch.long)
    norm = type('N', (), {'mean': np.zeros(6), 'std': np.ones(6)})()
    endpoint = _make_endpoint_perturbation_mask_fn(NAMES, norm)
    def mask(xb, yb):
        return _batch_packet_mask(xb, yb, base_mask_fn=endpoint,
                                  packet_valid_mask=valid, packet_applicable_mask=applicable)
    torch.manual_seed(7)
    model = nn.Sequential(nn.Flatten(), nn.Linear(120, 2))
    initial = copy.deepcopy(model.state_dict())
    delta = optimization._pgd_delta(model, x, y, .02, .01, 2, mask, valid)
    assert not delta.requires_grad
    assert float(delta.abs().max()) <= .020001
    mask_tensor = mask(x, y).bool()
    assert not delta[~mask_tensor].any()
    assert all(p.grad is None for p in model.parameters())
    for key in initial:
        torch.testing.assert_close(model.state_dict()[key], initial[key])
    loss, logits = optimization._trades_loss_and_logits(
        PyTorchModelWrapper(model), x, y, epsilon=.02, step_size=.01,
        steps=2, beta=2., perturbation_mask_fn=mask, valid_mask=valid,
    )
    assert torch.isfinite(loss) and logits.shape == (2, 2)
    loss.backward()
    assert sum(float(p.grad.abs().sum()) for p in model.parameters()) > 0


@pytest.mark.parametrize('mode', ['pgd', 'trades'])
def test_shuffled_four_tensor_training_updates_outer_model(mode):
    x, valid, applicable = clean_pair(flat=True)
    y = torch.tensor([1, 0], dtype=torch.long)
    norm = type('N', (), {'mean': np.zeros(6), 'std': np.ones(6)})()
    endpoint = _make_endpoint_perturbation_mask_fn(NAMES, norm)
    # Training membership/field applicability stays attached to each row.
    loader = DataLoader(TensorDataset(x, y, valid, applicable), batch_size=1,
                        shuffle=True, generator=torch.Generator().manual_seed(7))
    model = nn.Sequential(nn.Flatten(), nn.Linear(120, 2))
    wrapper = PyTorchModelWrapper(model)
    before = copy.deepcopy(model.state_dict())
    summary = train_classifier(
        wrapper, loader, epochs=1, defense_mode=mode, pgd_epsilon=.01,
        pgd_alpha=.005, pgd_steps=1, trades_beta=2., lr=.001,
        perturbation_mask_fn=endpoint,
    )
    assert summary.defense_mode == mode and summary.epochs == 1
    assert any(not torch.equal(p, before[k]) for k, p in model.state_dict().items())


@pytest.mark.parametrize('flatten', [False, True])
def test_registered_source_selection_independent_of_order_and_padding(miniature, flatten):
    with dataset_for(miniature, flatten=flatten) as dataset:
        source, _ = dataset.raw_arrays()
        selected = np.array([7, 0, 3], dtype=np.int64)
        verified = _registered_applicability_for_indices(
            dataset.raw_traffic, source, dataset.valid_mask,
            dataset.sample_ids, selected,
        )
        assert verified.shape == (3, 20, 6)
        assert verified.dtype == np.bool_
        assert not verified[~dataset.valid_mask[selected]].any()
        physical = np.array(source, copy=True)
        physical[selected[0]].flat[0] += 1
        with pytest.raises((ValueError, ConfigurationError)):
            _registered_applicability_for_indices(
                dataset.raw_traffic, physical, dataset.valid_mask,
                dataset.sample_ids, selected,
            )
        with pytest.raises(ConfigurationError, match='EVIDENCE_HOLD'):
            _registered_applicability_for_indices(
                None, source, dataset.valid_mask, dataset.sample_ids, selected)


@pytest.mark.parametrize('epsilon', [.02, 0.])
def test_source_attested_eat_surrogate_and_gate_miniregistration(miniature, tmp_path, epsilon):
    """Complete synthetic EAT surrogate→generation→gate; accepted-only TRAIN rows."""
    import models.architectures.jmila_surrogate  # registers the actual surrogate
    import attacks.feature_space.pgd  # registers the actual attack
    from defenses.empirical_at import _run_empirical_at
    from core.provenance import manifest_hash
    from data.ciciomt2024_source import verified_applicability

    with dataset_for(miniature, flatten=True) as dataset:
        physical, labels = dataset.raw_arrays()
        x = torch.from_numpy(dataset.normalized_arrays()[0].copy())
        manifest = dataset.committed_split_manifest()
        train = np.array(dataset.partition_indices['train'], dtype=np.int64, copy=True)
        validation = np.array(dataset.partition_indices['validation'], dtype=np.int64, copy=True)
        train.setflags(write=False)
        validation.setflags(write=False)
        selected_ids = set(manifest['train_ids'])
        assert len(train) and len(validation)
        # Read-only registered split indices must not be borrowed as writable
        # PyTorch array storage during surrogate minibatch construction.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                'error', message='The given NumPy array is not writable',
                category=UserWarning,
            )
            adv, adv_labels, stats = _run_empirical_at(
                eat_cfg={
                    'surrogate': {'name':'jmila_surrogate', 'requires_flatten':True,
                                  'params':{'hidden_dims':[8,4], 'dropout':0.},
                                  'training':{'epochs':1, 'batch_size':16,
                                              'lr':.001, 'defense_mode':'none'}},
                    'attack': {'name':'pgd', 'params': {'steps':1, 'epsilon':epsilon,
                        'alpha':.01, 'physical_finalizer':'lattice',
                        'immutable_features':['DIR','FLG']}},
                    'augmentation':{'ratio':.2, 'batch_size':4, 'filter_realizable':True},
                },
                x_tensor=x, y_np=np.asarray(labels, dtype=np.int64),
                train_idx=train, val_idx=validation,
                valid_mask_full=dataset.valid_mask, raw_traffic=dataset.raw_traffic,
                feature_names=tuple(dataset.feature_names),
                normalization=dataset.registered_normalization(),
                num_classes=len(dataset.classes), device=torch.device('cpu'),
                seed=1, checkpoint_dir=tmp_path, logger=None,
                x_physical=physical, sample_ids=dataset.sample_ids,
                split_manifest=manifest, class_mapping=dataset.class_mapping,
                seed_roles={'split':1, 'target':1, 'surrogate':2, 'attack':3},
                padding_values=dataset.pad_values,
            )
        evidence = __import__('json').loads((tmp_path / 'empirical_at_provenance.json').read_text())
        assert evidence['split_manifest_sha256'] == manifest_hash(manifest)
        assert set(evidence['selected_sample_ids']) <= selected_ids
        assert set(evidence['accepted_sample_ids']) <= set(evidence['selected_sample_ids'])
        assert adv.dtype == np.float32 and len(adv) == len(adv_labels)
        assert int(stats['eat_samples_realizable']) == len(adv)
        assert stats['eat_samples_generated'] == stats['eat_samples_selected']
        assert stats['eat_samples_accepted_unchanged'] >= 0
        assert all(v != 0 for v in adv_labels)
        if epsilon == 0.:
            assert len(adv) == 0, 'Accepted unchanged sources must not enter augmentation'
