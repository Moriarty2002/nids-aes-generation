"""Post-generation physical projection of PGD-AT/TRADES training views.

Controlled synthetic fixtures only. The inner optimizers and outer losses must
be unchanged; the projection is one integrity/range adaptation of their output.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import attacks.feature_space.pgd  # noqa: F401 - registers the budget contract
from core.dual_representation import decode_physical64, encode_normalized32
from core.packet_schema import CICIOMT2024_FIELDS as NAMES, CICIOMT2024_PAD_VALUES
from defenses import robust_optimization as optimization
from defenses.empirical_at import _make_physical_projection_fn
from models.trainer import train_classifier
from models.wrapper import PyTorchModelWrapper
from test_ciciomt2024_curated_source import dataset_for, miniature  # noqa: F401
from workflow import train as training_workflow

EPS = .04
CFG = {'dataset': {'immutable_features': ['DIR', 'FLG'], 'clip_ranges': {
    'WIN': [0., 65535.], 'TTL': [0., 255.], 'PL': [0., 1500.], 'IAT': [0., 1e6]}}}
NORM = SimpleNamespace(mean=np.array([300., 1000., 0., 1000., 2., 64.], np.float32),
                       std=np.array([400., 5000., 1., 9000., 8., 50.], np.float32))


def batch():
    """Row 0 TCP, row 1 non-TCP, row 2 outside the declared IAT range."""
    pad = np.array([CICIOMT2024_PAD_VALUES[n] for n in NAMES])
    physical = np.broadcast_to(pad, (3, 20, 6)).copy()
    occupied = np.zeros((3, 20), np.bool_)
    applicable = np.zeros((3, 20, 6), np.bool_)
    for row, count in enumerate((5, 3, 2)):
        occupied[row, :count] = True
        for t in range(count):
            direction = float(t % 2)  # odd positions are protected victim-side rows
            win, flg = (500., 16.) if row != 1 else (-1., -1.)
            physical[row, t] = [100. + t, 10. + t, direction, win, flg, 64.]
        applicable[row, :count, [0, 1, 2, 5]] = True
        applicable[row, :count, [3, 4]] = row != 1
    physical[2, 0, 1] = 2e6
    clean = encode_normalized32(physical, NAMES, NORM.mean, NORM.std)
    return (torch.from_numpy(physical.reshape(3, 120)), torch.from_numpy(clean.reshape(3, 120)),
            torch.from_numpy(occupied), torch.from_numpy(applicable))


def test_projection_preserves_budget_integrity_and_ranges():
    physical, clean, occupied, applicable = batch()
    project, counts = _make_physical_projection_fn(CFG, NAMES, NORM, epsilon=EPS)
    generator = torch.Generator().manual_seed(3)
    # Deliberately unmasked proposal: the finalizer must protect the contract itself.
    proposal = clean + EPS * (torch.randint(0, 2, clean.shape, generator=generator) * 2 - 1)
    out = project(proposal, clean, physical=physical, valid_mask=occupied, applicable=applicable)
    assert out.dtype == torch.float32 and out.shape == clean.shape and not out.requires_grad
    assert float((out.double() - clean.double()).abs().max()) <= float(np.float32(EPS))
    changed = (out != clean).reshape(3, 20, 6)
    assert changed[0].any()
    assert not changed[..., NAMES.index('DIR')].any() and not changed[..., NAMES.index('FLG')].any()
    assert not changed[~occupied].any() and not changed[~applicable].any()
    assert not changed[:, 1::2].any(), 'DIR=1 rows are protected'
    assert not changed[2].any(), 'unsupported source rows return their clean tensor'
    decoded = decode_physical64(out.numpy(), NAMES, NORM.mean, NORM.std).reshape(3, 20, 6)
    for name, upper in (('PL', 1500), ('WIN', 65535), ('TTL', 255)):
        values = decoded[..., NAMES.index(name)][changed[..., NAMES.index(name)].numpy()]
        assert np.all((values >= -1e-3) & (values <= upper + 1e-3))
        np.testing.assert_allclose(values, np.rint(values), atol=1e-2)
    assert counts['method_unsupported'] == 1 and sum(counts.values()) == 3


@pytest.mark.parametrize('mode', ['pgd', 'trades'])
def test_one_projection_after_unchanged_inner_loop(mode):
    physical, clean, occupied, applicable = batch()
    y = torch.tensor([0, 1, 2])
    torch.manual_seed(5)
    model = nn.Sequential(nn.Linear(120, 16), nn.ReLU(), nn.Dropout(.2), nn.Linear(16, 3))
    wrapper = PyTorchModelWrapper(model)
    seen: list[torch.Tensor] = []
    model.register_forward_pre_hook(lambda _m, args: seen.append(args[0].detach().clone()))
    step = optimization.make_step_fn(mode, wrapper=wrapper, epsilon=EPS, alpha=.01, steps=3,
                                     trades_beta=6., perturbation_mask_fn=None)
    project, _ = _make_physical_projection_fn(CFG, NAMES, NORM, epsilon=EPS)
    calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    def recording(adversarial, source):
        out = project(adversarial, source, physical=physical, valid_mask=occupied,
                      applicable=applicable)
        calls.append((adversarial.clone(), out.clone()))
        return out

    runs = []
    for projection in (None, recording):
        seen.clear()
        torch.manual_seed(11)
        model.train()
        step(model, clean, y, None, occupied, projection)
        runs.append((list(seen), torch.get_rng_state()))
    (base, base_rng), (physical_run, physical_rng) = runs
    assert len(calls) == 1
    assert torch.equal(base_rng, physical_rng), 'projection must not consume training RNG'
    # PGD: three inner forwards, then the outer one. TRADES: clean reference,
    # three inner, natural clean, adversarial, clean again.
    index = 3 if mode == 'pgd' else 5
    assert len(base) == len(physical_run)
    for i, (left, right) in enumerate(zip(base, physical_run)):
        if i != index:
            assert torch.equal(left, right)
    assert torch.equal(calls[0][0], base[index])
    assert torch.equal(calls[0][1], physical_run[index])


@pytest.mark.parametrize('mode', ['pgd', 'trades'])
def test_trainer_requires_and_uses_physical_rows(mode):
    physical, clean, occupied, applicable = batch()
    y = torch.tensor([0, 1, 2])
    full = DataLoader(TensorDataset(clean, y, occupied, applicable, physical), batch_size=2)
    short = DataLoader(TensorDataset(clean, y, occupied, applicable), batch_size=2)
    project, counts = _make_physical_projection_fn(CFG, NAMES, NORM, epsilon=EPS)
    wrapper = PyTorchModelWrapper(nn.Sequential(nn.Linear(120, 3)))
    options = dict(epochs=1, defense_mode=mode, pgd_epsilon=EPS, pgd_alpha=.01, pgd_steps=1)
    summary = train_classifier(wrapper, full, physical_projection_fn=project, **options)
    assert np.isfinite(summary.train_loss) and sum(counts.values()) == 3
    for loader, fn in ((short, project), (full, None)):
        with pytest.raises(ValueError, match='Physical projection'):
            train_classifier(wrapper, loader, physical_projection_fn=fn, **options)
    with pytest.raises(ValueError, match='robust'):
        train_classifier(wrapper, full, physical_projection_fn=project, epochs=1,
                         defense_mode='none')


def test_default_is_feature_space_reference():
    configs = Path(__file__).resolve().parents[1] / 'configs/model/training'
    # Opt-in only: the native training defaults carry no adaptation key.
    assert 'physical_projection' not in OmegaConf.load(configs / 'default.yaml')


@pytest.mark.parametrize('mode', ['pgd', 'trades'])
def test_registered_training_workflow_records_projection(miniature, tmp_path, monkeypatch, mode):
    # Production split pins cannot describe the synthetic corpus: substitute only
    # the dataset loader and run the rest of the training workflow unchanged.
    monkeypatch.setattr(training_workflow, '_instantiate_dataset',
                        lambda cfg, seed: dataset_for(miniature, seed, True))
    configs = Path(__file__).resolve().parents[1] / 'configs'
    with initialize_config_dir(config_dir=str(configs), version_base=None):
        composed = compose('config', overrides=[
            'budget=smoke', 'model=mlp', f'experiment_dir={tmp_path}',
            f'++model.training.defense_mode={mode}', '++model.training.epochs=1',
            '++model.training.batch_size=16', '++model.training.pgd_epsilon=0.04',
            '++model.training.pgd_alpha=0.01', '++model.training.pgd_steps=1',
            '++model.training.trades_beta=6.0', '++model.training.physical_projection=true'])
    config = OmegaConf.to_container(composed, resolve=False)
    config['seed_roles'] = {key: None for key in config['seed_roles']}
    config['model']['checkpoint'] = f'{tmp_path}/checkpoints/targets/mlp/{mode}/seed{{seed}}/nids.pt'
    result = training_workflow.train_nids_seed(config=config, seed=1, gpu='cpu')
    rows = sum(value for key, value in result.items() if key.startswith('projection_rows_'))
    saved = torch.load(tmp_path / f'checkpoints/targets/mlp/{mode}/seed1/nids.pt',
                       weights_only=False)
    record = saved['training_physical_projection']
    assert rows > 0 and rows == sum(record['row_counts_all_epochs'].values())
    assert record['row_counts_all_epochs'].get('source_effective', 0) > 0
    assert record['stage'] == 'post_generation_once' and record['gatekeeper_admission'] is False
