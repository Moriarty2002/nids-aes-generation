"""Owner-approved primary evaluation presets; configuration/constructor only."""
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from attacks.budget_mode import training_configuration, validate_configuration
from defenses.lee_contract import PRODUCER as LEE_PRODUCER
from core.registry import discover_all
from runtime.factory import _instantiate_attack
from workflow.budget import apply_budget

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
FIELDS = ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')


def configured(monkeypatch, attack, *overrides):
    monkeypatch.setenv('CICIOMT2024_ROOT', '/not-accessed-by-config-test')
    with initialize_config_dir(version_base=None, config_dir=str(CONFIGS)):
        cfg = compose(config_name='config', overrides=[
            'model=random_forest', f'attack={attack}',
            'experiment_dir=/not-accessed-by-config-test', *overrides])
    apply_budget(cfg)
    return OmegaConf.to_container(cfg, resolve=True)


def instance(cfg):
    discover_all()
    cls, params = _instantiate_attack(cfg, FIELDS, target_label=0)
    return cls(**params)


@pytest.mark.parametrize('name,alpha,steps', [('fgsm', None, None),
    ('bim', .02, 10), ('pgd', .01, 40)])
def test_primary_linf_contract(monkeypatch, name, alpha, steps):
    cfg = configured(monkeypatch, name)
    a = cfg['attack']
    assert a['name'] == name and a['targeted'] and a['target_label'] == 0
    assert a['immutable_features'] == ['DIR', 'FLG']
    assert a['clip_ranges'] == cfg['dataset']['clip_ranges']
    assert a['physical_finalizer'] == 'hard_linf_budget_aware'
    assert a['budget_mode'] == 'native' and a['epsilon'] == .10
    if alpha is not None:
        assert (a['alpha'], a['steps']) == (alpha, steps)
    final = instance(cfg).final_budget_contract()
    assert (final.norm, final.epsilon) == ('linf', .10)
    assert cfg['evaluation']['comparable_budget_id'] is None


@pytest.mark.parametrize('name', ['bim', 'pgd'])
def test_smoke_remains_resource_profile(monkeypatch, name):
    cfg = configured(monkeypatch, name, 'budget=smoke')
    assert cfg['attack']['steps'] == 2
    assert cfg['attack']['epsilon'] == .10
    assert cfg['evaluation']['max_samples'] == 128


def test_rf_augmentation_unchanged(monkeypatch):
    # The embedded defense recipe must remain eps=.04 even though the
    # canonical PGD evaluation profile now uses eps=.10.
    for training, method in [('rf_empirical_pgd_ce', 'pgd'),
                              ('rf_empirical_trades_kl', 'trades')]:
        cfg = configured(monkeypatch, 'pgd',
                         f'model/training={training}', 'action=train_nids')
        a = cfg['model']['training']['empirical_at']['attack']
        assert a['name'] == method
        assert (a['epsilon'], a['alpha'], a['steps']) == (.04, .01, 10)
        assert a['physical_finalizer'] == 'lattice'


def test_lee_native_fgsm_recipe_is_not_canonical_evaluation(monkeypatch):
    cfg = configured(monkeypatch, 'fgsm')
    assert cfg['attack']['epsilon'] == .10
    # Lee calibration constructs its own frozen FGSM, not the Hydra attack.
    assert LEE_PRODUCER['epsilon'] == .01
    assert LEE_PRODUCER['targeted'] is True
    assert LEE_PRODUCER['target_label'] == 0
    assert LEE_PRODUCER['physical_finalizer'] == 'hard_linf_budget_aware'


@pytest.mark.parametrize('profile', ['smoke', 'research'])
def test_tdtce_fit_identity_unchanged(monkeypatch, profile):
    old = configured(monkeypatch, 'tdtce', f'budget={profile}')
    new = configured(monkeypatch, 'tdtce_unbounded', f'budget={profile}')
    a, b = old['attack'], new['attack']
    assert training_configuration(a) == training_configuration(b)
    assert b['name'] == 'tdtce'
    assert a['checkpoint'] == b['checkpoint'] and a['variant'] == b['variant']
    assert a['epsilon'] == b['epsilon'] == .04
    assert instance(new).final_budget_contract() is None
    with pytest.raises(ValueError, match='evaluation-only'):
        validate_configuration(b, action='train_attack')


def test_pointwise_standalone_and_saved_seed_distinct(monkeypatch):
    native = configured(monkeypatch, 'nids_constrained_pointwise')
    a = instance(native)
    assert a.final_budget_contract().epsilon == .03
    assert a.relative_init_fraction is None
    relative = configured(monkeypatch, 'pointwise_relative')
    b = instance(relative)
    assert relative['attack']['name'] == 'nids_constrained_pointwise'
    assert b.final_budget_contract() is None and b.relative_init_fraction == .50
    assert (b.init_queries, b.max_queries, b.binary_steps) == (10, 1000, 10)
    hybrid = configured(monkeypatch, 'nids_constrained_pointwise',
                        'attack.budget_mode=unbounded', 'attack.physical_finalizer=lattice',
                        '+evaluation.pointwise_seed_cache=/not-accessed-by-config-test')
    c = instance(hybrid)
    assert c.final_budget_contract() is None and c.relative_init_fraction is None
    assert c.max_queries == 1000


def test_native_other_method_budgets(monkeypatch):
    gan = instance(configured(monkeypatch, 'nids_gan')).final_budget_contract()
    assert (gan.norm, gan.epsilon) == ('l2', .30)
    jsma = configured(monkeypatch, 'jsma')['attack']
    assert (jsma['theta'], jsma['max_perturbation_ratio']) == (.10, .10)
    for name in ('jsma', 'cw', 'deepfool'):
        assert instance(configured(monkeypatch, name)).final_budget_contract() is None
