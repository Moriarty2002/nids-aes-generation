"""Scientific method-identity regressions against the exact progress-logging baseline."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from attacks.feature_space.a2pm import A2PMAttack
from attacks.feature_space.amd_gan import AMDGANFeatureAttack
from orchestrator import runner


NAMES = ("PL", "IAT", "DIR", "WIN", "FLG", "TTL")


def test_runner_off_casefold_and_legacy_workflow(tmp_path, monkeypatch):
    executed = []

    def legacy(*, config, seed, gpu, logger):
        executed.append((seed, gpu))
        return {"score": 1.5}

    original_import = runner.importlib.import_module
    monkeypatch.setattr(runner.importlib, "import_module", lambda name, package=None: SimpleNamespace(legacy=legacy) if name == "legacy_module" else original_import(name, package))
    result = runner._invoke_dotted("legacy_module:legacy", {"output_dir": str(tmp_path), "progress": " OFF "}, 7, "cpu")
    assert result == {"score": 1.5}
    assert executed == [(7, "cpu")]
    assert not list((tmp_path / 'logs').glob('progress_seed_*.json'))
    assert (tmp_path / 'logs' / 'seed_7.log').exists()


def test_runner_modern_workflow_receives_publisher_and_internal_typeerrors_not_retried(tmp_path, monkeypatch):
    received = []

    def modern(*, config, seed, gpu, logger, progress=None):
        received.append(progress)
        if progress:
            progress('fit', completed=1, total=2, unit='batches')
        return {"score": 2.0}

    original_import = runner.importlib.import_module
    monkeypatch.setattr(runner.importlib, 'import_module', lambda name, package=None: SimpleNamespace(modern=modern) if name == 'dummy' else original_import(name, package))
    assert runner._invoke_dotted('dummy:modern', {"output_dir": str(tmp_path), "progress": "ON"}, 8, 'cpu') == {'score': 2.0}
    assert len(received) == 1 and callable(received[0])
    assert (tmp_path / 'logs' / 'progress_seed_8.json').exists()

    calls = []
    def broken(*, config, seed, gpu, logger, progress=None):
        calls.append(seed)
        raise TypeError('inside-workflow defect')
    monkeypatch.setattr(runner.importlib, 'import_module', lambda name, package=None: SimpleNamespace(broken=broken) if name == 'dummy' else original_import(name, package))
    with pytest.raises(TypeError, match='inside-workflow defect'):
        runner._invoke_dotted('dummy:broken', {"output_dir": str(tmp_path), "progress": "off"}, 9, 'cpu')
    assert calls == [9]


def test_runner_invalid_progress_rejected_at_worker_boundary(tmp_path):
    with pytest.raises(ValueError, match='progress'):
        runner._invoke_dotted('unnecessary:target', {'output_dir': str(tmp_path), 'progress': 'bogus'}, 3, 'cpu')


def test_a2pm_active_schema_preserves_mandatory_flag_and_rejects_unknown_name():
    attack=A2PMAttack(feature_names=NAMES)
    assert attack.operates_on_physical_features
    with pytest.raises(ValueError,match='Unknown|schema'):
        attack._validate_schema(('PL','IAT','DIR','WIN','FLG','UNKNOWN'))


def test_a2pm_active_schema_permutation_is_name_aware():
    permutation=('TTL','FLG','PL','IAT','WIN','DIR')
    attack=A2PMAttack(patterns=[dict(type='interval',features=[3],ratio=.1)],
                       feature_names=permutation,immutable_features=['DIR','FLG'])
    attack._validate_schema(permutation)


@pytest.mark.held_workstream
def test_amd_gan_flag_is_immutable_even_without_user_immutable_list():
    attack = AMDGANFeatureAttack(continuous_idx=[1, 4], categorical_idx=[0, 2, 3, 5],
                                 feature_names=NAMES)
    with pytest.raises(ValueError, match='FLG|IAT|Immutable'):
        attack._immutable_indices(NAMES)


@pytest.mark.held_workstream
def test_amd_gan_rejects_unrecognized_six_column_feature_schema():
    attack = AMDGANFeatureAttack(continuous_idx=[1], categorical_idx=[0, 2, 3, 4, 5],
                                 feature_names=('PL','IAT','DIR','WIN','FLG','UNKNOWN'))
    with pytest.raises(ValueError, match='Unknown|unsupported|schema'):
        attack._immutable_indices(attack.feature_names)


@pytest.mark.held_workstream
def test_amd_gan_conditions_on_both_immutable_fields_and_permuted_names():
    names = ('TTL', 'FLG', 'PL', 'IAT', 'WIN', 'DIR')
    attack = AMDGANFeatureAttack(continuous_idx=[3], categorical_idx=[0, 1, 2, 4, 5],
                                 feature_names=names)
    assert attack._immutable_indices(names) == (1, 5)


@pytest.mark.held_workstream
def test_defense_trades_clean_reference_kl_and_zero_beta():
    from defenses.robust_optimization import _kl_from_logits, trades_loss, _classification_loss
    from models.wrapper import PyTorchModelWrapper
    model = torch.nn.Linear(3, 3, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1., .3, -.2], [-.5, 1., .1], [.2, -.4, 1.]]))
    wrapper = PyTorchModelWrapper(model, torch.device('cpu'))
    x = torch.tensor([[.5, .3, .2], [.1, .7, .5]], dtype=torch.float32)
    y = torch.tensor([1, 2], dtype=torch.int64)
    loss = trades_loss(wrapper, x, y, beta=0.0, epsilon=0.1, step_size=.02, steps=2)
    assert torch.allclose(loss, _classification_loss(model(x), y), atol=1e-6)
    clean = model(x).detach()
    adv = model(x + .05)
    expected = torch.nn.functional.kl_div(adv.log_softmax(-1), clean.softmax(-1), reduction='batchmean')
    assert torch.allclose(_kl_from_logits(clean, adv), expected, atol=1e-6)


@pytest.mark.held_workstream
def test_defense_pgd_inner_ascends_ce_and_respects_immutable_coordinates():
    from defenses.robust_optimization import _pgd_delta, _classification_loss
    torch.manual_seed(3)
    model = torch.nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1., -.2, .3], [-1., .4, -.5]]))
    x = torch.tensor([[.2, .1, .5]], dtype=torch.float32)
    y = torch.tensor([0], dtype=torch.int64)
    mask_fn = lambda _x, _y: torch.tensor([[1., 0., 0.]])
    torch.manual_seed(12)
    initial = torch.empty_like(x).uniform_(-.1, .1) * mask_fn(x, y)
    torch.manual_seed(12)
    actual = _pgd_delta(model, x, y, epsilon=.1, alpha=.02, steps=1,
                        perturbation_mask_fn=mask_fn)
    assert torch.all(actual[:, 1:] == 0)
    assert torch.max(torch.abs(actual)) <= .1 + 1e-6
    assert _classification_loss(model(x+actual),y) >= _classification_loss(model(x+initial),y) - 1e-6


def _assert_profile_method_inventory(rows, profiles):
    """Hydra profiles select an algorithm; filenames do not define methods."""
    identities = [row['method'] for row in rows]
    assert len(set(identities)) == len(identities), 'Duplicate method identity'
    methods = {row['method'] for row in rows if row['kind'] == 'attack'}
    declared = {profile['name'] for profile in profiles}
    assert declared <= methods, f'Unknown profile method: {declared - methods}'
    assert methods == declared, 'Attack inventory and declared profile methods differ'


def test_profile_method_inventory_allows_multiple_fgsm_profiles():
    rows = [dict(method='fgsm', kind='attack')]
    _assert_profile_method_inventory(rows, [dict(name='fgsm'), dict(name='fgsm', epsilon=.02)])


def test_profile_method_inventory_rejects_unknown_method():
    with pytest.raises(AssertionError, match='Unknown profile method'):
        _assert_profile_method_inventory([dict(method='fgsm', kind='attack')],
                                         [dict(name='unknown')])


def test_profile_method_inventory_rejects_duplicate_method_rows():
    with pytest.raises(AssertionError, match='Duplicate method identity'):
        _assert_profile_method_inventory([dict(method='fgsm', kind='attack')] * 2,
                                         [dict(name='fgsm')])


def test_research_fidelity_inventory_covers_configured_methods_and_explicit_roles():
    import csv
    import yaml
    from pathlib import Path
    base = Path(__file__).resolve().parents[1]
    manifest = base / 'attacks' / 'PRIMARY_METHOD_FIDELITY.csv'
    with manifest.open(newline='', encoding='utf8') as file:
        rows = list(csv.DictReader(file))
    profiles = [yaml.safe_load(path.read_text())
                for path in (base / 'configs' / 'attack').glob('*.yaml')]
    _assert_profile_method_inventory(rows, profiles)
    assert {r['method'] for r in rows if r['kind'] in {'defense', 'detector'}} == {
        'pgd_at', 'trades_at', 'empirical_at', 'mahalanobis',
        'mahalanobis_multilayer_val_calibrated'
    }
    for row in rows:
        assert (base / row['configuration']).is_file()
        assert row['fidelity_label'] in {
            'paper_core_native_adaptation', 'method_inspired_variant',
            'paper_details_unverified', 'diagnostic_only'
        }
        assert row['setting_provenance'] in {
            'from_paper_table', 'from_official_example', 'NIDS_adaptation', 'unknown'
        }
        assert row['native_yaml_settings_json']
        assert row['missing_primary_evidence']
    methods = {row['method']: row for row in rows}
    assert len(methods) == len(rows), 'Duplicate method identity'
    assert 'square' not in methods
    assert methods['tantra']['source_fidelity_status'] == 'source_fidelity_unverified'
    assert methods['tantra']['publication_role'] == 'unverified'
    assert methods['trades']['publication_role'] == 'defense_only'
    assert methods['transformer_gan']['publication_role'] == 'custom_placeholder'
    assert methods['amd_gan']['publication_role'] == 'distributional_stress'
    assert not any(row['fidelity_label'] == 'paper_exact' for row in rows)
    a2pm = next(row for row in rows if row['method'] == 'a2pm')
    assert 'author' in a2pm['setting_evidence'].lower() and 'not' in a2pm['setting_evidence'].lower()
