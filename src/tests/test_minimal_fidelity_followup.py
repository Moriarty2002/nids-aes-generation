"""Failure-first original-method and publication-admission regressions."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch
import yaml

from attacks.feature_space.a2pm import _fit_patterns, _transform_patterns

ROOT = Path(__file__).resolve().parents[1]


def test_a2pm_full_interval_magnitude_moves_inward_at_both_bounds():
    specs=[dict(type='interval',features=[0],probability=1.,ratio=.1)]
    before=np.array([[0.],[1.],[.75]])
    out=_transform_patterns(before,specs,_fit_patterns(np.array([[0.],[1.]]),specs),
                             [np.random.default_rng(3)],np.ones_like(before,dtype=bool))
    np.testing.assert_allclose(out[:2,0],[.1,.9],rtol=0,atol=1e-15)
    assert abs(out[2,0]-.75)==pytest.approx(.1)


def test_a2pm_ratio_samples_apply_to_full_interval_with_correct_rng():
    specs=[dict(type='interval',features=[0],probability=1.,ratio=.1,max_ratio=.25)]
    values=np.array([[0.],[1.],[.6],[.1]])
    expected=values.copy(); rng=np.random.default_rng(99)
    for i,value in enumerate(values[:,0]):
        rng.random()  # Author to_apply always draws, even at probability one.
        magnitude=.1+.15*rng.random(); direction=rng.random()
        expected[i,0]=min(value+magnitude,1.) if ((direction>=.5 and value<1.) or (direction<.5 and value<=0.)) else max(value-magnitude,0.)
    actual=_transform_patterns(values,specs,_fit_patterns(np.array([[0.],[1.]]),specs),
                                [np.random.default_rng(99)],np.ones_like(values,dtype=bool))
    np.testing.assert_array_equal(actual,expected)


def test_a2pm_checkpoint_contract_version_distinguishes_operator_revision():
    from attacks.feature_space.a2pm import _FORMAT_VERSION
    assert _FORMAT_VERSION > 2


def test_transformer_variant_separates_feedforward_width():
    import attacks.feature_space.transformer_gan as source_module
    active_src = Path(source_module.__file__).resolve().parents[2]
    settings = yaml.safe_load((active_src / 'configs/attack/transformer_gan.yaml').read_text())
    variant = settings['variant']
    assert '${.feedforward_dim}' in variant
    a = variant.replace('${.feedforward_dim}', '32')
    b = variant.replace('${.feedforward_dim}', '64')
    assert a != b
    assert settings['checkpoint'].endswith('/${attack.variant}/seed{seed}.pt')


def test_report_exposes_explicit_primary_original_filtered_view():
    from scripts.native_recipe_report import _primary_original_attack_view
    arms = {'pgd': {'publication_role':'primary_evasion'},
            'a2pm': {'publication_role':'primary_evasion'},
            'amd_gan': {'publication_role':'distributional_stress'},
            'problem_space_dummy': {'publication_role':'diagnostic'}}
    view = _primary_original_attack_view(arms, ['pgd','a2pm','amd_gan','problem_space_dummy'])
    assert view['included_arm_labels'] == ['pgd', 'a2pm']
    assert view['excluded_arms']['amd_gan'] == 'distributional_stress'
    assert view['excluded_arms']['problem_space_dummy'] == 'diagnostic'
    assert view['ranking_emitted'] is False  # Admission is not a resource-equal ranking.


def test_mirage_and_deepred_raw_adapter_contracts_are_explicit():
    from attacks.problem_space.mirage import MirageProblemSpaceAttack
    from attacks.problem_space.deepred import DeepRed
    mirage_doc = (MirageProblemSpaceAttack.generate_raw.__doc__ or '').lower()
    deepred_doc = (DeepRed.generate_raw.__doc__ or '').lower()
    assert 'mapping-v1' in mirage_doc and 'tcp' in mirage_doc
    assert 'ipv4' in deepred_doc and 'udp' in deepred_doc and 'pcap' in deepred_doc


def test_transformer_checkpoint_refuses_different_feedforward_width(tmp_path):
    from attacks.feature_space.transformer_gan import TransformerGANAttack
    path = tmp_path / 'transformer_seed1.pt'
    trained_meta = {'independent_source': 'synthetic_train_only'}
    torch.save(dict(attack_name='transformer_gan', format_version=1,
                    training_complete=True, artifact_provenance=trained_meta,
                    num_features=6, feature_names=tuple('PL IAT DIR WIN FLG TTL'.split()),
                    model_dim=16, num_heads=2, num_layers=1, noise_dim=2,
                    feedforward_dim=64), path)
    attack = TransformerGANAttack(model_dim=16, num_heads=2, num_layers=1,
                                  noise_dim=2, feedforward_dim=32,
                                  checkpoint=str(path), feature_names=tuple('PL IAT DIR WIN FLG TTL'.split()))
    attack.expected_provenance = trained_meta
    with pytest.raises(ValueError, match='hyperparameters disagree'):
        attack._load_generator(6, torch.device('cpu'), checkpoint_seed=1)


def test_a2pm_revised_checkpoint_rejects_old_operator(tmp_path):
    from attacks.feature_space.a2pm import A2PMAttack
    path = tmp_path / 'old_seed1.pt'
    torch.save({'attack_name':'a2pm', 'format_version':2}, path)
    attack = A2PMAttack(feature_names=('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL'),
                        checkpoint=str(path))
    with pytest.raises(ValueError, match='Unsupported A2PM checkpoint format'):
        attack._load_patterns(1)
