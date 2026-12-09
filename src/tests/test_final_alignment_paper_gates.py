"""Source-equation and publication-admission regressions for the final alignment."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from scripts.native_recipe_report import _primary_original_attack_view
from defenses.multilayer_mahalanobis import LeeMultilayerMahalanobis
import attacks.feature_space.tdtce as tdtce_module


ROOT = Path(tdtce_module.__file__).resolve().parents[2]


def test_transformer_gan_is_explicitly_custom_placeholder_and_not_admitted():
    with (ROOT / 'attacks/PRIMARY_METHOD_FIDELITY.csv').open(newline='') as fd:
        rows = {r['method']: r for r in csv.DictReader(fd)}
    assert rows['transformer_gan']['source_fidelity_status'] == 'custom_placeholder'
    fake = {
        'paper_pgd': {'publication_role': 'primary_evasion', 'source_fidelity_status': 'source_supported_nids_adaptation'},
        'custom': {'publication_role': rows['transformer_gan']['publication_role'],
                   'source_fidelity_status': rows['transformer_gan']['source_fidelity_status']},
        'original_dummy': {'publication_role': rows['problem_space_dummy']['publication_role'],
                           'source_fidelity_status': rows['problem_space_dummy']['source_fidelity_status']},
    }
    view = _primary_original_attack_view(fake, list(fake))
    assert view['included_arm_labels'] == ['paper_pgd']
    assert set(view['excluded_arms']) == {'custom', 'original_dummy'}
    assert not view['ranking_emitted']


def test_tdtce_named_research_architecture_has_paper_table1_depth_and_patch():
    cfg = yaml.safe_load((ROOT / 'configs/attack/tdtce.yaml').read_text())
    assert cfg['num_blocks'] == 6 and cfg['patch_size'] == 4  # AdaLN-G I, paper Table 1
    variant = cfg['variant']
    for field in ('num_blocks','patch_size','timesteps','latent_dim','weight_kl','weight_adv'):
        assert '${.' + field + '}' in variant
    assert 'source_recipe_status' in cfg
    assert cfg['source_recipe_status'] == 'paper_table1_GI_packet_adaptation'


def test_paper_nidsgan_800_epoch_research_recipe_not_native_30():
    cfg = yaml.safe_load((ROOT / 'configs/attack/nids_gan.yaml').read_text())
    assert cfg['params']['epochs'] == 800  # paper Table 3; not a claim of CICIoMT optimum
    from attacks.feature_space.nids_gan import NIDSGANAttack
    assert NIDSGANAttack().epochs == 800
    assert '${.params.epochs}' in cfg['variant']


def test_lee_score_batch_size_is_an_actual_bounded_execution_parameter():
    detector = LeeMultilayerMahalanobis(score_batch_size=2)
    detector.calibration_coef_ = np.array([1., -1.], dtype=np.float64)
    detector.calibration_intercept_ = 0.7
    seen = []
    def fake_scores(x, wrapper, valid_mask=None, *, score_perturbation_mask=None):
        seen.append(len(x))
        return np.tile(np.array([0.5, -1.]), (len(x), 1))
    detector.raw_layer_scores = fake_scores
    scores = detector.score(np.zeros((5, 3),dtype=np.float32), wrapper=None)
    assert seen == [2,2,1]
    assert scores.shape == (5,) and np.isfinite(scores).all()


def test_tdtce_ddpm_forward_and_reverse_paper_eq1_eq2():
    from attacks.feature_space.tdtce import ddpm_forward_noising, ddpm_reverse_step
    z0 = torch.tensor([[[0.2], [0.4]]])
    noise = torch.tensor([[[0.7], [-0.8]]])
    ab = torch.tensor(.81)
    zt = ddpm_forward_noising(z0, noise, ab)
    assert torch.allclose(zt, .9*z0 + torch.sqrt(1-ab)*noise, atol=1e-7)
    alpha, beta, alpha_bar = torch.tensor(.9),torch.tensor(.1),torch.tensor(.81)
    estimated = ddpm_reverse_step(zt,noise,alpha=alpha,beta=beta,alpha_bar=alpha_bar,
                                  posterior_sigma=torch.tensor(0.), posterior_noise=None)
    oracle = (zt - beta / torch.sqrt(1-alpha_bar)*noise)/torch.sqrt(alpha)
    assert torch.allclose(estimated, oracle, atol=1e-7)
    with pytest.raises(ValueError):
        ddpm_reverse_step(zt,noise,alpha=alpha,beta=beta,alpha_bar=alpha_bar,
                          posterior_sigma=torch.tensor(.2), posterior_noise=None)


def test_amd_gan_author_table2_class_regimes_match_actual_code():
    from attacks.feature_space.amd_gan import AMDGANFeatureAttack
    attack = AMDGANFeatureAttack(continuous_idx=(1,), categorical_idx=(0,2,3,4,5),
        feature_names=('PL','IAT','DIR','WIN','FLG','TTL'))
    large, small, nano = attack._regimes
    assert [(r.batch_size,r.gp_weight,r.noise_sigma,r.oversample,r.critic_steps,
             r.learning_rate,r.training_steps) for r in (large,small,nano)] == [
         (128,10.,0.,1,5,1e-4,15000),
         (32,15.,.02,10,3,5e-5,25000),
         (16,20.,.03,20,2,2e-5,30000)]


def test_tdtce_table1_packet_patches_preserve_masked_prefix_and_valid_outputs():
    """Only observed packet tokens contribute to source-defined temporal patches."""
    from attacks.feature_space.tdtce import TDiTBackbone
    torch.manual_seed(17)
    module = TDiTBackbone(latent_dim=3, hidden_dim=12, num_blocks=6,
                          num_classes=2, timesteps=5, patch_size=4,
                          num_heads=2, attention_window=4)
    module.eval()
    tokens = torch.randn(2, 20, 3)
    occupancy = torch.zeros((2, 20), dtype=torch.bool)
    occupancy[0, :1] = True
    occupancy[1, :13] = True
    t = torch.tensor([2, 3])
    y = torch.tensor([1, 1])
    with torch.no_grad():
        before = module(tokens, t, y, valid_mask=occupancy)
        changed = tokens.clone()
        changed[~occupancy] = 1e5
        after = module(changed, t, y, valid_mask=occupancy)
    assert torch.allclose(before, after, rtol=0, atol=0)
    assert torch.equal(before[~occupancy], torch.zeros_like(before[~occupancy]))
    assert before[occupancy].isfinite().all()


def test_tdtce_pre_versioned_generator_checkpoint_cannot_load(tmp_path):
    """Old latent diffusion checkpoints must not be reinterpreted as Table-1 GI."""
    from attacks.feature_space.tdtce import TDTCEAttack
    checkpoint = tmp_path / 'old_tdtce.pt'
    torch.save({'attack_name': 'tdtce', 'format_version': 1}, checkpoint)
    attack = TDTCEAttack(checkpoint=str(checkpoint))
    with pytest.raises(ValueError, match='predates the versioned GI'):
        attack._load_generator(torch.device('cpu'), seed=1)


def test_amd_gan_table2_regime_creates_new_registered_generator_identity():
    """Earlier specialists cannot silently masquerade as the v7 densified source recipe."""
    from attacks.feature_space.amd_gan import AMDGANFeatureAttack
    cfg = yaml.safe_load((ROOT / 'configs/attack/amd_gan.yaml').read_text())
    assert 'table2_v7' in cfg['variant']
    source = (ROOT / 'attacks/feature_space/amd_gan.py').read_text()
    assert '"format_version": 7' in source
    assert 'payload.get("format_version") != 7' in source
    attack = AMDGANFeatureAttack(continuous_idx=(1,), categorical_idx=(0,2,3,4,5),
        feature_names=('PL','IAT','DIR','WIN','FLG','TTL'))
    assert attack._regimes[0].noise_sigma == 0.
