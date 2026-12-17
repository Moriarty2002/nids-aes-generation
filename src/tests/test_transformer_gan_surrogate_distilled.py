"""Defining Transformer-GAN v2 adaptation and fail-closed regression checks."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from attacks.feature_space.transformer_gan import (
    TransformerGANAttack,
    _TransformerDiscriminator,
    _TransformerGenerator,
    _safe_padding_mask,
)
from attacks.budget_mode import contract
from test_learned_feature_method_workflow import native_pair


NAMES = ("PL", "IAT", "DIR", "WIN", "FLG", "TTL")


def test_transformer_global_context_and_all_padded_are_finite():
    torch.manual_seed(3)
    g = _TransformerGenerator(6, 8, 2, 1, 4, 32)
    d = _TransformerDiscriminator(6, 8, 2, 1, 32)
    x = torch.randn(3, 20, 6, dtype=torch.float32)
    z = torch.randn(3, 20, 4, dtype=torch.float32)
    valid = torch.tensor([[True] * 20, [False] * 20, [True] * 5 + [False] * 15])
    assert _safe_padding_mask(valid, (3, 20), x.device).shape == valid.shape
    result = g(x, z, valid)
    assert result.shape == x.shape
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result, x)  # zero-initialized residual head
    assert torch.isfinite(d(result, valid)).all()
    # Global context and the packet head belong to the same differentiable graph.
    with torch.no_grad():
        g.output_projection[-1].weight.fill_(0.01)
    changed = g(x, z, valid)
    assert torch.isfinite(changed).all()
    torch.testing.assert_close(changed[1], x[1])


def test_detector_aligned_bce_and_benign_mse_give_gradients():
    torch.manual_seed(5)
    g = _TransformerGenerator(6, 8, 2, 1, 4, 32)
    d = _TransformerDiscriminator(6, 8, 2, 1, 32)
    with torch.no_grad():
        g.output_projection[-1].weight.fill_(0.05)
    clean = torch.randn(2, 20, 6)
    valid = torch.ones(2, 20, dtype=torch.bool)
    z = torch.randn(2, 20, 4)
    surrogate_p_malicious = torch.tensor([[0.15], [0.85]])
    trained_logits = d(clean, valid)
    expected_d = F.binary_cross_entropy_with_logits(trained_logits, surrogate_p_malicious)
    expected_d.backward()
    assert torch.isfinite(expected_d)
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in d.parameters())
    for p in d.parameters():
        p.grad = None
        p.requires_grad_(False)
    generated = g(clean, z, valid)
    expected_g = F.mse_loss(torch.sigmoid(d(generated, valid)), torch.zeros(2, 1))
    expected_g.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in g.parameters())
    assert all(p.grad is None for p in d.parameters())


def test_generation_freezes_victim_padding_and_nonapplicable(monkeypatch):
    g = _TransformerGenerator(6, 8, 2, 1, 4, 32)
    with torch.no_grad():
        g.output_projection[-1].bias.fill_(0.2)
    attack = TransformerGANAttack(
        feature_names=NAMES, immutable_features=("DIR", "FLG"),
        model_dim=8, num_heads=2, num_layers=1, noise_dim=4,
        feedforward_dim=32, physical_finalizer="lattice",
    )
    attack._checkpoint_normalization = (np.zeros(6), np.ones(6))
    monkeypatch.setattr(attack, "_load_generator", lambda *a, **k: g)
    x = np.zeros((2, 20, 6), dtype=np.float32)
    x[..., 0] = 100.0
    x[..., 3] = 256.0
    x[..., 4] = 2.0
    x[..., 5] = 64.0
    x[0, 1, 2] = 1.0  # remote party direction must stay unchanged
    occupied = np.zeros((2, 20), dtype=np.bool_)
    occupied[0, :3] = True
    occupied[1, :2] = True
    applicable = np.broadcast_to(occupied[..., None], x.shape).copy()
    applicable[1, :, 3] = False  # Non-TCP window not editable
    # Call the method body before the independent physical finalizer, which is
    # separately responsible for float64 restoration and canonical encoding.
    result = TransformerGANAttack.generate.__wrapped__(
        attack, x, np.array([3, 4]), valid_mask=occupied,
        _source_applicable=applicable,
        normalization_mean=np.zeros(6), normalization_std=np.ones(6), seed=12,
    )
    adv = result.adversarial.detach().numpy()
    np.testing.assert_array_equal(adv[~occupied], x[~occupied])
    np.testing.assert_array_equal(adv[..., 2], x[..., 2])
    np.testing.assert_array_equal(adv[..., 4], x[..., 4])
    np.testing.assert_array_equal(adv[0, 1], x[0, 1])
    np.testing.assert_array_equal(adv[1, :, 3], x[1, :, 3])
    assert not np.array_equal(adv[0, 0, 0], x[0, 0, 0])
    assert np.array_equal(result.queries, np.zeros(2, dtype=np.int64))
    benign = TransformerGANAttack.generate.__wrapped__(
        attack, x, np.array([3, 0]), valid_mask=occupied,
        _source_applicable=applicable,
        normalization_mean=np.zeros(6), normalization_std=np.ones(6), seed=12,
    )
    np.testing.assert_array_equal(benign.adversarial.detach().numpy()[1], x[1])


def test_normalization_mismatch_fails_closed(monkeypatch):
    attack = TransformerGANAttack(
        feature_names=NAMES, model_dim=8, num_heads=2, num_layers=1,
        noise_dim=4, feedforward_dim=32,
    )
    attack._checkpoint_normalization = (np.zeros(6), np.ones(6))
    monkeypatch.setattr(attack, "_load_generator", lambda *a, **k: _TransformerGenerator(6, 8, 2, 1, 4, 32))
    with pytest.raises(Exception, match="normalizers differ"):
        TransformerGANAttack.generate.__wrapped__(
            attack, np.zeros((1, 20, 6), np.float32), np.array([1]),
            valid_mask=np.ones((1, 20), bool),
            _source_applicable=np.ones((1, 20, 6), bool),
            normalization_mean=np.ones(6), normalization_std=np.ones(6),
        )


def test_native_capability_is_not_a_fictitious_hard_lp_radius():
    receipt = contract("transformer_gan", "native")
    assert receipt["support_status"] == "natively_no_hard_norm"
    assert "native" in receipt["budget_mode_effective"]


def test_registered_train_surrogate_only_with_mock_authoritative_view(
    native_pair, monkeypatch,
):
    """Synthetic TRAIN-only workflow test; live source parity requires real PCAP."""
    from data.ciciomt2024 import SequenceParquetDataset
    import attacks.feature_space.transformer_gan as method
    from test_learned_feature_method_workflow import native_attack
    from workflow.train import train_attack_seed
    from runtime.experiment import ExperimentStore

    cfg, directory = native_pair
    attack = native_attack(cfg, "transformer_gan")
    attack["loss_config"] = {
        "detector_loss": "bce", "generator_loss": "mse",
        "reconstruction_weight": 0.1,
    }
    attack["max_train_flows"] = 24
    old_variant = attack["variant"]
    attack["variant"] = "synthetic_distilled_v2"
    attack["checkpoint"] = attack["checkpoint"].replace(old_variant, attack["variant"])
    cfg["attack"] = attack
    cfg["output_dir"] = str(directory / "transformer_v2_fit")

    old_init = SequenceParquetDataset.__init__

    class SyntheticSourceView:
        def select(self, indices):
            return self

        def bind_reference(self, physical, occupied, sample_ids):
            assert physical.dtype == np.float64
            assert occupied.dtype == np.bool_
            assert len(physical) == len(sample_ids)
            return (physical, occupied)

    import functools

    @functools.wraps(old_init)
    def with_test_authority(self, *args, **kwargs):
        old_init(self, *args, **kwargs)
        self.raw_traffic = SyntheticSourceView()

    monkeypatch.setattr(SequenceParquetDataset, "__init__", with_test_authority)
    monkeypatch.setattr(
        method, "verified_applicability",
        lambda bound, physical, occupied, ids: np.broadcast_to(
            occupied[..., None], (len(physical), 20, 6)
        ).copy(),
    )
    fitted = train_attack_seed(config=cfg, seed=13, gpu="cpu")
    assert fitted["completed_epochs"] == 1
    assert fitted["surrogate_training_inference_records"] > 0
    assert fitted["surrogate_training_gradient_records"] == 0
    assert fitted["target_generation_queries"] == 0
    store = ExperimentStore(cfg["experiment_dir"], dataset="ciciomt2024")
    path = store.generator_path("transformer_gan", attack["variant"], 13)
    store.require("generator", path, seed=13, configuration=cfg["attack"])
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["format_version"] == 2
    assert payload["training_complete"] is True
    assert payload["artifact_provenance"]["source_role"] == "surrogate_model"
    assert len(payload["training_sample_ids"]) <= 24
    assert payload["surrogate_training_inference_records"] == int(
        fitted["surrogate_training_inference_records"]
    )


def test_missing_source_applicability_fails_closed(monkeypatch):
    attack = TransformerGANAttack(feature_names=NAMES, model_dim=8, num_heads=2,
                                  num_layers=1, noise_dim=4, feedforward_dim=32)
    attack._checkpoint_normalization = (np.zeros(6), np.ones(6))
    monkeypatch.setattr(attack, "_load_generator", lambda *a, **k:
                        _TransformerGenerator(6, 8, 2, 1, 4, 32))
    with pytest.raises(Exception, match="Authoritative per-packet applicability"):
        TransformerGANAttack.generate.__wrapped__(
            attack, np.zeros((1, 20, 6), np.float32), np.array([1]),
            valid_mask=np.ones((1, 20), bool),
            normalization_mean=np.zeros(6), normalization_std=np.ones(6),
        )


def test_only_transformer_workstream_is_released():
    from ciciomt_evidence.barrier import require_action_release
    from core.exceptions import ConfigurationError
    for action in ("train_attack", "evaluate_attack"):
        require_action_release("ciciomt2024", action, NAMES, attack_name="transformer_gan")
        with pytest.raises(ConfigurationError, match="DEFERRED"):
            require_action_release("ciciomt2024", action, NAMES, attack_name="amd_gan")
