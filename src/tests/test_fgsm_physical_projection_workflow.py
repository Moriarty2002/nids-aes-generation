"""Canonical FGSM registered synthetic lifecycle and independent admission."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.dual_representation import encode_normalized32
from evaluator.engine import EvaluationEngine
from core.normalization import FeatureNormalization
from models.wrapper import PyTorchModelWrapper
from test_fgsm_physical_projection import NAMES, POLICY, RANGES, attack, fixture
from test_post_audit import trained_active_pair


class _Head(nn.Module):
    def __init__(self, coefficient):
        super().__init__()
        self.coefficient = nn.Parameter(torch.tensor(coefficient))

    def forward(self, x, valid_mask=None):
        score = x.reshape(len(x), 20, 6)[:, 0, 0] * self.coefficient - 1.
        return torch.stack((score, -score), dim=1)


class _FlatHead(_Head):
    def forward(self, x):
        return super().forward(x)


@pytest.mark.parametrize('target_flat', [False, True])
@pytest.mark.parametrize('source_flat', [False, True])
@pytest.mark.parametrize('per_position', [False, True])
def test_engine_layout_normalizer_costs_and_denominator(target_flat, source_flat, per_position):
    clean, mask, names, mean, std = fixture(4, target_flat, per_position=per_position)
    clean.reshape(4, 20, 6)[2, 0, 3] = -1.  # Invalid source remains an attempted row.
    target_std = std * np.float32(2.)
    target_mean = mean + np.float32(.25)
    encoded = encode_normalized32(clean, names, target_mean, target_std)
    target = PyTorchModelWrapper((_FlatHead if target_flat else _Head)(.02))
    source = PyTorchModelWrapper((_FlatHead if source_flat else _Head)(.01))
    sink = np.empty_like(clean)
    engine = EvaluationEngine(target, attack(target_label=0),
        UniversalConstraintGatekeeper(normalization_mean=target_mean, normalization_std=target_std),
        attack_model=source, attack_normalization=FeatureNormalization(mean, std, names),
        target_normalization=FeatureNormalization(target_mean, target_std, names),
        surrogate_input_shape=(120,) if source_flat else (20, 6), batch_size=2,
        class_labels=[0, 1], strict_constraints=True, target_label=0)
    out = engine.run(encoded, np.ones(4, np.int64), feature_names=names, clean_physical=clean,
                     valid_mask=mask, authoritative_physical_output=sink,
                     attack_input_is_target_normalized=True)
    assert out.metrics['surrogate_generation_gradient_forward_records'] == 4
    assert out.metrics['surrogate_generation_inference_records'] == 4
    assert out.metrics['attack_eligible_sample_count'] == 4
    assert out.attack_result.queries.tolist() == [0]*4
    assert out.metrics['asr'] == 0.
    receipt = out.attack_result.metadata['physical_projection']
    assert sum(receipt['counts'].values()) == 4
    assert len(receipt['reasons']) == len(receipt['effective_mask']) == 4
    assert receipt['counts'] == dict(invalid_source=1, physical_noop=1, source_encoded_noop=0, source_effective=2)
    assert receipt['independent_gate_rejected_count'] == 1
    assert out.accepted_mask.tolist() == [True, True, False, True]
    np.testing.assert_array_equal(out.attack_result.adversarial,
        encode_normalized32(sink, names, target_mean, target_std))


def test_shipped_hydra_profile_and_factory_validation():
    from hydra import compose, initialize_config_dir
    from hydra.errors import MissingConfigException
    from omegaconf import OmegaConf
    from core.registry import discover_all
    from runtime.factory import _instantiate_attack
    discover_all()
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(version_base='1.3', config_dir=str(root/'configs')):
        cfg = compose(config_name='config', overrides=['attack=fgsm'])
        resolved = {'attack': OmegaConf.to_container(cfg.attack, resolve=True)}
        with pytest.raises(MissingConfigException, match='fgsm_hard_linf_budget_aware'):
            compose(config_name='config', overrides=['attack=fgsm_hard_linf_budget_aware'])
    cls, params = _instantiate_attack(resolved, NAMES)
    a = cls(**params)
    assert a.attack_name == 'fgsm' and a.epsilon == .01
    from attacks.budget_mode import finalizer_receipt
    assert finalizer_receipt(a) == dict(requested='auto', effective='hard_linf_budget_aware', version=POLICY)
    assert resolved['attack']['variant'] == 'eps0.01_auto'
    clean, mask, names, mean, std = fixture()
    for changed in [dict(physical_finalizer='invalid'), dict(physical_projection_policy='unknown'),
                    dict(physical_projection_policy='legacy_round_v1'), dict(physical_finalizer='unknown')]:
        bad = copy.deepcopy(resolved); bad['attack'].update(changed)
        with pytest.raises((ValueError, TypeError, RuntimeError)):
            typ, args = _instantiate_attack(bad, NAMES)
            typ(**args).generate(encode_normalized32(clean, names, mean, std), np.ones(1, np.int64),
                valid_mask=mask, normalization_mean=mean, normalization_std=std,
                _clean_authoritative_physical=clean)


def test_registered_canonical_lifecycle_reload_and_nonzero_admission(trained_active_pair, monkeypatch):
    from workflow.evaluate import evaluate_attack_seed
    from attacks.feature_space.fgsm import FGSMAttack
    from core.provenance import _file_sha256
    import workflow.evaluate as workflow
    cfg, _, directory = trained_active_pair
    cfg = copy.deepcopy(cfg)
    cfg['dataset'].update(immutable_features=['DIR', 'FLG'], clip_ranges=RANGES)
    cfg['evaluation']['batch_size'] = 3  # Ensure metadata covers multiple batches.
    captured = []
    normalization_calls = []
    normalization = workflow._normalization_from_checkpoint
    def observed_normalization(*args, **kwargs):
        normalization_calls.append((kwargs['role'], kwargs['require_unfloored_positive_std']))
        return normalization(*args, **kwargs)
    monkeypatch.setattr(workflow, '_normalization_from_checkpoint', observed_normalization)
    original = FGSMAttack.generate
    def observed(self, x, y, **kwargs):
        out = original(self, x, y, **kwargs)
        clean = kwargs['_clean_authoritative_physical']
        gate = UniversalConstraintGatekeeper(normalization_mean=kwargs['normalization_mean'],
            normalization_std=kwargs['normalization_std']).validate(out.adversarial, NAMES,
            authoritative_physical=out.authoritative_physical, original_physical=clean,
            valid_mask=kwargs['valid_mask'], attack_budget=self.final_budget_contract(),
            budget_normalization_mean=kwargs['normalization_mean'], budget_normalization_std=kwargs['normalization_std'])
        physical = out.authoritative_physical
        if isinstance(physical, torch.Tensor): physical = physical.detach().cpu().numpy()
        captured.append((out.metadata['physical_finalizer']['version'], gate.accepted.copy(),
            np.any(physical != clean, axis=1), out.metadata.get('physical_projection')))
        return out
    monkeypatch.setattr(FGSMAttack, 'generate', observed)
    # Omit the optional identity marker: canonical execution follows the method.
    cfg['attack'] = dict(name='fgsm', variant=POLICY, epsilon=.01, target_label=0,
        immutable_features=['DIR', 'FLG'], clip_ranges=RANGES, physical_finalizer='auto')
    cfg['output_dir'] = str(directory/POLICY)
    checkpoints = list((directory/'experiment'/'checkpoints').rglob('nids.pt'))
    before = {str(path): _file_sha256(path) for path in checkpoints}
    result = evaluate_attack_seed(config=cfg, seed=4, gpu='cpu')
    report = json.loads((directory/POLICY/'per_seed/evaluate_seed_4.json').read_text())
    assert result['full_test_sample_count'] == 8
    assert result['surrogate_generation_gradient_forward_records'] == 8
    assert result['surrogate_generation_inference_records'] == 8
    receipt = report['physical_projection']
    assert sum(receipt['counts'].values()) == 8
    assert receipt['counts']['source_effective'] > 0
    assert any(np.any(admitted & changed) for policy, admitted, changed, _ in captured if policy == POLICY)
    # Re-evaluate the same immutable checkpoints; no fitting or migration.
    cfg['output_dir'] = str(directory/'reload')
    repeated = evaluate_attack_seed(config=cfg, seed=4, gpu='cpu')
    again = json.loads((directory/'reload/per_seed/evaluate_seed_4.json').read_text())
    assert again['physical_projection'] == receipt
    assert repeated['asr'] == result['asr']
    assert again['protocol']['manifest_sha256'] == report['protocol']['manifest_sha256']
    assert before == {str(path): _file_sha256(path) for path in checkpoints}
    assert normalization_calls == [('target model', True), ('surrogate model', True)] * 2
