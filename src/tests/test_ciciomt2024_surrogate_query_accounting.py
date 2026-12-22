"""Surrogate inference attribution and checkpoint configuration contracts."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import yaml

import numpy as np
import pytest

from attacks.base import FeatureSpaceAttack
from attacks.feature_space.jsma import JSMAAttack
from attacks.result import AttackResult
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.dual_representation import encode_normalized32
from core.normalization import FeatureNormalization
from core.query_meter import ModelQueryMeter
from evaluator.engine import EvaluationEngine
from models.wrapper import PyTorchModelWrapper
from test_packet_optimization_fidelity import NAMES, PacketLogits, packets, raw, small_attack

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('name', ['pgd', 'fgsm', 'bim', 'cw', 'deepfool', 'jsma'])
def test_gradient_attack_inference_attribution_matches_independent_meter(name):
    physical, valid = packets([1, 2, 3])
    mean, std = np.zeros(6, dtype=np.float32), np.ones(6, dtype=np.float32)
    normalized = encode_normalized32(physical, NAMES, mean, std)
    wrapper = PyTorchModelWrapper(PacketLogits(3))
    attack = small_attack(name).bind_model(wrapper)
    with wrapper.attack_mask_context(valid), ModelQueryMeter(wrapper) as meter:
        result = raw(attack, normalized, np.ones(3, dtype=np.int64), valid_mask=valid,
                     normalization_mean=mean, normalization_std=std, seed=7)
    assert result.queries is not None
    assert np.asarray(result.queries).shape == (3,)
    assert int(np.asarray(result.queries).sum()) == meter.counts.inference_records
    assert meter.counts.gradient_forward_records > 0
    if name == 'pgd':
        np.testing.assert_array_equal(result.queries, [2, 1, 1])
    elif name == 'cw':
        np.testing.assert_array_equal(result.queries, [2, 2, 2])
    elif name == 'jsma':
        np.testing.assert_array_equal(result.queries, [2, 2, 2])
    else:
        np.testing.assert_array_equal(result.queries, [1, 1, 1])


def test_jsma_zero_budget_still_attributes_its_clean_validation_forward():
    physical, valid = packets([1, 2])
    wrapper = PyTorchModelWrapper(PacketLogits(3))
    attack = JSMAAttack(feature_names=NAMES, max_perturbed_features=0,
                        target_label=0).bind_model(wrapper)
    with wrapper.attack_mask_context(valid), ModelQueryMeter(wrapper) as meter:
        result = raw(attack, np.asarray(physical, dtype=np.float32),
                     np.ones(2, dtype=np.int64), valid_mask=valid,
                     normalization_mean=np.zeros(6), normalization_std=np.ones(6))
    np.testing.assert_array_equal(result.queries, [1, 1])
    assert meter.counts.inference_records == 2
    assert meter.counts.gradient_forward_records == 0


class _Oracle:
    def predict(self, x, valid_mask=None):
        return np.ones(len(x), dtype=np.int64)


class _ClaimingProbe(FeatureSpaceAttack):
    attack_name = 'synthetic_claiming_probe'
    def generate(self, x, y, **kwargs):
        self.model.predict(x)
        claims = 1 if kwargs.get('honest_claim') else 0
        return AttackResult(adversarial=np.asarray(x, dtype=np.float32).copy(),
                            queries=np.full(len(x), claims, dtype=np.int64))


@pytest.mark.parametrize('honest', [False, True])
def test_evaluator_checks_any_claimed_per_record_inference_count(honest, monkeypatch):
    import evaluator.engine as engine_module
    # This unit isolates query-meter validation. Registered source binding
    # remains separately tested by the existing source-authority suite.
    monkeypatch.setattr(engine_module, '_require_bound_ciciomt_source', lambda *_a, **_k: None)
    monkeypatch.setattr(engine_module, 'verified_applicability', lambda *_a, **_k: np.broadcast_to(packets([1,1])[1][:,:,None], (2,20,6)).copy())
    monkeypatch.setattr(engine_module, 'verified_feature_preflight_chunk',
                        lambda *_a, **_k: ((f'{1:064x}', f'{2:064x}'),
                                            np.broadcast_to(packets([1,1])[1][:,:,None], (2,20,6)).copy(),
                                            np.ones(2, dtype=np.bool_)))
    class _Bound:
        def __getitem__(self, selection):
            rows = [SimpleNamespace(sample_id=f'{i + 1:064x}') for i in range(2)]
            return rows[selection]
    bound = _Bound()
    physical, valid = packets([1, 1])
    normalizer = FeatureNormalization(np.zeros(6, dtype=np.float32),
                                      np.ones(6, dtype=np.float32), NAMES)
    evaluator = EvaluationEngine(
        _Oracle(), _ClaimingProbe(feature_names=NAMES),
        UniversalConstraintGatekeeper(strict=True),
        attack_model=_Oracle(), attack_normalization=normalizer,
        target_normalization=normalizer, batch_size=2, strict_constraints=True)
    run = lambda: evaluator.run(
        encode_normalized32(physical, NAMES, normalizer.mean, normalizer.std),
        np.ones(2, dtype=np.int64), feature_names=NAMES,
        clean_physical=physical, valid_mask=valid, source_view=bound,
        attack_kwargs={'honest_claim': honest})
    if honest:
        result = run()
        assert result.metrics['surrogate_generation_inference_records'] == 2
        assert result.metrics['all_attempts_plugin_reported_inference_records'] == 2
    else:
        with pytest.raises(ValueError, match='query telemetry contradicts'):
            run()


def test_random_forest_alias_uses_canonical_registered_checkpoint_template():
    canonical = yaml.safe_load((ROOT / 'src/configs/model/random_forest.yaml').read_text())
    alias = yaml.safe_load((ROOT / 'src/configs/model/rf.yaml').read_text())
    assert alias['name'] == canonical['name'] == 'random_forest'
    assert alias['checkpoint'] == canonical['checkpoint']
    assert alias['checkpoint'] is not None
