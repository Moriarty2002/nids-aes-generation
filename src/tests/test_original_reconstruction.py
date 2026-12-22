"""Source-method reconstruction admissions and oracle isolation (small synthetic cases)."""
from __future__ import annotations

import numpy as np
import pytest

from core.registry import ATTACKS, discover_all
from core.dual_representation import encode_normalized32
from fixtures.ciciomt2024.numerical_source import tcp_applicability, tcp_source_view

NAMES = ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')
PAD = np.array([0., 0., -1., -1., -1., 0.], dtype=np.float64)
REAL = np.array([200., 1e-210, 0., 4000., 2., 64.], dtype=np.float64)


def _traffic(batch=1):
    a = np.tile(PAD, (batch, 20, 1))
    a[:, :2] = REAL
    a[:, 1, 0] = 120.
    valid = np.zeros((batch, 20), dtype=bool)
    valid[:, :2] = True
    return a, valid


def test_pointwise_registered_under_accurate_method_name():
    discover_all()
    assert 'nids_constrained_pointwise' in ATTACKS.names()


def test_pointwise_cannot_refine_without_surrogate_success():
    from attacks.feature_space.nids_constrained_pointwise import NIDSConstrainedPointwiseAttack
    class NeverSucceeds:
        def __init__(self): self.calls = 0
        def predict(self, x):
            self.calls += len(x)
            return np.ones(len(x), dtype=int)
    source, valid = _traffic()
    oracle = NeverSucceeds()
    attack = NIDSConstrainedPointwiseAttack(feature_names=NAMES, immutable_features=('DIR','FLG'),
        epsilon=0.2, init_queries=4, max_queries=12, target_label=0)
    attack.bind_model(oracle)
    result = attack.generate(source, np.ones(1, dtype=int), seed=12,
        _source_applicable=tcp_applicability(valid), valid_mask=valid, normalization_mean=np.zeros(6,dtype=np.float32),
        normalization_std=np.ones(6,dtype=np.float32), _clean_authoritative_physical=source)
    assert result.queries.tolist() == [oracle.calls]
    assert not result.successful().any()
    assert not result.metadata['pointwise_refinement_attempted']
    assert np.array_equal(result.authoritative_physical.view('u8'), source.view('u8'))


def test_pointwise_preserves_float64_masks_and_calls_only_surrogate():
    from attacks.feature_space.nids_constrained_pointwise import NIDSConstrainedPointwiseAttack
    class AlwaysBenign:
        def __init__(self): self.calls=0
        def predict(self,x):
            self.calls += len(x)
            return np.zeros(len(x),dtype=int)
    source, valid = _traffic()
    oracle = AlwaysBenign()
    attack = NIDSConstrainedPointwiseAttack(feature_names=NAMES, immutable_features=('DIR','FLG'),
        epsilon=0.2, init_queries=2, max_queries=10, target_label=0)
    attack.bind_model(oracle)
    result = attack.generate(source, np.ones(1,dtype=int), seed=8,
        _source_applicable=tcp_applicability(valid), valid_mask=valid, normalization_mean=np.zeros(6,dtype=np.float32),
        normalization_std=np.ones(6,dtype=np.float32), _clean_authoritative_physical=source)
    assert result.queries.tolist() == [oracle.calls]
    assert np.array_equal(result.authoritative_physical.view('u8'), source.view('u8'))
    assert np.array_equal(result.adversarial.view('u4'), encode_normalized32(source,NAMES,np.zeros(6),np.ones(6)).view('u4'))


def test_a2pm_patience_zero_disables_early_stopping():
    from attacks.feature_space.a2pm import A2PMAttack
    attack = A2PMAttack(feature_names=NAMES, patience=0, max_iterations=3)
    assert attack.patience == 0


def test_pointwise_successful_random_init_must_precede_refinement_and_preserve_l0():
    from attacks.feature_space.nids_constrained_pointwise import NIDSConstrainedPointwiseAttack
    source, valid = _traffic()
    reference_encoding = encode_normalized32(source, NAMES, np.zeros(6), np.ones(6)*100.)
    class DecisionSurrogate:
        def __init__(self): self.calls=0
        def predict(self, x):
            self.calls += len(x)
            # One changed packet length is enough: malice->benign on surrogate.
            return np.asarray([0 if np.any(row.reshape(20,6)[:,0] != reference_encoding[0,: ,0]) else 1
                               for row in x],dtype=np.int64)
    oracle = DecisionSurrogate()
    attack = NIDSConstrainedPointwiseAttack(feature_names=NAMES, immutable_features=('DIR','FLG'),
        epsilon=.4, init_queries=18, max_queries=64, binary_steps=5, target_label=0)
    attack.bind_model(oracle)
    result = attack.generate(source, np.ones(1,dtype=int), seed=10,
        _source_applicable=tcp_applicability(valid), valid_mask=valid, normalization_mean=np.zeros(6,dtype=np.float32),
        normalization_std=np.ones(6,dtype=np.float32)*100., _clean_authoritative_physical=source)
    assert result.queries[0] == oracle.calls <= attack.max_queries
    assert result.successful().tolist() == [True]
    assert result.metadata['pointwise_refinement_attempted']
    altered = result.authoritative_physical.view('u8') != source.view('u8')
    assert not np.any(altered[:,2:])
    assert not np.any(altered[:,:,2]) and not np.any(altered[:,:,4])
    assert np.array_equal(result.authoritative_physical[:,:,1].view('u8'), source[:,:,1].view('u8'))
    assert np.count_nonzero(altered) <= 2


def test_pointwise_full_evaluator_isolation_and_feasible_asr_denominator():
    from attacks.feature_space.nids_constrained_pointwise import NIDSConstrainedPointwiseAttack
    from evaluator.engine import EvaluationEngine
    from core.normalization import FeatureNormalization
    from constraints.gatekeeper import UniversalConstraintGatekeeper

    source, valid = _traffic(2)
    class Target:
        def __init__(self): self.calls=[]
        def predict(self, x):
            self.calls.append(len(x))
            return np.ones(len(x),dtype=int)
    class IndependentSurrogate:
        def __init__(self): self.calls=[]
        def predict(self, x):
            self.calls.append(len(x))
            return np.zeros(len(x),dtype=int) if len(self.calls)>1 else np.ones(len(x),dtype=int)
    target, surrogate = Target(), IndependentSurrogate()
    attack = NIDSConstrainedPointwiseAttack(feature_names=NAMES, immutable_features=('DIR','FLG'),
        epsilon=.4, init_queries=8, max_queries=18, binary_steps=2, target_label=0)
    norm = FeatureNormalization(np.zeros(6,dtype=np.float32),np.ones(6,dtype=np.float32)*100.,NAMES)
    report = EvaluationEngine(target, attack, UniversalConstraintGatekeeper(strict=True,
        normalization_mean=np.zeros(6,dtype=np.float32), normalization_std=np.ones(6,dtype=np.float32)*100.),
        attack_model=surrogate, target_normalization=norm, attack_normalization=norm,
        strict_constraints=True,batch_size=2).run(norm.normalize(source),
           np.ones(2,dtype=np.int64),feature_names=NAMES,clean_physical=source,
           source_view=tcp_source_view(source, valid), valid_mask=valid)
    # Only the independent evaluator can access target, never generation.
    assert sum(target.calls) == 2 + int(report.scored_mask.sum())
    assert sum(surrogate.calls) == report.metrics['surrogate_generation_inference_records']
    assert report.metrics['attack_eligible_sample_count'] == 2
    assert report.metrics['asr'] == 0.0
    assert np.all(report.scored_mask <= report.accepted_mask)
