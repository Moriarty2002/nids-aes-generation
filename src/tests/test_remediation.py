"""Scientific-contract regression tests for the post-refactor NIDS pipeline."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from attacks.base import AttackResult, FeatureSpaceAttack
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.dual_representation import encode_normalized32
from core.exceptions import ConfigurationError
from attacks.provenance import authorized_attack_training_indices
from core.provenance import (
    create_split_manifest,
    dataset_identity,
    load_split_manifest,
    manifest_hash,
    save_split_manifest,
    split_indices,
)
from core.registry import ATTACKS, discover_all
from data.ciciot_dataset import CICFlowDataset
from evaluator.engine import EvaluationEngine
from workflow.train import train_nids_seed
from workflow.evaluate import evaluate_attack_seed


class IdentityFeature(FeatureSpaceAttack):
    attack_name = 'test_identity_physical_contract'
    def generate(self, x, y, **kwargs):
        self.received_shape = tuple(x.shape)
        return AttackResult(
            adversarial=np.array(x, copy=True),
            feature_names=tuple(self.feature_names),
            queries=np.zeros(len(y), dtype=np.int64),
        )


class PhysicalInvalidAttack(FeatureSpaceAttack):
    operates_on_physical_features = True
    attack_name = 'test_physical_invalid_contract'
    def generate(self, x, y, **kwargs):
        assert x.dtype == np.float64
        adv = np.array(x, copy=True)
        adv.reshape(len(x), -1, len(self.feature_names))[0, 0, 1] = -1.0
        return AttackResult(adversarial=adv, feature_names=self.feature_names)


class Target:
    device = 'cpu'
    def __init__(self):
        self.calls = []
    def extract_features(self, x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32)
    def predict(self, x):
        values = np.asarray(x)
        assert values.dtype == np.float32
        self.calls.append(len(values))
        if len(self.calls) == 1:
            return np.ones(len(values), dtype=np.int64)
        return np.zeros(len(values), dtype=np.int64)


class Detector:
    def __init__(self):
        self.calls = []
    def score(self, x, model):
        self.calls.append(len(x))
        return np.zeros(len(x), dtype=np.float64)


def _make_csv(tmp_path: Path, size: int = 70) -> Path:
    rng = np.random.default_rng(9)
    path = tmp_path / 'physical.csv'
    pd.DataFrame({
        'flow_id': [f'flow{i}' for i in range(size)],
        'PL': rng.integers(60, 800, size=size).astype(np.float64) + 1e-9,
        'IAT': rng.uniform(0, 1, size=size).astype(np.float64),
        'DIR': np.zeros(size),
        'WIN': np.full(size, 2048.0),
        'FLG': np.full(size, 2.0),
        'TTL': np.full(size, 64.0),
        'label': np.arange(size, dtype=np.int64) % 2,
    }).to_csv(path, index=False, float_format='%.15g')
    return path


def test_manifest_disjoint_reproducible_and_source_verified(tmp_path):
    path = _make_csv(tmp_path)
    ds = CICFlowDataset(path=str(path), id_column='flow_id')
    x, y = ds.raw_arrays()
    assert x.dtype == np.float64
    assert x[0, 0] != np.float32(x[0, 0])
    mf = create_split_manifest(ds, y, 31)
    a, b, c = [split_indices(mf, ds, role) for role in ('train','validation','test')]
    assert len(set(a) | set(b) | set(c)) == len(y)
    assert not (set(a) & set(b) or set(a) & set(c) or set(b) & set(c))
    assert mf == create_split_manifest(ds, y, 31)
    dest = tmp_path / 'split.json'
    save_split_manifest(dest, mf)
    assert load_split_manifest(dest, ds, y, 31, manifest_hash(mf)) == mf
    path.write_text(path.read_text() + '\n')
    with pytest.raises(ConfigurationError):
        load_split_manifest(dest, ds, y, 31)


def test_manifest_attack_training_is_target_training_only(tmp_path):
    path = _make_csv(tmp_path)
    ds = CICFlowDataset(path=str(path), id_column='flow_id')
    _, y = ds.raw_arrays()
    mf = create_split_manifest(ds, y, 19)
    model_dir = tmp_path / 'checkpoints' / 'random_forest_seed19'
    model_dir.mkdir(parents=True)
    (model_dir / 'nids.pt').write_bytes(b'fixture')
    save_split_manifest(model_dir / 'split_manifest.json', mf)
    import json
    (model_dir / 'training_provenance.json').write_text(json.dumps({
        'seed': 19,
        'benchmark_protocol_version': 2,
        'split_manifest_sha256': manifest_hash(mf),
        'dataset_identity': mf['identity'],
    }), encoding='utf-8')
    chosen = authorized_attack_training_indices(ds, y, {'model': {'checkpoint': str(model_dir/'nids.pt')}}, 19)
    np.testing.assert_array_equal(chosen, split_indices(mf, ds, 'train'))
    with pytest.raises(ConfigurationError):
        authorized_attack_training_indices(ds, y, {'model': {'checkpoint': str(model_dir/'nids.pt')}}, 20)
    # Replacing a valid-looking manifest must not change a generator's
    # permitted membership without invalidating the checkpoint binding.
    swapped = create_split_manifest(ds, y, 19, {'test_fraction': .3})
    save_split_manifest(model_dir / 'split_manifest.json', swapped)
    with pytest.raises(ConfigurationError, match='hash mismatch'):
        authorized_attack_training_indices(ds, y, {'model': {'checkpoint': str(model_dir/'nids.pt')}}, 19)


def test_strict_detector_and_feasible_asr_scoring():
    names = ('PL','IAT','DIR','WIN','FLG','TTL')
    physical = np.array([
        [100., .5, 0., 2048., 2., 64.],
        [120., .5, 0., 2048., 2., 64.],
    ], dtype=np.float64)
    normalized = encode_normalized32(physical, names, None, None)
    target = Target()
    detector = Detector()
    attack = PhysicalInvalidAttack(feature_names=names)
    engine = EvaluationEngine(
        target, attack, UniversalConstraintGatekeeper(strict=True),
        attack_model=None, detector=detector, batch_size=2, strict_constraints=True,
        attack_normalization=SimpleNamespace(mean=np.zeros(6,dtype=np.float32), std=np.ones(6,dtype=np.float32)),
        target_normalization=SimpleNamespace(mean=np.zeros(6,dtype=np.float32), std=np.ones(6,dtype=np.float32)),
        class_labels=(0,1), benign_label=0,
    )
    output = engine.run(normalized, np.array([1,1]), feature_names=names, clean_physical=physical)
    assert output.accepted_mask.tolist() == [False, True]
    assert output.scored_mask.tolist() == [False, True]
    assert target.calls == [2,1]  # no invalid adversarial target inference
    assert detector.calls == [2,1] # same for detector
    assert np.isnan(output.detector_adversarial_scores[0])
    assert output.metrics['attack_eligible_sample_count'] == 2
    assert output.metrics['feasible_eligible_sample_count'] == 1
    assert output.metrics['successful_sample_count'] == 1
    assert output.metrics['asr'] == .5
    assert output.metrics['asr_conditional_on_feasibility'] == 1.


def test_surrogate_topology_is_only_a_reshape():
    names = ('PL','DIR','TTL')
    physical = np.array([
        [[90., 0., 64.], [100., 1., 64.]],
        [[80., 0., 64.], [110., 1., 64.]],
    ], dtype=np.float64).reshape(2,6)
    attack = IdentityFeature(feature_names=names)
    target = Target()
    x = encode_normalized32(physical, names, None, None)
    engine = EvaluationEngine(
        target, attack, UniversalConstraintGatekeeper(strict=True),
        attack_model=object(), surrogate_input_shape=(2,3),
        attack_normalization=SimpleNamespace(mean=np.zeros(3,dtype=np.float32),std=np.ones(3,dtype=np.float32)),
        target_normalization=SimpleNamespace(mean=np.zeros(3,dtype=np.float32),std=np.ones(3,dtype=np.float32)),
        strict_constraints=True,
        class_labels=(0,1),
    )
    output = engine.run(
        x, np.ones(2,dtype=np.int64), feature_names=names,
        clean_physical=physical, attack_input_is_target_normalized=True,
    )
    assert attack.received_shape == (2,2,3)
    assert output.attack_result.adversarial.shape == (2,6)
    assert output.accepted_mask.all()


def test_end_to_end_manifest_train_and_evaluate(tmp_path):
    discover_all()
    ATTACKS.register('test_identity_physical_contract', IdentityFeature)
    path = _make_csv(tmp_path, 90)
    cfg = {
        'dataset': {'name': 'ciciot2023', 'params': {'path': str(path), 'label_column':'label', 'id_column':'flow_id'}},
        'model': {'name':'random_forest', 'params': {'n_estimators':7,'max_depth':5},
                  'checkpoint': str(tmp_path / 'experiment' / 'checkpoints' / 'targets' / 'random_forest' / 'none' / 'seed{seed}' / 'nids.pt'),
                  'training': {'strategy':'sklearn', 'defense_mode':'none','batch_size':16}},
        'detector': {'enabled':False},
        'output_dir': str(tmp_path / 'runs'), 'experiment_dir': str(tmp_path / 'experiment'),
        'data_split': {'test_fraction':.2,'validation_fraction':.2},
    }
    result = train_nids_seed(config=cfg, seed=17, gpu='cpu')
    assert result['model_is_sklearn'] == 1.
    checkpoint = tmp_path / 'experiment' / 'checkpoints' / 'targets' / 'random_forest' / 'none' / 'seed17' / 'nids.pt'
    model_cfg = dict(cfg['model'])
    model_cfg['checkpoint'] = str(checkpoint)
    evaluation_config = {**cfg, 'model':model_cfg,
        'attack': {'name':'test_identity_physical_contract'},
        'evaluation': {'attack_access':'model_independent', 'strict_constraints':True, 'batch_size':8}}
    result2 = evaluate_attack_seed(config=evaluation_config, seed=17, gpu='cpu')
    assert result2['attack_generated_sample_count'] == 18.
    assert result2['test_partition_samples'] == 18.
    assert result2['benchmark_protocol_version'] == 2.
    assert result2['asr'] == 0.0


def test_mapping_v1_victim_alignment_and_dummy_mutator():
    from core.ownership import verify_mapping_v1_victim_packets
    from attacks.problem_space.dummy_pcap import DummyPCAPMutator

    attacker = {'direction':0, 'timestamp':1.0, 'payload':b'hello', 'seq':1,
                'ack':1, 'flags':'A'}
    victim = {'direction':1, 'timestamp':1.5, 'payload':b'world', 'seq':2,
              'ack':1, 'flags':'A'}
    inserted = {'direction':0, 'timestamp':1.25, 'payload':b'new', 'seq':1,
                'ack':1, 'flags':'A'}
    source = [[attacker, victim]]
    assert verify_mapping_v1_victim_packets(source, [[attacker, inserted, victim]]).tolist() == [True]
    modified_victim = dict(victim, payload=b'changed')
    assert verify_mapping_v1_victim_packets(source, [[attacker, modified_victim]]).tolist() == [False]
    assert verify_mapping_v1_victim_packets(source, [[attacker]]).tolist() == [False]
    assert verify_mapping_v1_victim_packets(source, [[attacker, victim, victim]]).tolist() == [False]
    mutator = DummyPCAPMutator(byte_delta=3)
    result = mutator.generate(source, np.array([1]))
    assert result.intrinsic_feasible_mask.tolist() == [True]
    assert source[0][0]['payload'] == b'hello'
    assert result.raw_adversarial[0][0]['payload'] == b'helloNNN'
    assert result.raw_adversarial[0][1] == victim


def test_group_aware_splits_disjoint(tmp_path):
    path = _make_csv(tmp_path, 80)
    frame = pd.read_csv(path)
    frame['capture'] = [f'capture{i//4}' for i in range(len(frame))]
    frame.to_csv(path, index=False)
    dataset = CICFlowDataset(path=str(path), id_column='flow_id', group_column='capture')
    _, labels = dataset.raw_arrays()
    manifest = create_split_manifest(dataset, labels, 15)
    train, validation, test = (
        split_indices(manifest, dataset, name) for name in ('train', 'validation', 'test')
    )
    groups = np.asarray(dataset.group_ids)
    assert not (set(groups[train]) & set(groups[validation]))
    assert not (set(groups[train]) & set(groups[test]))
    assert not (set(groups[validation]) & set(groups[test]))


def test_engine_rejects_target_binding():
    target = Target()
    with pytest.raises(ValueError, match='never bind the target'):
        EvaluationEngine(
            target, IdentityFeature(feature_names=('PL','DIR','TTL')),
            UniversalConstraintGatekeeper(), attack_model=target,
        )


def test_zero_feasible_attempts_do_not_call_adversarial_detector():
    names = ('PL','IAT','DIR','WIN','FLG','TTL')
    physical = np.array([[100.,.5,0.,2048.,2.,64.]], dtype=np.float64)
    target = Target()
    detector = Detector()
    stats = SimpleNamespace(mean=np.zeros(6,dtype=np.float32), std=np.ones(6,dtype=np.float32))
    engine = EvaluationEngine(
        target, PhysicalInvalidAttack(feature_names=names), UniversalConstraintGatekeeper(strict=True),
        target_normalization=stats, attack_normalization=stats,
        detector=detector, class_labels=(0,1), strict_constraints=True,
    )
    result = engine.run(encode_normalized32(physical,names,stats.mean,stats.std),
                        np.array([1]), feature_names=names, clean_physical=physical)
    assert result.accepted_mask.tolist() == [False]
    assert detector.calls == [1]
    assert target.calls == [1]
    assert result.metrics['asr'] == 0.0
    assert np.isnan(result.metrics['asr_conditional_on_feasibility'])
    assert np.isnan(result.metrics['detection_auroc'])


def test_normalization_stats_are_byte_exact_with_gatekeeper(tmp_path):
    from data.base import NormalizationStats
    rng = np.random.default_rng(84)
    names = ('PL','IAT','DIR','WIN','FLG','TTL')
    physical = np.stack([
        rng.integers(40, 1400, 16).astype(np.float64), rng.uniform(0, .03, 16),
        np.zeros(16), np.full(16, 1024.), np.full(16,2.), np.full(16,64.),
    ], axis=1).astype(np.float64)
    physical[0,1] = np.float64('0.000000000000023459294')
    stats = NormalizationStats(mean=physical.mean(axis=0),std=physical.std(axis=0),feature_names=names)
    assert stats.mean.dtype == np.float32 and stats.std.dtype == np.float32
    x = encode_normalized32(physical,names,stats.mean,stats.std)
    np.testing.assert_array_equal(stats.normalize(physical).astype(np.float32).view(np.uint32), x.view(np.uint32))
    gate = UniversalConstraintGatekeeper(normalization_mean=stats.mean,normalization_std=stats.std)
    result = gate.validate(x,names,authoritative_physical=physical,original_physical=physical)
    assert result.accepted.all()
