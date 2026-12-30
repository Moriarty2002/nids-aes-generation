"""Packet representation, physical precision, masking and evaluation invariants."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fixtures.ciciomt2024.numerical_source import single_tcp_rows, tcp_applicability, tcp_source_view
import torch
from torch.utils.data import DataLoader, TensorDataset

from attacks.base import AttackResult, FeatureSpaceAttack
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.dual_representation import encode_normalized32
from core.provenance import dataset_identity
from data.ciciomt2024 import SequenceParquetDataset
from evaluator.engine import EvaluationEngine
from evaluator.metrics import PhysicalDistanceAccumulator
from models.architectures.cnn import CNN1DNIDS
from models.architectures.lstm import BiLSTMNIDS
from models.architectures.transformer import TransformerNIDS
from models.trainer import train_classifier
from models.wrapper import PyTorchModelWrapper
from test_ciciomt2024_curated_source import miniature


NAMES = ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')


def _dataset_frame(lengths):
    data = {'Index': [str(k) for k in range(len(lengths))],
            'LABEL': ['benign' if k % 2 == 0 else 'attack' for k in range(len(lengths))],
            'FEAT_PAD': [100 - n for n in lengths]}
    for name in NAMES:
        data[name] = [
            [float(k + 1) + (.000000000001 if name == 'IAT' else 0.)
             if name not in ('DIR', 'FLG') else (0. if name == 'DIR' else 2.)
             for k in range(n)] for n in lengths
        ]
    return pd.DataFrame(data)


def _dataset(monkeypatch, tmp_path, frame, *, flatten=False, **kwargs):
    path = tmp_path / 'test.parquet'
    path.touch()
    monkeypatch.setattr(pd, 'read_parquet', lambda _p: frame.copy())
    return SequenceParquetDataset(path, fields=NAMES, label_column='LABEL', benign_string='benign',
                                  flatten=flatten, **kwargs)


@pytest.mark.parametrize('flatten', [False, True])
def test_fixed20_first_real_packets_padding_and_provenance(monkeypatch, tmp_path, flatten):
    lengths = [0, 1, 19, 20, 21, 100]
    ds = _dataset(monkeypatch, tmp_path, _dataset_frame(lengths), flatten=flatten)
    x, labels = ds.raw_arrays()
    assert ds.sequence_shape == (20, 6)
    assert x.dtype == np.float64
    assert x.shape == ((6, 120) if flatten else (6, 20, 6))
    assert ds.valid_mask.shape == (6, 20)
    assert ds.lengths.tolist() == [0, 1, 19, 20, 20, 20]
    for i, real_length in enumerate(lengths):
        assert ds.valid_mask[i].tolist() == [True] * min(real_length, 20) + [False] * (20-min(real_length,20))
        seq = x[i].reshape(20,6)
        np.testing.assert_array_equal(seq[:min(real_length,20),0], np.arange(1, min(real_length,20)+1))
        np.testing.assert_array_equal(seq[min(real_length,20):,2], -1.)
        np.testing.assert_array_equal(seq[min(real_length,20):,3], -1.)
    assert ds.truncated_flow_count == 2
    assert ds.discarded_packet_positions == 81
    assert ds.class_mapping == {'benign': 0, 'attack': 1}
    identity = dataset_identity(ds, labels)
    assert identity['transformation']['sequence_policy'] == 'first_20_real_packets_prefix_v1'
    assert identity['transformation']['sequence_length'] == 20
    assert identity['transformation']['feature_names'] == list(NAMES)
    assert identity['transformation']['pad_values']['DIR'] == -1


@pytest.mark.parametrize('bad', ['mismatch', 'fractional_pad', 'declared_width', 'nan_packet'])
def test_sequence_malformed_packet_arrays_fail_closed(monkeypatch, tmp_path, bad):
    frame = _dataset_frame([1, 2, 20])
    if bad == 'mismatch':
        frame.at[0, 'TTL'] = [64., 64.]
    elif bad == 'fractional_pad':
        # pandas 3 rejects integer-column assignment before the adapter sees
        # the malformed value. Keep the fixture able to reach validation.
        frame['FEAT_PAD'] = frame['FEAT_PAD'].astype(float)
        frame.at[1, 'FEAT_PAD'] = 1.5
    elif bad == 'declared_width':
        frame.at[2, 'FEAT_PAD'] = 0
    else:
        frame.at[0, 'IAT'] = [float('nan')]
    with pytest.raises(ValueError):
        _dataset(monkeypatch, tmp_path, frame)


def test_dataset_rejects_alternate_length_or_truncation(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match='max_length=20'):
        _dataset(monkeypatch, tmp_path, _dataset_frame([2]), max_length=19)
    with pytest.raises(ValueError, match='prefix truncation'):
        _dataset(monkeypatch, tmp_path, _dataset_frame([2]), truncate=False)


@pytest.mark.parametrize('architecture', [CNN1DNIDS, BiLSTMNIDS, TransformerNIDS])
@pytest.mark.parametrize('length', [0, 1, 3, 19, 20])
def test_sequence_model_padding_values_cannot_affect_outputs(architecture, length):
    torch.manual_seed(22)
    model = architecture(input_dim=120, num_classes=2, sequence_features=6) if architecture != BiLSTMNIDS else architecture(input_dim=6, num_classes=2, hidden_dim=12)
    model.eval()
    x = torch.randn((2, 20, 6))
    mask = torch.arange(20).unsqueeze(0).expand(2,-1) < length
    x[1, :length] = x[0, :length]
    with torch.no_grad():
        scores = model(x, valid_mask=mask)
    assert scores.shape == (2,2)
    assert torch.isfinite(scores).all()
    torch.testing.assert_close(scores[0], scores[1], rtol=1e-5, atol=1e-5)
    invalid = mask.clone()
    if length < 19:
        invalid[0,-1] = True
        with pytest.raises(ValueError, match='prefix'):
            model(x, valid_mask=invalid)


def test_pytorch_wrapper_mask_through_logits_gradients_and_feature_extraction():
    torch.manual_seed(71)
    wrapper = PyTorchModelWrapper(BiLSTMNIDS(input_dim=6, num_classes=2, hidden_dim=7, layers=1))
    x = torch.randn((2,20,6))
    valid = torch.arange(20)[None,:] < torch.tensor([1,19])[:,None]
    a = wrapper.predict(x, valid_mask=valid)
    assert a.shape == (2,)
    assert wrapper.extract_features(x, valid_mask=valid).shape == (2,14)
    with pytest.raises(ValueError, match='valid_mask'):
        wrapper.predict(x)
    gradients = wrapper.get_gradients(x, torch.tensor([0,1]), valid_mask=valid)
    assert gradients.shape == x.shape
    assert torch.isfinite(gradients).all()
    assert torch.all(gradients[~valid] == 0)


@pytest.mark.held_workstream
@pytest.mark.parametrize('mode', ['none', 'pgd', 'trades'])
def test_sequence_training_erm_pgd_trades_masked_cpu(mode):
    torch.set_num_threads(1)
    torch.manual_seed(21)
    model = PyTorchModelWrapper(BiLSTMNIDS(input_dim=6, num_classes=2, hidden_dim=5, layers=1))
    x = torch.randn(12,20,6)
    y = torch.arange(12) % 2
    lens = torch.tensor([0,1,3,19,20,5,0,1,3,19,20,5])
    valid = torch.arange(20)[None,:] < lens[:,None]
    loader = DataLoader(TensorDataset(x,y,valid), batch_size=4, shuffle=False)
    summary = train_classifier(model, loader, loader, epochs=1, lr=1e-3,
                               defense_mode=mode, pgd_steps=1, early_stopping_patience=0)
    assert np.isfinite(summary.train_loss)


def test_exact_discrete_and_tiny_continuous_values():
    clean = np.array([[100., 2e-20, 0., 2048., 2., 64.]],dtype=np.float64)
    clean, occupied = single_tcp_rows(clean)
    gate = UniversalConstraintGatekeeper()
    check = lambda physical: gate.validate(encode_normalized32(physical,NAMES,None,None),NAMES,
                                           authoritative_physical=physical, original_physical=clean, valid_mask=occupied,
                                           source_applicable=tcp_applicability(occupied)).accepted[0]
    assert check(clean)
    for feature in (0,3,5):
        invalid = clean.copy()
        invalid[0,feature] += 0.00005
        assert not check(invalid), feature
    valid = clean.copy()
    valid[0,1] = 1e-220
    assert check(valid)
    bad = clean.copy()
    bad[0,2] = 0.5
    assert not check(bad)
    bad = clean.copy()
    bad[0,4] = 2.5
    assert not check(bad)


class _IdentityAttack(FeatureSpaceAttack):
    def generate(self, x, y, **kwargs):
        return AttackResult(adversarial=np.array(x, dtype=np.float32,copy=True), feature_names=self.feature_names,
                            queries=np.zeros(len(y),dtype=np.int64))


class _IntrinsicallyRejected(FeatureSpaceAttack):
    def generate(self, x, y, **kwargs):
        result = AttackResult(adversarial=np.array(x, dtype=np.float32, copy=True), feature_names=self.feature_names, queries=np.zeros(len(y),dtype=np.int64))
        result.intrinsic_feasible_mask = np.asarray([False] + [True]*(len(y)-1),dtype=bool)
        return result


class _TinyIAT(FeatureSpaceAttack):
    def generate(self, x, y, **kwargs):
        result = AttackResult(adversarial=np.array(x, dtype=np.float32, copy=True), feature_names=self.feature_names, queries=np.zeros(len(y),dtype=np.int64))
        result.adversarial[:,1] += np.float32(1e-8)
        return result


class _RecordingTarget:
    def __init__(self): self.calls=[]
    def predict(self, x):
        self.calls.append(len(x))
        return np.ones(len(x),dtype=np.int64) if len(self.calls)==1 else np.zeros(len(x),dtype=np.int64)


def _engine(attack, target, *, batch_size=8):
    stats = SimpleNamespace(mean=np.array([100.,0.,0.,2048.,2.,64.],dtype=np.float32),
                            std=np.array([1.,1.,1.,1.,1.,1.],dtype=np.float32))
    return EvaluationEngine(target, attack, UniversalConstraintGatekeeper(strict=True,
        normalization_mean=stats.mean, normalization_std=stats.std),
        target_normalization=stats, attack_normalization=stats, class_labels=(0,1),
        batch_size=batch_size, strict_constraints=True)


def test_float32_unchanged_preserves_tiny_real_physical_and_victim_signed_zero():
    physical = np.array([[100.,2.5e-223,0.,2048.,2.,64.],[100.,1e-19,1.,2048.,2.,64.]],dtype=np.float64)
    # The second record has an attacker first, followed by its immutable reply.
    physical[1, 2] = 0.
    physical, occupied = single_tcp_rows(physical)
    physical[1, 6:12] = [100., -0., 1., 2048., 2., 64.]
    occupied[1, 1] = True
    stats = SimpleNamespace(mean=np.array([100.,0.,0.,2048.,2.,64.],dtype=np.float32),
                            std=np.ones(6,dtype=np.float32))
    x = encode_normalized32(physical,NAMES,stats.mean,stats.std)
    target = _RecordingTarget()
    result = _engine(_IdentityAttack(feature_names=NAMES),target).run(x,np.ones(2,dtype=np.int64),
                       feature_names=NAMES, clean_physical=physical, valid_mask=occupied,
                       source_view=tcp_source_view(physical, occupied))
    assert result.accepted_mask.all()
    assert result.metrics['physical_accepted_mean_l0'] == 0
    assert result.metrics['physical_accepted_mean_l2'] == 0
    assert result.attack_result.authoritative_physical is None
    assert result.metrics['full_test_constraint_gated_defended_balanced_accuracy'] == 0.0


def test_intrinsic_false_feature_never_reaches_target_and_defended_fallback():
    physical = np.array([[100.,.5,0.,2048.,2.,64.],[120.,.5,0.,2048.,2.,64.]],dtype=np.float64)
    physical, occupied = single_tcp_rows(physical)
    stats = SimpleNamespace(mean=np.array([100.,0.,0.,2048.,2.,64.],dtype=np.float32),std=np.ones(6,dtype=np.float32))
    target=_RecordingTarget()
    result=_engine(_IntrinsicallyRejected(feature_names=NAMES),target).run(
        encode_normalized32(physical,NAMES,stats.mean,stats.std),np.ones(2,dtype=np.int64),
        feature_names=NAMES,clean_physical=physical, valid_mask=occupied,
        source_view=tcp_source_view(physical, occupied))
    assert result.accepted_mask.tolist()==[False,True]
    assert target.calls==[2,1]
    assert result.adversarial_predictions.tolist()==[-1,0]
    assert result.defended_predictions.tolist()==[1,0]
    assert result.metrics['asr']==0.5
    assert result.metrics['feasible_eligible_sample_count']==1
    assert result.metrics['accepted_subset_sample_count']==1
    assert result.metrics['full_test_sample_count']==2


def test_float64_distance_count_tiny_iat_ignore_padding_and_denominators():
    clean = np.zeros((2,20,6),dtype=np.float64)
    adv = clean.copy()
    adv[0,0,1] = 1e-190
    adv[0,1,1] = 1e-120   # padding, excluded
    adv[1,0,0] = 2
    valid = np.zeros((2,20),dtype=bool)
    valid[:,0] = True
    tracker=PhysicalDistanceAccumulator(NAMES)
    tracker.update(clean,adv,valid,eligible=np.array([True,True]),
                   accepted=np.array([True,False]),successful=np.array([True,False]))
    output=tracker.summary()
    assert output['physical_eligible_mean_l0']==1
    assert output['physical_accepted_mean_l0']==1
    assert output['physical_accepted_IAT_changed_packet_count']==1
    assert output['physical_accepted_mean_l2']>0
    assert output['physical_successful_mean_linf']==pytest.approx(1e-190)
    assert not np.isnan(output['physical_accepted_WIN_mean_abs_change'])


def test_queries_are_nonnegative_integers():
    class BadQueries(FeatureSpaceAttack):
        def generate(self, x, y, **kwargs):
            r = AttackResult(adversarial=np.array(x, dtype=np.float32, copy=True), feature_names=self.feature_names, queries=np.zeros(len(y),dtype=np.int64))
            r.queries = np.array([.5],dtype=np.float64)
            return r
    physical=np.array([[100.,.5,0.,2048.,2.,64.]],dtype=np.float64)
    physical, occupied = single_tcp_rows(physical)
    stats=SimpleNamespace(mean=np.array([100.,0.,0.,2048.,2.,64.],dtype=np.float32),std=np.ones(6,dtype=np.float32))
    with pytest.raises(ValueError,match='nonnegative integers'):
        _engine(BadQueries(feature_names=NAMES),_RecordingTarget()).run(
            encode_normalized32(physical,NAMES,stats.mean,stats.std),np.array([1]),
            feature_names=NAMES,clean_physical=physical, valid_mask=occupied,
        source_view=tcp_source_view(physical, occupied))


def test_mapping_v1_victim_signed_zero_identity_and_raw_edit_counts():
    from core.ownership import verify_mapping_v1_victim_packets, mapping_v1_packet_edit_opcodes
    victim = {'direction': 1, 'timestamp': -0.0, 'payload': b'v', 'flags': 'A', 'seq': 1, 'ack': 2}
    attacker = {'direction': 0, 'timestamp': 1.0, 'payload': b'a', 'flags': 'PA', 'seq': 3, 'ack': 4}
    original = [[attacker, victim]]
    modified = [[attacker, {**victim, 'timestamp': 0.0}]]
    assert verify_mapping_v1_victim_packets(original, modified).tolist() == [False]
    inserted = [[attacker, {**attacker, 'payload': b'b'}, victim]]
    assert verify_mapping_v1_victim_packets(original, inserted).tolist() == [True]
    assert mapping_v1_packet_edit_opcodes(original, inserted).tolist() == [[1, 0, 0]]


def test_statistics_filter_undefined_and_never_pair_on_seed_only():
    from evaluator.statistical import aggregate_by_seed, paired_wilcoxon, compare_against_baseline, paired_record_delta
    aggregate = aggregate_by_seed([{'asr': float('nan')}, {'asr': .25}, {'asr': .75}])['asr']
    assert aggregate.n == 2
    assert aggregate.mean == pytest.approx(.5)
    assert np.isnan(aggregate.ci95_low)
    assert aggregate.inference_status == 'descriptive_repeated_splits' 
    assert compare_against_baseline([{'seed': 1, 'asr': 0.}, {'seed': 2, 'asr': 0.}],
                                    [{'seed': 1, 'asr': 1.}, {'seed': 2, 'asr': 1.}]) == {}
    with pytest.raises(ValueError, match='NaN/inf'):
        paired_wilcoxon([1., np.nan], [0., 1.])
    b = [{'seed':i, 'asr':0., 'pairing_fingerprint':'same'} for i in (1,2,3)]
    a = [{'seed':i, 'asr':1., 'pairing_fingerprint':'same'} for i in (1,2,3)]
    # Matching seeds/fingerprints alone do not prove independent acquisitions.
    assert compare_against_baseline(b,a) == {}
    a[1]['pairing_fingerprint'] = 'different'
    assert compare_against_baseline(b,a) == {}
    with pytest.raises(ValueError, match='unique ordered sample IDs'):
        paired_record_delta(['x','y'],[0,0],['y','x'],[1,1])
    estimate = paired_record_delta(['x','y','z'],[0,0,0],['x','y','z'],[1,0,1],
                                   group_ids=['capture1','capture1','capture2'],replicates=100,seed=1)
    assert estimate['n_groups'] == 2
    assert estimate['delta_mean'] == pytest.approx(2/3)


def test_all_intrinsic_rejected_no_adversarial_target_inference():
    class AllRejected(FeatureSpaceAttack):
        def generate(self,x,y,**kwargs):
            return AttackResult(adversarial=np.array(x, dtype=np.float32, copy=True),
                                feature_names=self.feature_names,
                                intrinsic_feasible_mask=np.zeros(len(y), dtype=bool))
    physical=np.array([[100.,.5,0.,2048.,2.,64.],[120.,.5,0.,2048.,2.,64.]],dtype=np.float64)
    physical, occupied = single_tcp_rows(physical)
    stats=SimpleNamespace(mean=np.array([100.,0.,0.,2048.,2.,64.],dtype=np.float32),std=np.ones(6,dtype=np.float32))
    target=_RecordingTarget()
    result=_engine(AllRejected(feature_names=NAMES),target).run(
        encode_normalized32(physical,NAMES,stats.mean,stats.std),np.ones(2,dtype=np.int64),
        feature_names=NAMES,clean_physical=physical, valid_mask=occupied,
        source_view=tcp_source_view(physical, occupied))
    assert target.calls == [2]
    assert result.scored_mask.tolist() == [False, False]
    assert result.defended_predictions.tolist() == [1,1]
    assert result.metrics['asr'] == 0
    assert np.isnan(result.metrics['asr_conditional_on_feasibility'])
    assert np.isnan(result.metrics['accepted_subset_clean_f1_macro'])
    assert result.metrics['full_test_constraint_gated_defended_balanced_accuracy'] == 1.


def test_budget_profile_caps_smoke_but_leaves_research_heterogeneous():
    from omegaconf import OmegaConf
    from workflow.budget import apply_budget
    budget_folder = Path(__file__).resolve().parents[1] / 'configs' / 'budget'
    smoke = OmegaConf.load(budget_folder/'smoke.yaml')
    research = OmegaConf.load(budget_folder/'research.yaml')
    base = {'action':'evaluate_attack', 'evaluation': {'max_samples':None},
            'attack': {'name':'pgd', 'steps':40}}
    cfg = OmegaConf.create({**base, 'budget': smoke})
    apply_budget(cfg)
    assert cfg.attack.steps == 2
    assert cfg.evaluation.max_samples == 128
    cfg = OmegaConf.create({**base, 'budget': research})
    apply_budget(cfg)
    assert cfg.attack.steps == 40
    assert cfg.evaluation.max_samples is None


def test_paired_report_script_requires_identical_protocol_records_and_budget(tmp_path):
    import json
    from scripts.paired_compare import compare_run_dirs
    from fixtures.ciciomt2024.comparison_registry import comparison_directories, commit_comparison_fixtures
    roots = comparison_directories(tmp_path, ('run_a', 'run_b'))
    protocol = {key: 'agreed' for key in (
        'source_revision_sha256', 'dataset_source_sha256', 'target_checkpoint_sha256','manifest_sha256',
        'selected_test_ids_sha256', 'class_mapping_sha256','physical_transformation_sha256',
        'attack_access','strict_constraints', 'target_label','sequence_policy',
        'threat_model_id', 'budget_profile','comparable_budget_id',
        'final_budget_policy_version', 'padding_occupancy_policy_version',
        'query_accounting_policy_version', 'surrogate_checkpoint_sha256',
        'classification_metric_policy_version', 'split_policy_version')}
    protocol.update({'target_label':0, 'strict_constraints':True, 'comparable_budget_id':'equal_q_budget_v1', 'final_hard_budget':None})
    for side, root in enumerate(roots):
        directory = root / 'per_seed'
        directory.mkdir(parents=True)
        for seed in (1,2):
            (directory / f'evaluate_seed_{seed}.json').write_text(
                json.dumps({'protocol': protocol, 'metrics': {'asr': float(side)}}))
            np.savez_compressed(directory / f'matched_outcomes_seed{seed}.npz',
                sample_ids=np.array(['a','b','c'],dtype=str),
                true_labels=np.array([1,1,0]),
                clean_predictions=np.array([1,1,0]),
                constraint_gated_defended_predictions=np.array([1,0 if side else 1,0]),
                accepted_mask=np.ones(3,dtype=bool), scored_mask=np.ones(3,dtype=bool),
                group_ids=np.array(['group_1','group_1','group_2'],dtype=str))
    commit_comparison_fixtures(*roots)
    report = compare_run_dirs(*roots, replicates=30)
    assert report['status'] == 'verified_paired'
    assert report['per_seed'][0]['eligible'] == 2
    assert report['across_seed_delta']['delta_asr_mean'] == pytest.approx(.5)
    # Even identical seeds and clean predictions are insufficient without budget proof.
    changed = json.loads((roots[1] / 'per_seed'/'evaluate_seed_1.json').read_text())
    changed['protocol']['comparable_budget_id'] = 'different'
    (roots[1] / 'per_seed'/'evaluate_seed_1.json').write_text(json.dumps(changed))
    commit_comparison_fixtures(*roots)
    with pytest.raises(ValueError,match='comparable_budget_id'):
        compare_run_dirs(*roots, replicates=30)


@pytest.mark.parametrize('target_name', ['lstm', 'random_forest'])
def test_active_ciciomt_fixed20_training_and_frozen_surrogate_transfer_evaluation(miniature, tmp_path, target_name):
    """CPU end-to-end: same source IDs, train-only fits, flat/sequence transfer."""
    from core.registry import discover_all
    from workflow.train import train_nids_seed
    from workflow.evaluate import evaluate_attack_seed
    torch.set_num_threads(1)
    discover_all()
    collection, options, _, frame = miniature
    from runtime.experiment import ExperimentStore
    from workflow.split_artifacts import prepare_split_seeds
    artifact_root = tmp_path / 'experiment'
    def training_config(name):
        params = ({'hidden_dim':8,'layers':1,'dropout':0.0} if name=='lstm'
                  else {'n_estimators':10,'max_depth':4,'n_jobs':1} if name=='random_forest'
                  else {'hidden_dims':[16,8], 'dropout':0.0})
        family='sklearn' if name=='random_forest' else 'pytorch'
        return {
            'dataset': {'name':'ciciomt2024','params':dict(options, collection_root=str(collection), split_seed=None, fields=NAMES)},
            'model':{'name':name, 'requires_flatten':name!='lstm', 'params':params,
                     'checkpoint':str(artifact_root / 'checkpoints'/('surrogates' if name=='jmila_surrogate' else 'targets')/name/'none'/'seed{seed}'/'nids.pt'),
                     'training':{'defense_mode':'none','strategy':family,'epochs':1,
                                 'batch_size':10,'lr':1e-3,'early_stopping_patience':0}},
            'data_split':{'test_fraction':.2,'validation_fraction':.2},
            'experiment_dir':str(artifact_root), 'output_dir':str(tmp_path/'run'/name),
            'detector':{'enabled':False}, 'budget':{'name':'smoke'},
        }
    surrogate_cfg=training_config('jmila_surrogate')
    store = ExperimentStore(artifact_root, dataset='ciciomt2024', create=True)
    prepare_split_seeds(store, surrogate_cfg, [4])
    train_nids_seed(config=surrogate_cfg,seed=4,gpu='cpu')
    cfg=training_config(target_name)
    train_nids_seed(config=cfg,seed=4,gpu='cpu')
    cfg['surrogate_model']={
        'enabled':True,'name':'jmila_surrogate','requires_flatten':True,
        'params':{'hidden_dims':[16,8], 'dropout':0.0},
        'checkpoint':surrogate_cfg['model']['checkpoint'],
    }
    cfg['evaluation']={'attack_access':'transfer','strict_constraints':True,
                       'strict_multiclass':True,'benign_label':0,'batch_size':4}
    cfg['attack']={'name':'pgd','epsilon':.01,'alpha':.005,'steps':1,
                   'targeted':True,'target_label':0,'immutable_features':['DIR','FLG']}
    metrics = evaluate_attack_seed(config=cfg,seed=4,gpu='cpu')
    assert metrics['full_test_sample_count'] == metrics['attack_generated_sample_count']
    lengths = 100 - frame['FEAT_PAD'].to_numpy()
    assert metrics['dataset_truncated_flows_total'] == int((lengths > 20).sum())
    assert metrics['dataset_discarded_packet_positions_total'] == int(np.maximum(lengths - 20, 0).sum())
    assert 'physical_accepted_mean_l0' in metrics
    if metrics['attack_eligible_sample_count']:
        assert 0 <= metrics['asr'] <= 1
    else:
        assert np.isnan(metrics['asr'])  # No eligible attempts: rate is undefined.
    assert (tmp_path/'run'/target_name/'per_seed'/'matched_outcomes_seed4.npz').is_file()


def test_gatekeeper_rejects_nonboolean_mask_instead_of_guessing_padding():
    physical=np.array([[[100.,.5,0.,2048.,2.,64.]]],dtype=np.float64)
    gate = UniversalConstraintGatekeeper()
    with pytest.raises(ValueError, match='exact boolean'):
        gate.validate(encode_normalized32(physical,NAMES,None,None),NAMES,
                      authoritative_physical=physical,original_physical=physical,
                      valid_mask=np.array([[1.]], dtype=np.float32))
