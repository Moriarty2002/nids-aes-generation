"""Independent model-call accounting, target isolation, and paired seed roles."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from attacks.base import AttackResult, FeatureSpaceAttack
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.dual_representation import encode_normalized32
from core.query_meter import ModelQueryMeter
from evaluator.engine import EvaluationEngine
from core.normalization import FeatureNormalization
from models.wrapper import PyTorchModelWrapper
from core.seed_roles import role_seed

from test_post_audit import trained_active_pair

NAMES = ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')
PAD = np.array([0., 0., -1., -1., -1., 0.], dtype=np.float64)
REAL = np.array([100., 1e-210, 0., 2048., 2., 64.], dtype=np.float64)


def physical(n=2):
    array = np.tile(PAD, (n, 20, 1))
    array[:, :1] = REAL
    valid = np.zeros((n,20),dtype=np.bool_)
    valid[:,0] = True
    return array, valid


class Oracle:
    def __init__(self):
        self.pred_batches = []
        self.proba_batches = []

    def predict(self, x):
        self.pred_batches.append(len(x))
        return np.ones(len(x),dtype=np.int64)

    def predict_proba(self, x):
        self.proba_batches.append(len(x))
        return np.tile(np.array([[.1, .9]],dtype=np.float64), (len(x),1))


class AuthorizedSurrogateProbe(FeatureSpaceAttack):
    def generate(self, x, y, **kwargs):
        assert self.model is not None
        self.model.predict(x)
        return AttackResult(adversarial=np.array(x,dtype=np.float32,copy=True),
                            queries=np.ones(len(x),dtype=np.int64))


def test_scoped_independent_surrogate_and_target_record_counts():
    target, surrogate = Oracle(), Oracle()
    raw, valid = physical(3)
    normalizer = FeatureNormalization(np.zeros(6,dtype=np.float32),np.ones(6,dtype=np.float32),NAMES)
    report = EvaluationEngine(
        target, AuthorizedSurrogateProbe(feature_names=NAMES), UniversalConstraintGatekeeper(strict=True),
        attack_model=surrogate, target_normalization=normalizer, attack_normalization=normalizer,
        batch_size=2, strict_constraints=True,
    ).run(normalizer.normalize(raw), np.ones(3,dtype=np.int64),feature_names=NAMES,
          clean_physical=raw,valid_mask=valid)
    metrics = report.metrics
    assert metrics['surrogate_generation_inference_calls'] == 2
    assert metrics['surrogate_generation_inference_records'] == 3
    assert metrics['target_clean_inference_records'] == 3
    assert metrics['target_adversarial_scored_inference_records'] == 3
    assert metrics['target_clean_inference_calls'] == 2
    assert metrics['target_adversarial_scored_inference_calls'] == 2
    assert metrics['target_detector_clean_inference_records'] == 0
    assert surrogate.pred_batches == [2,1]
    assert target.pred_batches == [2,1,2,1]


def test_torch_forward_meter_counts_gradient_bearing_and_regular_forwards():
    model = PyTorchModelWrapper(nn.Linear(3,2))
    values = torch.randn(5,3)
    with ModelQueryMeter(model) as scope:
        model.predict(values)
        model.forward_differentiable(values.clone().requires_grad_(True)).sum().backward()
    assert scope.counts.inference_calls == 1
    assert scope.counts.inference_records == 5
    assert scope.counts.gradient_forward_calls == 1
    assert scope.counts.gradient_forward_records == 5
    assert not scope._original_methods and scope._handle is None


def test_shared_underlying_model_rejected_even_through_distinct_wrappers():
    same = nn.Linear(6,2)
    target, surrogate = PyTorchModelWrapper(same), PyTorchModelWrapper(same)
    with pytest.raises(ValueError,match='share underlying'):
        EvaluationEngine(target, AuthorizedSurrogateProbe(), UniversalConstraintGatekeeper(),attack_model=surrogate)


def test_copied_target_weights_are_not_independent_surrogate():
    base = nn.Linear(6,2)
    other = nn.Linear(6,2)
    other.load_state_dict(base.state_dict())
    target, surrogate = PyTorchModelWrapper(base), PyTorchModelWrapper(other)
    with pytest.raises(ValueError,match='exactly the frozen target'):
        EvaluationEngine(target,AuthorizedSurrogateProbe(), UniversalConstraintGatekeeper(),attack_model=surrogate)


def test_independently_trained_different_weights_are_permitted():
    base = nn.Linear(6,2)
    other = nn.Linear(6,2)
    with torch.no_grad():
        other.load_state_dict(base.state_dict())
        other.weight.add_(1.)
    evaluator = EvaluationEngine(PyTorchModelWrapper(base), AuthorizedSurrogateProbe(),
        UniversalConstraintGatekeeper(), attack_model=PyTorchModelWrapper(other))
    assert evaluator.attack_model is not evaluator.target_model


def test_hidden_attack_target_call_is_blocked_before_adversarial_scoring():
    target = Oracle()
    raw, valid = physical(1)
    normalizer=FeatureNormalization(np.zeros(6,dtype=np.float32),np.ones(6,dtype=np.float32),NAMES)
    class BadAttack(FeatureSpaceAttack):
        def generate(self,x,y,**kwargs):
            target.predict(x)  # illicit external reference; evaluator never supplies it
            return AttackResult(adversarial=np.array(x,dtype=np.float32,copy=True))
    with pytest.raises(RuntimeError, match='Frozen evaluation target'):
        EvaluationEngine(target,BadAttack(feature_names=NAMES),UniversalConstraintGatekeeper(),
            target_normalization=normalizer).run(normalizer.normalize(raw),np.ones(1,dtype=np.int64),
                                                  feature_names=NAMES,clean_physical=raw,valid_mask=valid)
    assert target.pred_batches == [1]  # clean evaluation only


def test_seed_role_resolution_and_replicate_defaults():
    config={'seed_roles':{'split':42,'target':3,'surrogate':4,'attack':None}}
    assert [role_seed(config,'attack',s) for s in (7,8,9)] == [7,8,9]
    assert [role_seed(config,'target',s) for s in (7,8,9)] == [3,3,3]
    assert role_seed(config,'split',7) == 42
    for invalid in (True, -1, 3.5, 'x'):
        with pytest.raises(Exception):
            role_seed({'seed_roles':{'target':invalid}},'target',7)


def test_paired_report_refuses_different_surrogate_identity(tmp_path):
    from scripts.paired_compare import compare_run_dirs, _COMMON_PROTOCOL_KEYS
    roots=(tmp_path/'a',tmp_path/'b')
    p={key:'same' for key in _COMMON_PROTOCOL_KEYS}
    p.update({'target_label':0,'strict_constraints':True,'comparable_budget_id':'verified_equal_budget'})
    for root in roots:
        folder=root/'per_seed';folder.mkdir(parents=True)
        (folder/'evaluate_seed_1.json').write_text(json.dumps({'protocol':p}),encoding='utf-8')
        np.savez_compressed(folder/'matched_outcomes_seed1.npz', sample_ids=np.array(['a']),
            true_labels=np.array([1]), clean_predictions=np.array([1]),group_ids=np.array([],dtype=str),
            accepted_mask=np.array([True]),scored_mask=np.array([True]),
            constraint_gated_defended_predictions=np.array([0]))
    obj=json.loads((roots[1]/'per_seed'/'evaluate_seed_1.json').read_text())
    obj['protocol']['surrogate_checkpoint_sha256']='different'
    (roots[1]/'per_seed'/'evaluate_seed_1.json').write_text(json.dumps(obj),encoding='utf-8')
    with pytest.raises(ValueError,match='surrogate_checkpoint_sha256'):
        compare_run_dirs(*roots,replicates=20)


def test_fixed_classifier_seeds_and_shared_split_allow_repeated_attack_replicates(monkeypatch,tmp_path):
    """Full active-CICIoMT synthetic CPU train/eval across four independent seed roles."""
    from core.registry import discover_all
    from workflow.train import train_nids_seed
    from workflow.evaluate import evaluate_attack_seed
    discover_all()
    torch.set_num_threads(1)
    lengths=([0,1,3,5,10,19,20,21,30,4] * 4)
    rows={'Index':[str(i) for i in range(len(lengths))],
          'LABEL':['benign' if i%2==0 else 'attack' for i in range(len(lengths))],
          'FEAT_PAD':[100-n for n in lengths]}
    for name in NAMES:
        rows[name]=[[
            float(k+1)+ (1e-12 if name=='IAT' else 0.) if name not in ('DIR','FLG')
            else (0. if name=='DIR' else 2.) for k in range(n)
        ] for n in lengths]
    frame=pd.DataFrame(rows)
    path=tmp_path/'fixture.parquet';path.write_bytes(b'source identity; reader is mocked')
    monkeypatch.setattr(pd,'read_parquet',lambda _p:frame.copy())
    root=tmp_path/'experiment'
    def config(name):
        params=({'n_estimators':8,'max_depth':4,'n_jobs':1} if name=='random_forest'
                else {'hidden_dims':[12,6], 'dropout':0.0})
        strategy='sklearn' if name=='random_forest' else 'pytorch'
        return {'dataset':{'name':'ciciomt2024','params':{'path':str(path),'fields':NAMES,
                 'label_column':'LABEL','benign_string':'benign','id_column':'Index',
                 'max_length':20, 'strict_feat_pad':True}},
                'model':{'name':name,'requires_flatten':True,'params':params,
                   'checkpoint':str(root/'checkpoints'/('surrogates' if name=='jmila_surrogate' else 'targets')/name/'none'/'seed{seed}'/'nids.pt'),
                   'training':{'strategy':strategy,'defense_mode':'none','batch_size':8,
                               'epochs':1,'lr':1e-3}},
                'experiment_dir':str(root), 'data_split':{'test_fraction':.2,'validation_fraction':.25},
                'seed_roles':{'split':17},'detector':{'enabled':False},
                'output_dir':str(tmp_path/'training_logs'/name), 'budget':{'name':'smoke'}}
    surrogate=config('jmila_surrogate')
    target=config('random_forest')
    train_nids_seed(config=surrogate,seed=21,gpu='cpu')
    train_nids_seed(config=target,seed=22,gpu='cpu')
    cfg={**target,'surrogate_model':{'enabled':True,'name':'jmila_surrogate','requires_flatten':True,
         'params':{'hidden_dims':[12,6],'dropout':0.0},'checkpoint':surrogate['model']['checkpoint']},
         'attack':{'name':'pgd','epsilon':.01,'alpha':.005,'steps':1,'targeted':True,
                   'target_label':0,'immutable_features':['DIR','FLG']},
         'evaluation':{'attack_access':'transfer','strict_constraints':True,'strict_multiclass':True,
                       'benign_label':0,'batch_size':4,'max_samples':5,'sample_selection_seed':88},
         'seed_roles':{'split':17,'target':22,'surrogate':21,'attack':None},
         'output_dir':str(tmp_path/'evaluation')}
    first=evaluate_attack_seed(config=cfg,seed=31,gpu='cpu')
    second=evaluate_attack_seed(config=cfg,seed=32,gpu='cpu')
    assert first['target_clean_inference_records']==second['target_clean_inference_records']==5
    assert first['surrogate_generation_gradient_forward_records']>0
    assert second['surrogate_generation_gradient_forward_records']>0
    a=tmp_path/'evaluation'/'per_seed'/'evaluate_seed_31.json'
    b=tmp_path/'evaluation'/'per_seed'/'evaluate_seed_32.json'
    pa=json.loads(a.read_text())['protocol'];pb=json.loads(b.read_text())['protocol']
    assert pa['target_checkpoint_sha256']==pb['target_checkpoint_sha256']
    assert pa['surrogate_checkpoint_sha256']==pb['surrogate_checkpoint_sha256']
    assert pa['selected_test_ids_sha256']==pb['selected_test_ids_sha256']
    assert pa['seed_roles']=={'split':17,'target_model':22,'surrogate':21,
                               'attack':31,'detector':None,'worker_replica':31}
    assert pb['seed_roles']['attack']==32
    with np.load(tmp_path/'evaluation'/'per_seed'/'matched_outcomes_seed31.npz') as lhs,\
         np.load(tmp_path/'evaluation'/'per_seed'/'matched_outcomes_seed32.npz') as rhs:
        np.testing.assert_array_equal(lhs['sample_ids'],rhs['sample_ids'])
        np.testing.assert_array_equal(lhs['clean_predictions'],rhs['clean_predictions'])
    # Rerunning a worker seed in a DIFFERENT log directory reproduces the
    # same attack generation and outcomes while using the frozen checkpoints.
    repeat={**cfg,'output_dir':str(tmp_path/'rerun')}
    evaluate_attack_seed(config=repeat,seed=31,gpu='cpu')
    with np.load(tmp_path/'evaluation'/'per_seed'/'matched_outcomes_seed31.npz') as lhs,\
         np.load(tmp_path/'rerun'/'per_seed'/'matched_outcomes_seed31.npz') as rhs:
        for key in ('sample_ids','clean_predictions','accepted_mask','scored_mask',
                    'constraint_gated_defended_predictions'):
            np.testing.assert_array_equal(lhs[key],rhs[key])
    # A copied target may be saved elsewhere, but must not become a surrogate.
    same_source={**cfg,'surrogate_model':{**cfg['surrogate_model'],
                                         'checkpoint':target['model']['checkpoint']},
                 'seed_roles':{**cfg['seed_roles'],'surrogate':22}}
    with pytest.raises(Exception,match='(same checkpoint path|must resolve to registered)'):
        evaluate_attack_seed(config=same_source,seed=31,gpu='cpu')


def test_offline_transformer_gan_separates_generator_seed_and_source_seed(trained_active_pair):
    """A GAN trained under noise/weight seed 9 may use surrogate seed 4.

    The original generator trainer, source membership audit, and checkpoint
    verification are exercised end-to-end, across different log directories.
    """
    from workflow.train import train_attack_seed
    from workflow.evaluate import evaluate_attack_seed
    cfg, source, directory=trained_active_pair
    artifact=directory/'experiment'/'checkpoints'/'generators'/'transformer_gan'/'seed_independent_smoke'/'seed{seed}.pt'
    cfg['attack']={
        'name':'transformer_gan','variant':'seed_independent_smoke',
        'model_dim':8,'num_heads':2,'num_layers':1,'noise_dim':4,
        'loss_config':{'adv_loss':'bce','reconstruction_loss':'mse',
                       'reconstruction_weight':.1,'label_smoothing':.1},
        'categorical_schema':{},'learning_rate':.0001,'epochs':1,'batch_size':8,
        'checkpoint':str(artifact),'physical_finalizer':'lattice',
        'clip_ranges':{'WIN':[0,65535],'PL':[0,1500],'TTL':[0,255],'IAT':[0,1e6]},
        'immutable_features':['DIR','FLG'],
    }
    cfg['seed_roles']={'target':4,'surrogate':4,'split':4,'attack':None}
    cfg['output_dir']=str(directory/'generator_logs')
    train_attack_seed(config=cfg,seed=9,gpu='cpu')
    trained=directory/'experiment'/'checkpoints'/'generators'/'transformer_gan'/'seed_independent_smoke'/'seed9.pt'
    assert trained.is_file()
    payload=torch.load(trained,map_location='cpu',weights_only=True)
    assert payload['artifact_provenance']['seed']==9
    assert payload['artifact_provenance']['authorized_source_state_sha256']
    cfg['output_dir']=str(directory/'independent_eval_logs')
    evaluation=evaluate_attack_seed(config=cfg,seed=9,gpu='cpu')
    assert evaluation['full_test_sample_count']==8
    record=json.loads((directory/'independent_eval_logs'/'per_seed'/'evaluate_seed_9.json').read_text())
    assert record['protocol']['seed_roles']=={'split':4,'target_model':4,'surrogate':4,
        'attack':9,'detector':None,'worker_replica':9}
    assert evaluation['query_accounting_contract_version']==2


def test_model_independent_feature_query_attack_fails_preflight():
    class QueryOnly(FeatureSpaceAttack):
        query_based = True
        def generate(self, x, y, **kwargs):
            raise AssertionError('Must be rejected before generation')
    with pytest.raises(ValueError, match='separately authorized surrogate'):
        EvaluationEngine(Oracle(), QueryOnly(feature_names=NAMES), UniversalConstraintGatekeeper())


def test_custom_model_logits_are_metered_and_target_guarded():
    class LogitOracle:
        def logits(self, x):
            return np.zeros((len(x), 2), dtype=np.float32)
    model=LogitOracle()
    with ModelQueryMeter(model) as measured:
        model.logits(np.zeros((4,6),dtype=np.float32))
    assert measured.counts.inference_calls == 1
    assert measured.counts.inference_records == 4
    with ModelQueryMeter(model, forbidden=True):
        with pytest.raises(RuntimeError, match='Frozen evaluation target'):
            model.logits(np.zeros((1,6),dtype=np.float32))
    assert model.logits(np.zeros((1,6))).shape == (1,2)


def test_copied_sklearn_model_weights_are_not_an_independent_surrogate():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.base import clone
    from models.wrapper import SklearnModelWrapper
    original=RandomForestClassifier(n_estimators=3,random_state=7,max_depth=2).fit(
        np.array([[0.,0.],[1.,1.],[2.,1.],[3.,2.]],dtype=np.float64),
        np.array([0,1,0,1]))
    import copy
    copy_of_weights=copy.deepcopy(original)
    target=SklearnModelWrapper(original)
    attack_source=SklearnModelWrapper(copy_of_weights)
    with pytest.raises(ValueError,match='exactly the frozen target'):
        EvaluationEngine(target,AuthorizedSurrogateProbe(),UniversalConstraintGatekeeper(),attack_model=attack_source)


def test_torch_target_logit_retrieval_during_attack_generation_is_blocked():
    target=PyTorchModelWrapper(nn.Sequential(nn.Flatten(),nn.Linear(120,2)))
    raw, valid=physical(1)
    normalizer=FeatureNormalization(np.zeros(6,dtype=np.float32),np.ones(6,dtype=np.float32),NAMES)
    class BadLogitAttack(FeatureSpaceAttack):
        def generate(self,x,y,**kwargs):
            target.logits(torch.from_numpy(np.array(x,dtype=np.float32,copy=True)))
            raise AssertionError('Target access must be forbidden')
    with pytest.raises(RuntimeError, match='Frozen evaluation target'):
        EvaluationEngine(target,BadLogitAttack(feature_names=NAMES),UniversalConstraintGatekeeper(),
            target_normalization=normalizer,batch_size=1).run(
                normalizer.normalize(raw),np.array([1]),feature_names=NAMES,
                clean_physical=raw,valid_mask=valid)


def test_tdtce_declares_surrogate_scoring_query_dependency():
    from attacks.feature_space.tdtce import TDTCEAttack
    assert TDTCEAttack.query_based is True


def test_torch_detector_feature_extraction_is_counted_once_not_twice():
    model=PyTorchModelWrapper(nn.Sequential(nn.Linear(3,6),nn.ReLU(),nn.Linear(6,2)))
    x=torch.randn(5,3)
    with ModelQueryMeter(model) as counts:
        features=model.extract_features(x)
    assert features.shape == (5,6)
    assert counts.counts.feature_records == 5
    assert counts.counts.feature_calls == 1
    assert counts.counts.inference_records == 0
    with ModelQueryMeter(model,forbidden=True):
        with pytest.raises(RuntimeError,match='Frozen evaluation target'):
            model.extract_features(x)


def test_sklearn_state_digest_is_content_stable_across_copy_and_pickle():
    import copy, pickle
    from sklearn.ensemble import RandomForestClassifier
    from core.provenance import frozen_model_state_sha256
    from models.wrapper import SklearnModelWrapper
    fitted=RandomForestClassifier(n_estimators=2,random_state=4).fit(
        np.array([[0.,0.],[1.,1.],[2.,1.],[3.,2.]]),np.array([0,1,0,1]))
    baseline=frozen_model_state_sha256(SklearnModelWrapper(fitted))
    assert baseline == frozen_model_state_sha256(SklearnModelWrapper(copy.deepcopy(fitted)))
    assert baseline == frozen_model_state_sha256(
        SklearnModelWrapper(pickle.loads(pickle.dumps(fitted))))
    changed=copy.deepcopy(fitted)
    changed.estimators_[0].tree_.value[0,0,0] += 2
    assert frozen_model_state_sha256(SklearnModelWrapper(changed)) != baseline
