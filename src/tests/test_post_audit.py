"""Post-audit regressions against the single remediated NIDS tree."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from attacks.base import AttackResult, ProblemSpaceAttack
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.dual_representation import encode_normalized32
from data.ciciomt2024 import SequenceParquetDataset
from evaluator.engine import EvaluationEngine

NAMES = ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')


def _physical(length=1):
    raw = np.zeros((1,20,6), dtype=np.float64)
    raw[:,:,2:5] = -1.0
    raw[:,:,:] = np.array([0.,0.,-1.,-1.,-1.,0.])
    raw[0,:length,:] = [100., 1e-220, 0., 2048., 2., 64.]
    return raw


@pytest.mark.parametrize('flatten', [False, True])
def test_real_sentinels_never_authorized_by_padding_mask(flatten):
    gate = UniversalConstraintGatekeeper()
    clean = _physical()
    valid = np.zeros((1,20), dtype=np.bool_)
    valid[0,0] = True
    def accept(raw, mask=valid):
        data = raw.reshape(1,-1) if flatten else raw
        baseline = clean.reshape(1,-1) if flatten else clean
        normalized = encode_normalized32(data, NAMES, None, None)
        assert normalized.dtype == np.float32
        return gate.validate(normalized, NAMES, authoritative_physical=data,
                             original_physical=baseline, valid_mask=mask).accepted[0]
    assert accept(clean)
    for j in (2,3,4):
        bad = clean.copy()
        bad[0,0,j] = -1.
        assert not accept(bad)
    pad_only = clean.copy()
    pad_only[0,15,2:5] = -1.
    assert accept(pad_only)
    assert not accept(pad_only, np.ones((1,20),dtype=np.bool_))
    tiny = clean.copy()
    tiny[0,0,1] = 1e-230
    assert accept(tiny)


def _make_label_dataset(monkeypatch, tmp_path, values, mode):
    frame = pd.DataFrame({'Index':[str(i) for i in range(len(values))],
                          'LABEL':pd.Series(values, dtype='object'),
                          'FEAT_PAD':[19]*len(values)})
    for name in NAMES:
        frame[name] = [[{'PL': 100.,'IAT': 1e-200,'DIR': 0.,'WIN': 2048.,'FLG': 2.,'TTL': 64.}[name]] for _ in values]
    path=tmp_path/'labels.parquet';path.touch()
    monkeypatch.setattr(pd,'read_parquet', lambda _path: frame.copy())
    return SequenceParquetDataset(path,fields=NAMES,label_column="LABEL",task_mode=mode)


@pytest.mark.parametrize('bad', [1.9, '1.5', float('inf'), '-inf', 'NaN',
                                 '9223372036854775808', '-9223372036854775809'])
@pytest.mark.parametrize('mode', ['binary','multiclass'])
def test_fail_closed_numeric_labels(monkeypatch,tmp_path,bad,mode):
    with pytest.raises(ValueError):
        _make_label_dataset(monkeypatch,tmp_path,[0,bad,1],mode)


def test_numeric_strings_exact_binary_and_multiclass(monkeypatch,tmp_path):
    binary = _make_label_dataset(monkeypatch,tmp_path,['0','1','0'], 'binary')
    assert binary.raw_arrays()[1].tolist() == [0,1,0]
    multi = _make_label_dataset(monkeypatch,tmp_path,['0','5','2','5'], 'multiclass')
    assert multi.raw_arrays()[1].tolist() == [0,2,1,2]
    assert multi.class_mapping == {'0':0,'2':1,'5':2}


class _MappingMutator(ProblemSpaceAttack):
    def generate_raw(self, traffic, y, **kwargs):
        generated=[]
        feas=[]
        for i, flow in enumerate(traffic):
            mutated=[dict(packet) for packet in flow]
            insertion=dict(mutated[0],timestamp=.3,seq=999,payload=b'inserted')
            mutated.insert(1, insertion)
            if i == 1:  # Independent victim-identity rejection.
                mutated[-1]['payload'] = b'victim-tampered'
            generated.append(mutated)
            feas.append(i != 2) # Explicit intrinsic rejection.
        return AttackResult(adversarial=None,raw_adversarial=generated,
                            intrinsic_feasible_mask=np.asarray(feas,dtype=bool),
                            queries=np.zeros(len(y), dtype=np.int64))


class _MappingPreprocessor:
    def transform(self, flows):
        physical=np.tile(np.array([0.,0.,-1.,-1.,-1.,0.],dtype=np.float64),(len(flows),20,1))
        mask=np.zeros((len(flows),20),dtype=np.bool_)
        for i, flow in enumerate(flows):
            for j, packet in enumerate(flow[:20]):
                physical[i,j] = [100.,1e-220,float(packet['direction']),2048.,2.,64.]
                mask[i,j]=True
        return SimpleNamespace(physical_features=physical,valid_mask=mask,feature_names=NAMES)


class _MappingTarget:
    def __init__(self):self.calls=[]
    def predict(self, data):
        self.calls.append(len(data))
        return (np.ones(len(data),dtype=np.int64) if len(self.calls)==1
                else np.zeros(len(data),dtype=np.int64))


def test_engine_mapping_v1_opcode_acceptance_and_injected_occupancy():
    attacker={'direction':0,'timestamp':.1,'payload':b'a','seq':1,'ack':1,'flags':'A'}
    victim={'direction':1,'timestamp':.5,'payload':b'v','seq':2,'ack':1,'flags':'A'}
    raw=[[dict(attacker),dict(victim)] for _ in range(3)]
    extractor=_MappingPreprocessor()
    clean=extractor.transform(raw)
    target=_MappingTarget()
    output=EvaluationEngine(target, _MappingMutator(), UniversalConstraintGatekeeper(),
             preprocessor=extractor, batch_size=3, class_labels=[0,1],
             strict_constraints=True).run(
        encode_normalized32(clean.physical_features,NAMES,None,None),
        np.ones(3,dtype=np.int64),feature_names=NAMES,
        clean_physical=clean.physical_features,raw_traffic=raw,valid_mask=clean.valid_mask)
    assert output.accepted_mask.tolist()==[True,False,False]
    assert output.scored_mask.tolist()==[True,False,False]
    assert target.calls==[3,1]
    assert output.metrics['raw_mapping_v1_sequence_opcode_inserted_packet_count']==1
    assert output.metrics['raw_mapping_v1_verified_accepted_flow_count']==1
    assert output.metrics['asr']==pytest.approx(1/3)


def test_cnn_training_running_moments_exclude_padding():
    import torch
    from models.architectures.cnn import CNN1DNIDS
    torch.manual_seed(7)
    model = CNN1DNIDS(input_dim=120, num_classes=2, sequence_features=6,
                      channels=(3,), dropout=0.)
    model.train()
    x = torch.arange(4*20*6, dtype=torch.float32).reshape(4,20,6)/100
    valid = torch.arange(20)[None,:] < torch.tensor([1,3,19,0])[:,None]
    inputs = x.masked_fill(~valid[:,:,None],0.).transpose(1,2)
    with torch.no_grad():
        conv = model.blocks[0][1](model.blocks[0][0](inputs))
        expected = (conv * valid[:,None,:]).sum(dim=(0,2)) / valid.sum()
        model(x, valid_mask=valid)
        torch.testing.assert_close(model.blocks[0][2].running_mean, .1*expected,atol=1e-6,rtol=1e-6)


def test_cnn_training_padding_values_do_not_contaminate_running_stats():
    import copy
    import torch
    from models.architectures.cnn import CNN1DNIDS
    torch.manual_seed(8)
    first = CNN1DNIDS(input_dim=120,num_classes=2,sequence_features=6,channels=(4,),dropout=0.)
    other = copy.deepcopy(first)
    valid = torch.arange(20)[None,:] < torch.tensor([1,7,20])[:,None]
    clean = torch.randn(3,20,6)
    altered = clean.clone(); altered[~valid] = 1e5
    first.train();other.train()
    a = first(clean,valid_mask=valid)
    b = other(altered,valid_mask=valid)
    torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-6)
    torch.testing.assert_close(first.blocks[0][2].running_mean,other.blocks[0][2].running_mean)
    torch.testing.assert_close(first.blocks[0][2].running_var,other.blocks[0][2].running_var)


@pytest.fixture
def trained_active_pair(monkeypatch, tmp_path):
    """Two independently fitted, synthetic active-dataset classifiers with one split."""
    import torch
    from core.registry import discover_all
    from workflow.train import train_nids_seed
    torch.set_num_threads(1)
    discover_all()
    lengths = [1, 3, 19, 20, 2, 6, 7, 15, 4, 5] * 4
    rows = {'Index':[str(i) for i in range(len(lengths))],
            'LABEL':['benign' if i%2 == 0 else 'attack' for i in range(len(lengths))],
            'FEAT_PAD':[20-n for n in lengths]}
    for name in NAMES:
        sequences=[]
        for i,length in enumerate(lengths):
            values=[]
            for t in range(length):
                value={'PL':float(80+i+t),'IAT':float(t+1)*1e-9,
                       'DIR':0.,'WIN':2048.,'FLG':2.,'TTL':64.}[name]
                values.append(value)
            sequences.append(values)
        rows[name]=sequences
    frame=pd.DataFrame(rows)
    path=tmp_path/'synthetic.parquet'; path.write_bytes(b'controlled synthetic data identity')
    monkeypatch.setattr(pd,'read_parquet',lambda _path:frame.copy())
    artifact=tmp_path/'experiment'
    def config(name):
        return {
            'dataset':{'name':'ciciomt2024','params':{
                'path':str(path),'fields':NAMES,'label_column':'LABEL',
                'id_column':'Index','benign_string':'benign','max_length':20,'strict_feat_pad':True}},
            'model':{'name':name,'requires_flatten':True,
                     'params':{'hidden_dims':[12,8],'dropout':0.},
                     'checkpoint':str(artifact/'checkpoints'/('surrogates' if name=='jmila_surrogate' else 'targets')/name/'none'/'seed{seed}'/'nids.pt'),
                     'training':{'defense_mode':'none','strategy':'pytorch','epochs':1,
                                 'batch_size':10,'lr':.001,'early_stopping_patience':0}},
            'data_split':{'test_fraction':.2,'validation_fraction':.25},
            'experiment_dir':str(artifact),'output_dir':str(tmp_path/'train'/name),
            'detector':{'enabled':False},'budget':{'name':'smoke'},
        }
    surrogate=config('jmila_surrogate'); train_nids_seed(config=surrogate,seed=4,gpu='cpu')
    target=config('mlp'); train_nids_seed(config=target,seed=4,gpu='cpu')
    target['surrogate_model']={
        'enabled':True,'name':'jmila_surrogate','requires_flatten':True,
        'params':{'hidden_dims':[12,8],'dropout':0.},
        'checkpoint':surrogate['model']['checkpoint'],
    }
    target['evaluation']={'attack_access':'transfer','strict_constraints':True,
                          'strict_multiclass':True,'benign_label':0,'batch_size':8}
    return target, surrogate, tmp_path


def test_transformer_gan_stable_training_eval_and_provenance_replay(trained_active_pair):
    """Train in run-A, evaluate in run-B without relocating an artifact."""
    import copy
    import torch
    from core.exceptions import ConfigurationError
    from workflow.train import train_attack_seed
    from workflow.evaluate import evaluate_attack_seed
    cfg, source, directory = trained_active_pair
    checkpoint = directory/'experiment'/'checkpoints'/'generators'/'transformer_gan'/'cpu_smoke'/'seed{seed}.pt'
    cfg['attack']={
        'name':'transformer_gan','variant':'cpu_smoke',
        'model_dim':8,'num_heads':2,'num_layers':1,'noise_dim':4,
        'loss_config':{'adv_loss':'bce','reconstruction_loss':'mse',
                       'reconstruction_weight':.1,'label_smoothing':.1},
        'categorical_schema':{},'learning_rate':.0001,'epochs':1,'batch_size':8,
        'checkpoint':str(checkpoint),'physical_finalizer':'lattice',
        'clip_ranges':{'WIN':[0,65535],'PL':[0,1500],'TTL':[0,255],'IAT':[0,1e6]},
        'immutable_features':['DIR','FLG'],
    }
    cfg['output_dir'] = str(directory/'logs'/'training')
    train_attack_seed(config=cfg,seed=4,gpu='cpu')
    trained_path=directory/'experiment'/'checkpoints'/'generators'/'transformer_gan'/'cpu_smoke'/'seed4.pt'
    assert trained_path.is_file()
    payload = torch.load(trained_path,map_location='cpu',weights_only=True)
    assert payload['training_complete'] is True
    assert payload['artifact_provenance']['source_role']=='surrogate_model'
    assert payload['artifact_provenance']['training_ids_sha256']
    cfg['output_dir'] = str(directory/'logs'/'evaluation')
    metrics = evaluate_attack_seed(config=cfg,seed=4,gpu='cpu')
    assert metrics['full_test_sample_count']==8
    assert not (directory/'logs'/'training'/'checkpoints').exists()
    assert not (directory/'logs'/'evaluation'/'checkpoints').exists()
    bad_cfg=copy.deepcopy(cfg)
    bad_cfg['attack']['loss_config']['reconstruction_weight'] = .2
    with pytest.raises(ConfigurationError,match='(provenance|configuration differs)'):
        evaluate_attack_seed(config=bad_cfg,seed=4,gpu='cpu')
    bad_cfg=copy.deepcopy(cfg)
    bad_cfg['attack']['seed'] = 9  # algorithm-config drift, never silently accepted
    with pytest.raises((ConfigurationError,ValueError,TypeError,FileNotFoundError)):
        evaluate_attack_seed(config=bad_cfg,seed=4,gpu='cpu')
    # A checkpoint with identical configured seed but forged source membership
    # must be rejected before any adversarial target scoring.
    payload['artifact_provenance']['training_ids_sha256'] = '0' * 64
    torch.save(payload, trained_path)
    with pytest.raises(ConfigurationError, match='(provenance|bytes changed)'):
        evaluate_attack_seed(config=cfg,seed=4,gpu='cpu')


def test_stale_detector_exact_state_mismatch(trained_active_pair):
    """Same held-out split and model seed are not sufficient detector identity."""
    import torch
    import copy
    from core.exceptions import ConfigurationError
    from core.registry import ATTACKS
    from core.provenance import frozen_model_state_sha256
    from workflow.train import train_nids_seed
    from workflow.evaluate import evaluate_attack_seed
    from runtime.factory import _build_model
    target, surrogate, directory = trained_active_pair
    # Immutability prohibits retroactively changing a trained model's detector.
    # Fit both independent classifiers in a distinct experiment version.
    other_experiment = directory / 'detector_experiment'
    surrogate = copy.deepcopy(surrogate)
    target = copy.deepcopy(target)
    surrogate['experiment_dir'] = str(other_experiment)
    target['experiment_dir'] = str(other_experiment)
    surrogate['model']['checkpoint'] = str(other_experiment/'checkpoints'/'surrogates'/'jmila_surrogate'/'none'/'seed{seed}'/'nids.pt')
    target['model']['checkpoint'] = str(other_experiment/'checkpoints'/'targets'/'mlp'/'none'/'seed{seed}'/'nids.pt')
    target['surrogate_model']['checkpoint'] = surrogate['model']['checkpoint']
    train_nids_seed(config=surrogate,seed=4,gpu='cpu')
    target['detector']={'enabled':True,'name':'mahalanobis',
                        'params':{'covariance_ridge':1e-5,'score_batch_size':16}}
    train_nids_seed(config=target,seed=4,gpu='cpu')

    from attacks.base import FeatureSpaceAttack
    class Identity(FeatureSpaceAttack):
        def generate(self, x, y, **kwargs):
            return AttackResult(adversarial=np.array(x,copy=True),feature_names=self.feature_names)
    ATTACKS.register('audit_identity',Identity)
    target['attack']={'name':'audit_identity','immutable_features':['DIR','FLG']}
    target['evaluation']['attack_access']='model_independent'
    target['surrogate_model']=None
    metrics=evaluate_attack_seed(config=target,seed=4,gpu='cpu')
    assert any(key.startswith('detector_') for key in metrics)

    checkpoint=Path(target['model']['checkpoint'].format(seed=4))
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    tensor=next(iter(payload['model_state'].values()))
    with torch.no_grad(): tensor.add_(.25)
    wrapper=_build_model(target['model'],(2,*payload['input_shape']),
                         device=torch.device('cpu'),num_classes=2,seed=4)
    wrapper.model.load_state_dict(payload['model_state'])
    payload['model_state_sha256']=frozen_model_state_sha256(wrapper)
    torch.save(payload,checkpoint)
    with pytest.raises(ConfigurationError,match='(bytes changed|exact frozen target state)'):
        evaluate_attack_seed(config=target,seed=4,gpu='cpu')


def test_asr_undefined_when_no_initially_correct_malicious_attempts():
    from attacks.base import FeatureSpaceAttack

    class Identity(FeatureSpaceAttack):
        def generate(self, x, y, **kwargs):
            return AttackResult(adversarial=np.array(x, copy=True),
                                feature_names=self.feature_names)

    class AlwaysBenign:
        def predict(self, x, **kwargs):
            return np.zeros(len(x), dtype=np.int64)

    physical = np.array([[100., 1e-240, 0., 2048., 2., 64.]], dtype=np.float64)
    target = AlwaysBenign()
    attack = Identity(feature_names=NAMES)
    stats = SimpleNamespace(mean=np.zeros(6,dtype=np.float32),
                            std=np.ones(6,dtype=np.float32))
    output = EvaluationEngine(target, attack, UniversalConstraintGatekeeper(),
                              target_normalization=stats, attack_normalization=stats,
                              class_labels=(0, 1)).run(
        encode_normalized32(physical, NAMES, None, None),
        np.array([1]), feature_names=NAMES, clean_physical=physical)
    assert output.metrics['attack_eligible_sample_count'] == 0
    assert np.isnan(output.metrics['asr'])
    assert np.isnan(output.metrics['asr_class_1'])
    assert np.isnan(output.metrics['asr_conditional_on_feasibility'])


def test_generator_provenance_replay_rejects_membership_and_schema_changes():
    from copy import deepcopy
    from core.exceptions import ConfigurationError
    from attacks.provenance import (
        generator_artifact_provenance,
        verify_generator_artifact_provenance,
    )
    manifest = {'identity': {'source_hash': 'source1', 'transformation': {'max_length': 20}},
                'train_ids': ['a', 'b'], 'validation_ids': ['c'], 'test_ids': ['d']}
    def identity(m=manifest, names=NAMES):
        return generator_artifact_provenance(
            manifest=m, source_state_sha256='1'*64,
            source_checkpoint_sha256='2'*64, source_role='surrogate_model',
            attack_config={'name':'transformer_gan','epochs':1}, seed=4,
            input_shape=(20,6), feature_names=names,
            class_mapping={'benign':0,'attack':1}, access_mode='transfer')
    baseline = identity()
    verify_generator_artifact_provenance({'artifact_provenance': baseline}, baseline)
    changed = deepcopy(manifest)
    changed['train_ids'] = ['a', 'x']
    with pytest.raises(ConfigurationError, match='provenance'):
        verify_generator_artifact_provenance({'artifact_provenance':baseline}, identity(m=changed))
    with pytest.raises(ConfigurationError, match='provenance'):
        verify_generator_artifact_provenance({'artifact_provenance':baseline},
                                             identity(names=('IAT', 'PL', 'DIR', 'WIN', 'FLG', 'TTL')))
    with pytest.raises(ConfigurationError, match='provenance'):
        verify_generator_artifact_provenance({'artifact_provenance':baseline}, None)


def test_nids_gan_train_publish_and_evaluate_on_registered_surrogate(trained_active_pair):
    """Exercise the actual offline entrypoint, including immutable artifact registry."""
    from workflow.train import train_attack_seed
    from workflow.evaluate import evaluate_attack_seed
    from runtime.experiment import ExperimentStore
    import copy
    import torch

    torch.set_num_threads(1)
    target, _, directory = trained_active_pair
    config = copy.deepcopy(target)
    config['output_dir'] = str(directory / 'nids_gan_train_logs')
    config['attack'] = {
        'name': 'nids_gan', 'variant': 'tiny_cpu',
        'params': {
            'epsilon': .3, 'target_label': 0, 'hidden_dim': 8, 'depth': 1,
            'epochs': 1, 'batch_size': 4, 'critic_steps': 1,
            'checkpoint': str(directory / 'experiment' / 'checkpoints' /
                              'generators' / 'nids_gan' / 'tiny_cpu' / 'seed{seed}.pt'),
        },
        'immutable_features': ['DIR', 'FLG'],
    }
    summary = train_attack_seed(config=config, seed=4, gpu='cpu')
    assert summary['training_steps'] > 0
    store = ExperimentStore(directory / 'experiment', dataset='ciciomt2024')
    checkpoint = store.generator_path('nids_gan', 'tiny_cpu', 4)
    assert checkpoint.is_file()
    store.require('generator', checkpoint, seed=4, configuration=config['attack'])
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert payload['artifact_provenance']['source_role'] == 'surrogate_model'
    assert payload['artifact_provenance']['training_ids_sha256']
    config['output_dir'] = str(directory / 'nids_gan_eval_logs')
    result = evaluate_attack_seed(config=config, seed=4, gpu='cpu')
    assert result['full_test_sample_count'] == 8
    assert result['attack_eligible_sample_count'] >= 0
    assert store.require('generator', checkpoint, seed=4, configuration=config['attack'])


def test_nids_gan_sequence_surrogate_training_uses_real_packet_masks(
    trained_active_pair, monkeypatch,
):
    """Surrogate may be a masked LSTM even when the target uses flat inputs."""
    import copy
    import torch
    from models.wrapper import PyTorchModelWrapper
    from workflow.train import train_nids_seed, train_attack_seed
    from workflow.evaluate import evaluate_attack_seed
    from runtime.experiment import ExperimentStore

    torch.set_num_threads(1)
    target, _, directory = trained_active_pair
    config = copy.deepcopy(target)
    root = directory / 'experiment'
    surrogate = copy.deepcopy(config)
    surrogate['model'] = {
        'name': 'lstm', 'requires_flatten': False, 'artifact_role': 'surrogates',
        'params': {'hidden_dim': 6, 'layers': 1, 'dropout': 0.0},
        'checkpoint': str(root / 'checkpoints' / 'surrogates' / 'lstm' /
                          'none' / 'seed{seed}' / 'nids.pt'),
        'training': {'strategy': 'pytorch', 'defense_mode': 'none',
                     'epochs': 1, 'batch_size': 10, 'lr': .001,
                     'early_stopping_patience': 0},
    }
    surrogate['output_dir'] = str(directory / 'train_sequence_surrogate')
    train_nids_seed(config=surrogate, seed=4, gpu='cpu')
    config['surrogate_model'] = {
        key: value for key, value in surrogate['model'].items() if key != 'training'
    }
    config['output_dir'] = str(directory / 'nids_gan_seq_logs')
    config['attack'] = {
        'name': 'nids_gan', 'variant': 'tiny_sequence_cpu',
        'params': {'epsilon': .3, 'target_label': 0, 'hidden_dim': 8,
                   'depth': 1, 'epochs': 1, 'batch_size': 4,
                   'critic_steps': 1,
                   'checkpoint': str(root / 'checkpoints' / 'generators' /
                                     'nids_gan' / 'tiny_sequence_cpu' / 'seed{seed}.pt')},
    }
    observed = []
    original = PyTorchModelWrapper.forward_differentiable
    def observed_forward(self, x, valid_mask=None):
        assert valid_mask is not None, 'Sequence GAN surrogate loss dropped valid_mask'
        assert valid_mask.shape == (len(x), 20)
        observed.append(valid_mask.detach().cpu().numpy().copy())
        return original(self, x, valid_mask=valid_mask)
    monkeypatch.setattr(PyTorchModelWrapper, 'forward_differentiable', observed_forward)
    stats = train_attack_seed(config=config, seed=4, gpu='cpu')
    assert stats['training_steps'] > 0 and observed
    assert any((~mask).any() for mask in observed)
    config['output_dir'] = str(directory / 'nids_gan_sequence_eval')
    result = evaluate_attack_seed(config=config, seed=4, gpu='cpu')
    assert result['full_test_sample_count'] == 8
    store = ExperimentStore(root, dataset='ciciomt2024')
    store.require('generator', store.generator_path('nids_gan', 'tiny_sequence_cpu', 4),
                  seed=4, configuration=config['attack'])


def test_defense_comparison_real_cpu_train_evaluate_round_trip(trained_active_pair):
    """Paired defense reporting operates on two different learned target states."""
    import copy
    from scripts.paired_compare import compare_run_dirs
    from workflow.train import train_nids_seed
    from workflow.evaluate import evaluate_attack_seed

    target, _, directory = trained_active_pair
    baseline = copy.deepcopy(target)
    baseline['output_dir'] = str(directory / 'baseline_attack_eval')
    baseline['evaluation']['comparable_budget_id'] = 'paired_cpu_pgd_v1'
    baseline['attack'] = {
        'name': 'pgd', 'epsilon': .01, 'alpha': .005, 'steps': 1,
        'targeted': True, 'target_label': 0, 'immutable_features': ['DIR','FLG'],
    }
    evaluate_attack_seed(config=baseline, seed=4, gpu='cpu')

    defended = copy.deepcopy(baseline)
    defended['model']['training'].update({
        'defense_mode': 'pgd', 'pgd_steps': 1, 'pgd_epsilon': .01,
        'pgd_alpha': .005,
    })
    defended['model']['checkpoint'] = str(
        directory / 'experiment' / 'checkpoints' / 'targets' / 'mlp' / 'pgd'
        / 'seed{seed}' / 'nids.pt'
    )
    defended['output_dir'] = str(directory / 'defended_target_training')
    train_nids_seed(config=defended, seed=4, gpu='cpu')
    defended['output_dir'] = str(directory / 'defended_target_eval')
    evaluate_attack_seed(config=defended, seed=4, gpu='cpu')
    result = compare_run_dirs(
        directory / 'baseline_attack_eval', directory / 'defended_target_eval',
        mode='defense', replicates=10,
    )
    assert result['status'] == 'verified_paired_defense'
    assert len(result['per_seed']) == 1
    assert result['per_seed'][0]['eligible_left'] >= 0
    assert result['per_seed'][0]['eligible_right'] >= 0
    assert result['inference']['status'] == 'descriptive_repeated_splits'


def test_detector_fit_config_mismatch_fails_and_scorer_batch_change_is_reported(trained_active_pair):
    """A matching registered detector cannot silently override the requested fit regime."""
    import copy
    import json
    from core.exceptions import ConfigurationError
    from core.registry import ATTACKS
    from attacks.base import FeatureSpaceAttack
    from workflow.train import train_nids_seed
    from workflow.evaluate import evaluate_attack_seed

    target, surrogate, directory = trained_active_pair
    experiment = directory / 'detector_configuration_experiment'
    target, surrogate = copy.deepcopy(target), copy.deepcopy(surrogate)
    for cfg in (target, surrogate):
        cfg['experiment_dir'] = str(experiment)
        role = 'surrogates' if cfg['model']['name'] == 'jmila_surrogate' else 'targets'
        cfg['model']['checkpoint'] = str(
            experiment / 'checkpoints' / role / cfg['model']['name'] /
            'none' / 'seed{seed}' / 'nids.pt'
        )
    train_nids_seed(config=surrogate, seed=4, gpu='cpu')
    target['detector'] = {
        'enabled': True, 'name': 'mahalanobis',
        'params': {'covariance_ridge': .02, 'score_batch_size': 17},
    }
    train_nids_seed(config=target, seed=4, gpu='cpu')

    class IdentityForDetector(FeatureSpaceAttack):
        def generate(self, x, y, **kwargs):
            return AttackResult(adversarial=np.array(x, copy=True),
                                feature_names=self.feature_names)

    ATTACKS.register('detector_config_identity_probe', IdentityForDetector)
    target['attack'] = {'name': 'detector_config_identity_probe',
                        'immutable_features': ['DIR', 'FLG']}
    target['evaluation']['attack_access'] = 'model_independent'
    target['surrogate_model'] = None
    target['output_dir'] = str(directory / 'detector_config_eval_a')

    wrong_fit = copy.deepcopy(target)
    wrong_fit['detector']['params']['covariance_ridge'] = .9
    with pytest.raises(ConfigurationError, match='covariance_ridge'):
        evaluate_attack_seed(config=wrong_fit, seed=4, gpu='cpu')

    evaluate_attack_seed(config=target, seed=4, gpu='cpu')
    a = np.load(directory / 'detector_config_eval_a/per_seed/detector_scores/detector_scores_seed4.npz')
    with a:
        clean_a, adv_a = a['clean_scores'].copy(), a['adversarial_scores'].copy()
    updated_batch = copy.deepcopy(target)
    updated_batch['detector']['params']['score_batch_size'] = 3
    updated_batch['output_dir'] = str(directory / 'detector_config_eval_b')
    evaluate_attack_seed(config=updated_batch, seed=4, gpu='cpu')
    b = np.load(directory / 'detector_config_eval_b/per_seed/detector_scores/detector_scores_seed4.npz')
    with b:
        np.testing.assert_allclose(b['clean_scores'], clean_a, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(b['adversarial_scores'], adv_a, atol=1e-5, rtol=1e-5,
                                   equal_nan=True)
    report = json.loads((directory / 'detector_config_eval_b/per_seed/evaluate_seed_4.json').read_text())
    detector_info = report['protocol']['detector_artifact']
    assert detector_info['checkpoint_sha256'] and len(detector_info['checkpoint_sha256']) == 64
    assert detector_info['fitted_params']['covariance_ridge'] == pytest.approx(.02)
    assert detector_info['scoring_params']['score_batch_size'] == 3
