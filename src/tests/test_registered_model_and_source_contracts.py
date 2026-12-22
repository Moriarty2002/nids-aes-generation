"""Model masking, class-label admission, and registered source fixtures."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from attacks.base import AttackResult, ProblemSpaceAttack
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.exceptions import ConfigurationError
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


class _ForbiddenRawAttack(ProblemSpaceAttack):
    def generate_raw(self, traffic, y, **kwargs):
        raise AssertionError('No native execution allowed')


def test_engine_denies_raw_evaluation_before_model_or_native_access():
    class Forbidden:
        def __getattr__(self, name):
            raise AssertionError('Unexpected access: ' + name)
    attack = _ForbiddenRawAttack()
    with pytest.raises(ConfigurationError, match='PROBLEM_SPACE_HOLD'):
        EvaluationEngine(Forbidden(), attack, Forbidden())
    # Also cover a direct run that bypasses construction, without accessing data.
    engine = object.__new__(EvaluationEngine)
    with pytest.raises(ConfigurationError, match='PROBLEM_SPACE_HOLD'):
        engine.run(Forbidden(), Forbidden(), feature_names=('other',), raw_traffic=Forbidden())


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
def unregistered_pair(monkeypatch, tmp_path):
    """Classifier fixtures with no packet-source registration for negative admission tests."""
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


@pytest.fixture
def trained_active_pair(tmp_path):
    """Independently fitted classifiers over a small, source-attested corpus."""
    from core.registry import discover_all
    from runtime.experiment import ExperimentStore
    from workflow.split_artifacts import prepare_split_seeds
    from workflow.train import train_nids_seed
    from test_ciciomt2024_curated_source import make_training_miniature

    discover_all()
    for collection, options, _, _ in make_training_miniature(
            tmp_path / 'collection', ('benign', 'attack'), 20):
        store = ExperimentStore(tmp_path / 'experiment', dataset='ciciomt2024', create=True)

        def configuration(name, role):
            return {
                'dataset': {'name': 'ciciomt2024', 'params': dict(options,
                    collection_root=str(collection), split_seed=None, fields=list(NAMES))},
                'model': {'name': name, 'requires_flatten': True,
                          'params': {'hidden_dims': [12, 8], 'dropout': 0.},
                          'checkpoint': str(store.root / 'checkpoints' / role / name / 'none' / 'seed{seed}' / 'nids.pt'),
                          'training': {'defense_mode': 'none', 'strategy': 'pytorch', 'epochs': 1,
                                       'batch_size': 10, 'lr': .001, 'early_stopping_patience': 0}},
                'data_split': {'test_fraction': .2, 'validation_fraction': .2},
                'experiment_dir': str(store.root), 'output_dir': str(tmp_path / 'train' / name),
                'detector': {'enabled': False}, 'budget': {'name': 'smoke'},
            }

        surrogate = configuration('jmila_surrogate', 'surrogates')
        target = configuration('mlp', 'targets')
        prepare_split_seeds(store, target, [4, 5])
        train_nids_seed(config=surrogate, seed=4, gpu='cpu')
        train_nids_seed(config=target, seed=4, gpu='cpu')
        target['surrogate_model'] = {**surrogate['model'], 'enabled': True}
        target['evaluation'] = {'attack_access': 'transfer', 'strict_constraints': True,
                                'strict_multiclass': True, 'benign_label': 0, 'batch_size': 8}
        yield target, surrogate, tmp_path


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
