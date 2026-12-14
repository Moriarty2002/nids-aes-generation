"""Registered synthetic defense lifecycles; no genuine corpus or raw bridge claims."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from defenses.lee_contract import POLICIES
import torch

from core.dual_representation import encode_normalized32
from core.provenance import _digest_strings, _file_sha256
from models.wrapper import PyTorchModelWrapper, SklearnModelWrapper
from test_post_audit import trained_active_pair

NAMES = ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')


def empirical_config(config, directory):
    cfg = copy.deepcopy(config)
    cfg['seed_roles'] = dict(split=4, target=7, surrogate=11, attack=13)
    cfg['model'] = dict(name='random_forest', requires_flatten=True,
        params=dict(n_estimators=4, n_jobs=1),
        checkpoint=str(directory/'experiment'/'checkpoints'/'targets'/'random_forest'/'empirical_at'/'seed{seed}'/'nids.pt'),
        training=dict(strategy='sklearn', defense_mode='empirical_at', empirical_at=dict(
            surrogate=dict(name='jmila_surrogate', requires_flatten=True,
                params=dict(hidden_dims=[8, 4], dropout=0.),
                training=dict(epochs=1, batch_size=8, lr=.001, defense_mode='none')),
            attack=dict(name='trades', steps=2, epsilon=.01, alpha=.005,
                physical_finalizer='lattice', immutable_features=['DIR','FLG']),
            augmentation=dict(ratio=1., batch_size=4, filter_realizable=True))))
    cfg['output_dir'] = str(directory/'empirical_f4')
    return cfg


@pytest.mark.parametrize('mode', ['pgd', 'trades'])
def test_registered_robust_training_uses_train_and_clean_validation_only(trained_active_pair, monkeypatch, mode):
    from workflow.train import train_nids_seed
    from defenses import robust_optimization as r
    cfg, _, directory = trained_active_pair
    cfg = copy.deepcopy(cfg)
    cfg['seed_roles'] = dict(split=4, target=7, surrogate=4, attack=13)
    cfg['model']['checkpoint'] = str(directory/'experiment'/'checkpoints'/'targets'/'mlp'/mode/'seed{seed}'/'nids.pt')
    cfg['model']['training'].update(defense_mode=mode, epochs=2, pgd_steps=2,
        pgd_epsilon=.02, pgd_alpha=.01, trades_beta=2., early_stopping_patience=1,
        early_stopping_monitor='val_loss')
    observed = {}; batches = []
    fit = PyTorchModelWrapper.fit
    def observe_fit(self, train_loader, validation_loader, *a, **kw):
        observed['train'] = tuple(t.clone() for t in train_loader.dataset.tensors)
        observed['validation'] = tuple(t.clone() for t in validation_loader.dataset.tensors)
        return fit(self, train_loader, validation_loader, *a, **kw)
    monkeypatch.setattr(PyTorchModelWrapper, 'fit', observe_fit)
    proposal = r._pgd_delta if mode == 'pgd' else r._trades_loss_and_logits
    def observe_proposal(*a, **kw):
        assert kw['valid_mask'] is not None
        batches.append(kw['valid_mask'].detach().cpu().numpy().copy())
        return proposal(*a, **kw)
    monkeypatch.setattr(r, '_pgd_delta' if mode == 'pgd' else '_trades_loss_and_logits', observe_proposal)
    result = train_nids_seed(config=cfg, seed=7, gpu='cpu')
    path = Path(cfg['model']['checkpoint'].format(seed=7))
    saved = torch.load(path, weights_only=False)
    manifest = json.loads((path.parent/'split_manifest.json').read_text())
    from data.ciciomt2024 import SequenceParquetDataset
    dataset = SequenceParquetDataset(**cfg['dataset']['params'])
    physical, _ = dataset.raw_arrays()
    positions = {str(s): i for i, s in enumerate(dataset.sample_ids)}
    for role in ('train', 'validation'):
        idx = [positions[s] for s in manifest[role+'_ids']]
        expected = encode_normalized32(physical[idx], NAMES, saved['normalization_mean'], saved['normalization_std'])
        expected = expected.reshape(observed[role][0].shape)
        np.testing.assert_array_equal(observed[role][0].numpy(), expected)
        if len(observed[role]) == 3:
            np.testing.assert_array_equal(observed[role][2].numpy(), dataset.valid_mask[idx])
    assert set(manifest['train_ids']).isdisjoint(manifest['test_ids'])
    assert batches and sum(map(len, batches)) >= len(manifest['train_ids'])
    assert saved['defense_mode'] == mode and saved['seed_roles']['split'] == 4
    assert result['defense_mode_'+mode] == 1


@pytest.mark.parametrize('malformed', [False, True])
def test_registered_empirical_admission_membership_provenance_and_actual_costs(trained_active_pair, monkeypatch, malformed):
    from attacks.base import AttackResult
    from attacks.feature_space.trades import TRADESAttack
    from workflow.train import train_nids_seed
    from defenses import empirical_at as eat
    cfg, _, directory = trained_active_pair
    cfg = empirical_config(cfg, directory)
    observed = {}; selected = []; accepted = []; costs = []
    fit_source = eat.train_classifier
    def source_fit(wrapper, train, validation, **kw):
        observed['source_wrapper'] = wrapper
        observed['source_train'] = tuple(t.clone() for t in train.dataset.tensors)
        observed['source_val'] = tuple(t.clone() for t in validation.dataset.tensors)
        return fit_source(wrapper, train, validation, **kw)
    monkeypatch.setattr(eat, 'train_classifier', source_fit)
    fit_target = SklearnModelWrapper.fit
    def target_fit(self, train, validation, *a, **kw):
        observed['target_train'] = train.dataset.tensors[0].numpy().copy()
        observed['target_labels'] = train.dataset.tensors[1].numpy().copy()
        observed['target_val'] = validation.dataset.tensors[0].numpy().copy()
        return fit_target(self, train, validation, *a, **kw)
    monkeypatch.setattr(SklearnModelWrapper, 'fit', target_fit)
    original_generate = TRADESAttack.generate
    def generate(self, x, y, **kw):
        assert self.model is observed['source_wrapper']
        pristine = kw['_clean_authoritative_physical']
        before = pristine.copy()
        assert pristine.dtype == np.float64 and kw['valid_mask'].shape == (len(x), 20)
        selected.extend(np.asarray(x).copy())
        if not malformed:
            result = original_generate(self, x, y, **kw)
        else:
            # Deliberately bypass attack finalization: independent admission must
            # reject lying/malformed plugins before sklearn receives their rows.
            self.model.predict(x, valid_mask=kw['valid_mask'])
            variable = torch.as_tensor(x).clone().requires_grad_()
            self.model.forward_differentiable(variable, valid_mask=kw['valid_mask']).sum().backward()
            physical = pristine.copy().reshape(len(x), 20, 6)
            if len(x) > 1: physical[1, 0, 1] = -1.
            if len(x) > 2: physical[2, 0, 1] += 1000.
            if len(x) > 3:
                padded = np.flatnonzero(~kw['valid_mask'][3])
                if len(padded): physical[3, padded[0], 0] = 1.
                else: physical[3, 0, 4] = 3.
            physical = physical.reshape(pristine.shape)
            normalized = encode_normalized32(physical, NAMES, kw['normalization_mean'], kw['normalization_std'])
            result = AttackResult(adversarial=normalized, authoritative_physical=physical,
                intrinsic_feasible_mask=np.ones(len(x), dtype=bool), feature_names=NAMES)
        np.testing.assert_array_equal(pristine.view('u8'), before.view('u8'))
        return result
    monkeypatch.setattr(TRADESAttack, 'generate', generate)
    validate = eat.UniversalConstraintGatekeeper.validate
    def gate(self, x, *a, **kw):
        assert self.strict, 'EAT declaration must match mandatory accepted-only admission'
        result = validate(self, x, *a, **kw)
        accepted.extend(np.asarray(x)[result.accepted].copy())
        return result
    monkeypatch.setattr(eat.UniversalConstraintGatekeeper, 'validate', gate)
    from core.query_meter import ModelQueryMeter
    original_exit = ModelQueryMeter.__exit__
    def meter_exit(self, *a):
        if self.wrapper is observed.get('source_wrapper'):
            costs.append(copy.deepcopy(self.counts))
        return original_exit(self, *a)
    monkeypatch.setattr(ModelQueryMeter, '__exit__', meter_exit)
    result = train_nids_seed(config=cfg, seed=7, gpu='cpu')
    target = Path(cfg['model']['checkpoint'].format(seed=7))
    manifest = json.loads((target.parent/'split_manifest.json').read_text())
    source = torch.load(target.parent/'empirical_at_surrogate'/'nids.pt', weights_only=False)
    assert source['training_sample_ids'] == manifest['train_ids']
    assert source['validation_sample_ids'] == manifest['validation_ids']
    assert source['split_manifest_sha256'] == torch.load(target, weights_only=False)['split_manifest_sha256']
    assert source['seed_roles'] == dict(split=4, target=7, surrogate=11, attack=13)
    assert source['class_mapping'] and source['dataset_identity'] == manifest['identity']
    assert source['normalization_version']
    assert source['feature_names'] == list(NAMES)
    source_train = observed['source_train'][0].numpy()
    assert all(any(np.array_equal(row, other) for other in source_train) for row in selected)
    assert len(observed['target_train']) == len(manifest['train_ids']) + len(accepted)
    np.testing.assert_array_equal(observed['target_labels'][:len(manifest['train_ids'])],
        observed['source_train'][1].numpy())
    assert np.all(observed['target_labels'][len(manifest['train_ids']):] == 1)
    if accepted:
        np.testing.assert_array_equal(observed['target_train'][len(manifest['train_ids']):], np.asarray(accepted))
    np.testing.assert_array_equal(observed['target_val'], observed['source_val'][0].numpy())
    assert result['eat_samples_generated'] == len(selected)
    assert result['eat_samples_realizable'] == len(accepted)
    if malformed: assert 0 < len(accepted) < len(selected)
    assert costs and sum(c.inference_records for c in costs) == result['eat_surrogate_generation_inference_records']
    assert sum(c.gradient_forward_records for c in costs) == result['eat_surrogate_generation_gradient_forward_records']
    evidence = json.loads((target.parent/'empirical_at_provenance.json').read_text())
    assert evidence['surrogate_checkpoint_sha256'] == _file_sha256(target.parent/'empirical_at_surrogate'/'nids.pt')
    assert evidence['selected_sample_ids']
    assert set(evidence['selected_sample_ids']).issubset(manifest['train_ids'])
    assert len(evidence['surrogate_inference_costs']) == len(evidence['selected_sample_ids'])
    assert sum(evidence['surrogate_inference_costs']) == result['eat_surrogate_generation_inference_records']
    assert sum(evidence['surrogate_gradient_forward_costs']) == result['eat_surrogate_generation_gradient_forward_records']


@pytest.mark.parametrize('magnitude', [0., .001])
def test_registered_lee_fit_validation_reload_and_frozen_feature_isolation(trained_active_pair, monkeypatch, magnitude):
    from workflow.calibrate_detector import calibrate_detector_seed
    from workflow.evaluate import evaluate_attack_seed
    from runtime.experiment import ExperimentStore
    from attacks.feature_space.fgsm import FGSMAttack
    cfg, _, directory = trained_active_pair
    cfg = copy.deepcopy(cfg)
    cfg['dataset'].update(immutable_features=['DIR','FLG'], clip_ranges=dict(PL=[0,1500], IAT=[0,1e6], WIN=[0,65535], TTL=[0,255]))
    cfg['detector'] = dict(enabled=True, name='mahalanobis_multilayer_val_calibrated',
        params=dict(covariance_ridge=.01, score_batch_size=3, preprocessing_magnitude=magnitude), **POLICIES)
    generating = []; endpoints = []
    extraction = PyTorchModelWrapper.extract_intermediate_features
    def observed_extract(self, *a, **kw):
        assert not generating, 'Frozen target intermediates must never feed attack construction'
        endpoints.append(len(a[0]))
        return extraction(self, *a, **kw)
    monkeypatch.setattr(PyTorchModelWrapper, 'extract_intermediate_features', observed_extract)
    original = FGSMAttack.generate
    def generate(self, *a, **kw):
        generating.append(True)
        try: return original(self, *a, **kw)
        finally: generating.pop()
    monkeypatch.setattr(FGSMAttack, 'generate', generate)
    result = calibrate_detector_seed(config=cfg, seed=4, gpu='cpu')
    store = ExperimentStore(cfg['experiment_dir'], dataset='ciciomt2024')
    target = store.model_path('mlp', 'none', 4)
    state = torch.load(store.detector_path(target), weights_only=False)
    manifest = json.loads((target.parent/'split_manifest.json').read_text())
    assert state['train_membership_sha256'] == _digest_strings(manifest['train_ids'])
    assert state['validation_membership_sha256'] == _digest_strings(manifest['validation_ids'])
    assert result['lee_train_sample_count'] == len(manifest['train_ids'])
    assert result['lee_validation_sample_count'] == len(manifest['validation_ids'])
    assert endpoints and state['detector_only']
    cfg['attack'] = dict(name='fgsm', epsilon=.01, targeted=True, target_label=0,
        immutable_features=['DIR','FLG'], physical_finalizer='lattice', clip_ranges=cfg['dataset']['clip_ranges'])
    cfg['output_dir'] = str(directory/'f4_lee_evaluate')
    metrics = evaluate_attack_seed(config=cfg, seed=4, gpu='cpu')
    assert metrics['full_test_sample_count'] == len(manifest['test_ids'])
    assert 'detection_auroc' in metrics
    assert metrics['target_detector_clean_gradient_forward_records'] == (len(manifest['test_ids'])*2 if magnitude else 0)


def test_f4_inventory_separates_original_multilayer_and_single_layer_diagnostic():
    import csv
    path = Path(__file__).resolve().parents[1]/'attacks'/'PRIMARY_METHOD_FIDELITY.csv'
    rows = {r['method']: r for r in csv.DictReader(path.open())}
    assert rows['mahalanobis']['fidelity_label'] == 'diagnostic_only'
    assert rows['mahalanobis_multilayer_val_calibrated']['publication_role'] == 'defense_only'


def test_lee_registered_identical_target_weights_are_not_an_independent_source(trained_active_pair):
    from workflow.train import train_nids_seed
    from workflow.calibrate_detector import calibrate_detector_seed
    from core.exceptions import ConfigurationError
    cfg, _, directory = trained_active_pair
    cfg = copy.deepcopy(cfg)
    source = copy.deepcopy(cfg)
    source['model']['artifact_role'] = 'surrogates'
    source['model']['checkpoint'] = str(directory/'experiment'/'checkpoints'/'surrogates'/'mlp'/'none'/'seed{seed}'/'nids.pt')
    source['output_dir'] = str(directory/'identical_source_fit')
    train_nids_seed(config=source, seed=4, gpu='cpu')
    target_state = torch.load(Path(cfg['model']['checkpoint'].format(seed=4)), weights_only=False)
    source_state = torch.load(Path(source['model']['checkpoint'].format(seed=4)), weights_only=False)
    assert source_state['model_state_sha256'] == target_state['model_state_sha256']
    cfg['surrogate_model'] = {**source['model'], 'enabled': True}
    cfg['dataset'].update(immutable_features=['DIR','FLG'], clip_ranges=dict(PL=[0,1500], IAT=[0,1e6], WIN=[0,65535], TTL=[0,255]))
    cfg['detector'] = dict(enabled=True, name='mahalanobis_multilayer_val_calibrated',
        params=dict(covariance_ridge=.01, score_batch_size=4), **POLICIES)
    with pytest.raises(ConfigurationError, match='independent|identical'):
        calibrate_detector_seed(config=cfg, seed=4, gpu='cpu')


@pytest.mark.parametrize('corruption', ['duplicate_ids', 'overlap', 'test_as_train', 'feature_order', 'physical32', 'missing_mask'])
def test_empirical_unregistered_membership_rejected_before_source_fit(tmp_path, corruption):
    from defenses.empirical_at import _run_empirical_at
    from core.exceptions import ConfigurationError
    from types import SimpleNamespace
    ids = ('a','b','c','d')
    manifest = dict(train_ids=['a','b'], validation_ids=['c'], test_ids=['d'],
        identity=dict(feature_names=list(NAMES), sample_ids_sha256=_digest_strings(ids)))
    args = dict(eat_cfg={}, x_tensor=torch.ones(4, 120), y_np=np.array([0,1,0,1]),
        train_idx=np.array([0,1]), val_idx=np.array([2]), valid_mask_full=np.ones((4,20), bool),
        feature_names=NAMES, normalization=SimpleNamespace(mean=np.zeros(6), std=np.ones(6)),
        num_classes=2, device=torch.device('cpu'), seed=7, checkpoint_dir=tmp_path,
        logger=None, x_physical=np.ones((4,120), np.float64), sample_ids=ids,
        split_manifest=manifest, class_mapping=dict(benign=0, attack=1),
        seed_roles=dict(split=4, target=7, surrogate=11, attack=13))
    if corruption == 'duplicate_ids': args['sample_ids'] = ('a','a','c','d')
    elif corruption == 'overlap': manifest['validation_ids'] = ['b']
    elif corruption == 'test_as_train': args['train_idx'] = np.array([0,3])
    elif corruption == 'feature_order': manifest['identity']['feature_names'] = list(reversed(NAMES))
    elif corruption == 'physical32': args['x_physical'] = args['x_physical'].astype(np.float32)
    else: args['valid_mask_full'] = None
    with pytest.raises(ConfigurationError): _run_empirical_at(**args)
    assert not list(tmp_path.iterdir())


def test_empirical_tiny_physical_truth_survives_source_augmentation(trained_active_pair, monkeypatch):
    import pandas as pd
    from attacks.feature_space.trades import TRADESAttack
    from workflow.train import train_nids_seed
    cfg, _, directory = trained_active_pair
    cfg = empirical_config(cfg, directory)
    reader = pd.read_parquet
    def tiny_reader(path):
        frame = reader(path)
        frame['IAT'] = [[(t+1)*1e-210 for t in range(len(seq))] for seq in frame['IAT']]
        return frame
    monkeypatch.setattr(pd, 'read_parquet', tiny_reader)
    generate = TRADESAttack.generate; seen = []
    def observe(self, x, y, **kw):
        physical = kw['_clean_authoritative_physical'].copy().reshape(len(x),20,6)
        assert np.all(physical[:,0,1] == 1e-210)
        result = generate(self, x, y, **kw)
        untouched = ~kw['valid_mask']
        np.testing.assert_array_equal(result.authoritative_physical.reshape(physical.shape)[untouched].view('u8'),
            physical[untouched].view('u8'))
        np.testing.assert_array_equal(kw['_clean_authoritative_physical'].reshape(physical.shape).view('u8'), physical.view('u8'))
        seen.append(len(x)); return result
    monkeypatch.setattr(TRADESAttack, 'generate', observe)
    result = train_nids_seed(config=cfg, seed=7, gpu='cpu')
    assert sum(seen) == result['eat_samples_generated'] > 0


@pytest.mark.parametrize('kind', ['poison_baseline', 'adaptive_queries'])
def test_empirical_cannot_redefine_pristine_truth_or_invent_record_costs(trained_active_pair, monkeypatch, kind):
    from attacks.base import AttackResult
    from attacks.feature_space.trades import TRADESAttack
    from core.exceptions import ConfigurationError
    from workflow.train import train_nids_seed
    cfg, _, directory = trained_active_pair
    cfg = empirical_config(cfg, directory)
    def malicious(self, x, y, **kw):
        physical = kw['_clean_authoritative_physical']
        if kind == 'poison_baseline':
            physical.reshape(len(x),20,6)[:,0,2] = 1.
        else:
            self.model.predict(x[:1], valid_mask=kw['valid_mask'][:1])
        return AttackResult(adversarial=encode_normalized32(physical, NAMES,
            kw['normalization_mean'], kw['normalization_std']), authoritative_physical=physical.copy(),
            intrinsic_feasible_mask=np.ones(len(x), bool), feature_names=NAMES)
    monkeypatch.setattr(TRADESAttack, 'generate', malicious)
    if kind == 'adaptive_queries':
        with pytest.raises(ConfigurationError, match='costs|attribute'):
            train_nids_seed(config=cfg, seed=7, gpu='cpu')
        assert not Path(cfg['model']['checkpoint'].format(seed=7)).exists()
    else:
        result = train_nids_seed(config=cfg, seed=7, gpu='cpu')
        assert result['eat_samples_generated'] > 0
        assert result['eat_samples_realizable'] == 0


def _corrupt_mask_factory(original, corruption):
    def instantiate(config):
        dataset = original(config)
        mask = dataset.valid_mask.copy()
        if corruption == 'nonprefix':
            row = np.flatnonzero(mask.sum(1) == 3)[0]
            mask[row, 1] = False
        elif corruption == 'two':
            mask = mask.astype(np.int64); mask[0, 0] = 2
        elif corruption == 'nan':
            mask = mask.astype(np.float64); mask[0, 0] = np.nan
        elif corruption == 'one_column': mask = mask[:, :1]
        elif corruption == 'wrong_n': mask = mask[:-1]
        elif corruption == 'wrong_t': mask = mask[:, :19]
        elif corruption == 'missing': mask = None
        dataset.valid_mask = mask
        return dataset
    return instantiate


def test_corrections_review_registered_pgd_refuses_nonprefix(trained_active_pair, monkeypatch):
    """Reconstructed registered control; no reviewer-owned probe file was supplied."""
    import workflow.train as workflow
    from core.exceptions import ConfigurationError
    cfg, _, directory = trained_active_pair
    cfg = copy.deepcopy(cfg)
    cfg['model']['training'].update(defense_mode='pgd', pgd_steps=1, pgd_epsilon=.01, pgd_alpha=.005)
    cfg['model']['checkpoint'] = str(directory/'experiment'/'checkpoints'/'targets'/'mlp'/'pgd'/'seed{seed}'/'nids.pt')
    monkeypatch.setattr(workflow, '_instantiate_dataset', _corrupt_mask_factory(workflow._instantiate_dataset, 'nonprefix'))
    with pytest.raises(ConfigurationError, match='prefix'):
        workflow.train_nids_seed(config=cfg, seed=7, gpu='cpu')
    assert not Path(cfg['model']['checkpoint'].format(seed=7)).exists()


def test_corrections_review_registered_lee_refuses_integer_two(trained_active_pair, monkeypatch):
    """Reconstructed integer-to-bool laundering control."""
    import workflow.calibrate_detector as workflow
    from runtime.experiment import ExperimentStore
    from core.exceptions import ConfigurationError
    cfg, _, directory = trained_active_pair
    cfg = copy.deepcopy(cfg)
    cfg['dataset'].update(immutable_features=['DIR','FLG'], clip_ranges=dict(PL=[0,1500], IAT=[0,1e6], WIN=[0,65535], TTL=[0,255]))
    cfg['detector'] = dict(enabled=True, name='mahalanobis_multilayer_val_calibrated',
        params=dict(covariance_ridge=.01, score_batch_size=4), **POLICIES)
    monkeypatch.setattr(workflow, '_instantiate_dataset', _corrupt_mask_factory(workflow._instantiate_dataset, 'two'))
    with pytest.raises(ConfigurationError, match='binary'):
        workflow.calibrate_detector_seed(config=cfg, seed=4, gpu='cpu')
    store = ExperimentStore(cfg['experiment_dir'], dataset='ciciomt2024')
    assert not store.detector_path(store.model_path('mlp','none',4)).exists()


@pytest.mark.parametrize('route', ['pgd', 'trades', 'empirical', 'lee'])
@pytest.mark.parametrize('corruption', ['nonprefix', 'two', 'nan', 'missing', 'one_column', 'wrong_n', 'wrong_t'])
def test_corrections_bad_mask_rejects_before_any_fit_or_model_access(trained_active_pair, monkeypatch, route, corruption):
    _assert_correction_early_rejection(trained_active_pair, monkeypatch, route, corruption)


@pytest.mark.parametrize('family', ['cnn', 'lstm', 'transformer'])
@pytest.mark.parametrize('route', ['pgd', 'trades', 'lee'])
def test_corrections_sequence_family_cannot_bypass_mask_admission(trained_active_pair, monkeypatch, family, route):
    _assert_correction_early_rejection(trained_active_pair, monkeypatch, route, 'nonprefix', family)


def _assert_correction_early_rejection(pair, monkeypatch, route, corruption, family='mlp'):
    import hashlib
    import workflow.train as training
    import workflow.calibrate_detector as calibration
    from core.exceptions import ConfigurationError
    from data.ciciomt2024 import SequenceParquetDataset
    cfg, _, directory = pair
    cfg = copy.deepcopy(cfg)
    if route == 'empirical': cfg = empirical_config(cfg, directory)
    elif route != 'lee':
        cfg['model']['name'] = family
        cfg['model']['requires_flatten'] = family == 'mlp'
        cfg['model']['training'].update(defense_mode=route, pgd_steps=1)
        cfg['model']['checkpoint'] = str(directory/'experiment'/'checkpoints'/'targets'/family/route/'seed{seed}'/'nids.pt')
    elif family != 'mlp':
        cfg['model'].update(name=family, requires_flatten=False)
        cfg['model']['checkpoint'] = str(directory/'experiment'/'checkpoints'/'targets'/family/'none'/'seed{seed}'/'nids.pt')
    calls = []
    def forbidden(*args, **kwargs):
        calls.append('fit_or_model_access')
        raise AssertionError('Malformed occupancy reached normalization/model/checkpoint access')
    workflow = calibration if route == 'lee' else training
    monkeypatch.setattr(workflow, '_instantiate_dataset', _corrupt_mask_factory(workflow._instantiate_dataset, corruption))
    monkeypatch.setattr(workflow, '_build_model', forbidden)
    monkeypatch.setattr(SequenceParquetDataset, 'fit_normalization', forbidden)
    monkeypatch.setattr(PyTorchModelWrapper, 'fit', forbidden)
    monkeypatch.setattr(SklearnModelWrapper, 'fit', forbidden)
    if route == 'lee':
        cfg['detector'] = dict(enabled=True, name='mahalanobis_multilayer_val_calibrated',
            params=dict(covariance_ridge=.01, score_batch_size=4), **POLICIES)
        monkeypatch.setattr(workflow, '_load_checkpoint_metadata', forbidden)
        monkeypatch.setattr(workflow, '_normalization_from_checkpoint', forbidden)
    def artifacts():
        return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (directory/'experiment').rglob('*') if p.is_file()}
    before = artifacts()
    with pytest.raises(ConfigurationError, match='mask|prefix|binary|packet'):
        if route == 'lee': workflow.calibrate_detector_seed(config=cfg, seed=4, gpu='cpu')
        else: workflow.train_nids_seed(config=cfg, seed=7, gpu='cpu')
    assert calls == []
    assert artifacts() == before, 'Bad occupancy must not modify registry or publish any artifact'


@pytest.mark.parametrize('family', ['mlp', 'cnn'])
@pytest.mark.parametrize('mode', ['pgd', 'trades'])
def test_corrections_valid_registered_prefixes_survive_shuffle_and_publication(tmp_path, monkeypatch, family, mode):
    import pandas as pd
    import workflow.train as workflow
    from core.registry import discover_all
    from data.ciciomt2024 import SequenceParquetDataset
    from defenses import robust_optimization as robust
    from runtime.experiment import ExperimentStore
    discover_all()
    lengths = [0,1,3,19,20] * 8
    rows = dict(Index=[str(i) for i in range(40)], LABEL=['benign' if i%2==0 else 'attack' for i in range(40)],
                FEAT_PAD=[20-n for n in lengths])
    for name in NAMES:
        rows[name] = [[dict(PL=100.+i+t, IAT=(t+1)*1e-210, DIR=float(t%2),
            WIN=2048., FLG=2., TTL=64.)[name] for t in range(lengths[i])] for i in range(40)]
    frame = pd.DataFrame(rows)
    path = tmp_path/'prefix_fixture.parquet'; path.write_bytes(b'F4 correction controlled prefix fixture')
    monkeypatch.setattr(pd, 'read_parquet', lambda _: frame.copy())
    experiment = tmp_path/'experiment'
    cfg = dict(dataset=dict(name='ciciomt2024', params=dict(path=str(path),fields=NAMES,
        label_column='LABEL', id_column='Index', benign_string='benign', strict_feat_pad=True)),
        model=dict(name=family, requires_flatten=family=='mlp',
            params=dict(hidden_dims=[8,4], dropout=0.) if family=='mlp' else dict(channels=[4,4], dropout=0.),
            checkpoint=str(experiment/'checkpoints'/'targets'/family/mode/'seed{seed}'/'nids.pt'),
            training=dict(strategy='pytorch', defense_mode=mode, epochs=1, batch_size=5,
                pgd_steps=1, pgd_epsilon=.01, pgd_alpha=.005, trades_beta=1., early_stopping_patience=0)),
        seed_roles=dict(split=17, target=7), data_split=dict(test_fraction=.2, validation_fraction=.25),
        experiment_dir=str(experiment), output_dir=str(tmp_path/'fit'), detector=dict(enabled=False), budget=dict(name='smoke'))
    captured = {}; batches = []
    instantiate = workflow._instantiate_dataset
    def observe_dataset(config):
        dataset = instantiate(config)
        captured['dataset'] = dataset; captured['physical'] = dataset.raw_arrays()[0].copy()
        return dataset
    monkeypatch.setattr(workflow, '_instantiate_dataset', observe_dataset)
    fit_normalization = SequenceParquetDataset.fit_normalization
    def normalize(self, *a, **kw):
        assert np.asarray(kw['valid_mask']).dtype == np.bool_
        norm = fit_normalization(self, *a, **kw); captured['norm'] = norm
        return norm
    monkeypatch.setattr(SequenceParquetDataset, 'fit_normalization', normalize)
    proposal = robust._pgd_delta if mode=='pgd' else robust._trades_loss_and_logits
    def observe_proposal(*a, **kw):
        x, y = a[1:3]; mask = kw['valid_mask'].cpu().numpy()
        original = captured['physical']; norm = captured['norm']
        encoded = encode_normalized32(original, NAMES, norm.mean, norm.std)
        lookup = {row.reshape(-1).tobytes(): (m, p.reshape(20,6)[:,2]) for row,m,p in
            zip(encoded, captured['dataset'].valid_mask, original)}
        for row,m in zip(x.detach().cpu().numpy(), mask):
            expected, _ = lookup[row.reshape(-1).tobytes()]
            np.testing.assert_array_equal(m, expected)
        callback = a[6] if mode=='pgd' else kw['perturbation_mask_fn']
        allowed = callback(x, y).detach().cpu().numpy().reshape(len(x),20,6)
        assert not allowed[~mask].any() and not allowed[:,:,[2,4]].any()
        for row, editable in zip(x.detach().cpu().numpy(), allowed):
            _, direction = lookup[row.reshape(-1).tobytes()]
            assert not editable[direction == 1].any()
        batches.append(len(x)); return proposal(*a, **kw)
    monkeypatch.setattr(robust, '_pgd_delta' if mode=='pgd' else '_trades_loss_and_logits', observe_proposal)
    result = workflow.train_nids_seed(config=cfg, seed=7, gpu='cpu')
    target = Path(cfg['model']['checkpoint'].format(seed=7))
    store = ExperimentStore(experiment, dataset='ciciomt2024')
    assert store.require('model',target,seed=7)
    saved = torch.load(target, weights_only=False)
    assert saved['input_shape'] == ([120] if family=='mlp' else [20,6])
    assert saved['seed_roles'] == dict(split=17, model=7)
    assert batches and result['defense_mode_'+mode] == 1
    np.testing.assert_array_equal(captured['dataset'].raw_arrays()[0].view('u8'), captured['physical'].view('u8'))
