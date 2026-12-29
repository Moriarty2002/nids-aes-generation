"""RF adaptation of Lee: genuine per-tree posterior vectors and shared fit."""
import copy

import numpy as np
import pytest
import torch
from sklearn.ensemble import RandomForestClassifier
from torch.utils.data import DataLoader, TensorDataset

from core.query_meter import ModelQueryMeter
from defenses.lee_contract import RF_LEE, POLICIES, validate_config
from defenses.multilayer_mahalanobis import LeeMultilayerMahalanobis, RFTreeMahalanobisEnsemble
from models.wrapper import SklearnModelWrapper
from test_lee_calibration_lifecycle import registered_pairs


def test_tree_features_and_tied_covariance():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(90, 6)).astype(np.float32)
    y = np.arange(90) % 3
    rf = RandomForestClassifier(n_estimators=100, max_depth=3, random_state=5, n_jobs=1).fit(x, y)
    wrapper = SklearnModelWrapper(rf)
    with ModelQueryMeter(wrapper) as meter:
        parts = wrapper.extract_tree_features(x)
    assert list(parts) == [f'tree_{i}' for i in range(100)]
    assert meter.counts.feature_calls == 1
    assert meter.counts.feature_records == len(x)
    for i, tree in enumerate(rf.estimators_):
        np.testing.assert_array_equal(parts[f'tree_{i}'], tree.predict_proba(x))
    np.testing.assert_allclose(np.mean(list(parts.values()), axis=0), rf.predict_proba(x))
    detector = RFTreeMahalanobisEnsemble()
    detector.fit(DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=16), wrapper)
    assert len(detector.layers_) == 100
    for name, p in parts.items():
        means = np.stack([p[y == j].mean(axis=0) for j in range(3)])
        residual = p - means[y]
        cov = residual.T @ residual / len(y) + detector.covariance_ridge * np.eye(3)
        np.testing.assert_allclose(detector.means_[name], means, atol=1e-12)
        np.testing.assert_allclose(detector.precisions_[name], np.linalg.pinv(cov, hermitian=True), rtol=1e-7, atol=1e-8)
    assert detector.raw_layer_scores(x, wrapper).shape == (90, 100)
    with pytest.raises(RuntimeError, match='calibration'):
        detector.score(x, wrapper)
    with pytest.raises(TypeError, match='PyTorch'):
        LeeMultilayerMahalanobis._validate_wrapper(wrapper)
    with pytest.raises(ValueError, match='zero'):
        RFTreeMahalanobisEnsemble(preprocessing_magnitude=.01)
    with ModelQueryMeter(wrapper, forbidden=True):
        with pytest.raises(RuntimeError, match='cannot be queried'):
            wrapper.extract_tree_features(x)
    rf.estimators_[0].classes_ = np.array([0, 2, 1])
    with pytest.raises(ValueError, match='columns'):
        wrapper.extract_tree_features(x)


def test_rf_registered_lifecycle(registered_pairs):
    from core.dual_representation import encode_normalized32
    from core.provenance import _file_sha256
    from runtime.checkpoints import _load_checkpoint
    from runtime.experiment import ExperimentStore
    from runtime.factory import _build_model
    from workflow.calibrate_detector import calibrate_detector_seed
    from workflow.lee_registration import _registered_lee_context, load_registered_lee_detector
    from workflow.train import train_nids_seed
    cfg, dataset, raw, labels, directory = registered_pairs
    cfg = copy.deepcopy(cfg)
    cfg['model'] = dict(name='random_forest', requires_flatten=True,
        params=dict(n_estimators=8, max_depth=3, min_samples_leaf=4, min_samples_split=8, max_features=1, n_jobs=1),
        training=dict(defense_mode='none', strategy='sklearn'),
        checkpoint=str(directory/'experiment/checkpoints/targets/random_forest/none/seed{seed}/nids.pt'))
    cfg['output_dir'] = str(directory/'train_rf')
    cfg['detector'] = dict(enabled=False)
    train_nids_seed(config=cfg, seed=7, gpu='cpu')
    store = ExperimentStore(cfg['experiment_dir'], dataset='ciciomt2024')
    path = store.model_path('random_forest','none',7)
    sha_before = _file_sha256(path)
    cfg['detector'] = dict(name=RF_LEE, enabled=True, **POLICIES,
        calibration_per_class=8, params=dict(score_batch_size=16, covariance_ridge=1e-5,
                                            preprocessing_magnitude=0.))
    cfg['output_dir'] = str(directory/'rf_calibration')
    context = _registered_lee_context(store, path, cfg, 4)
    assert set(context['validation_ids']).isdisjoint(context['held_out_validation_ids'])
    assert set(context['full_validation_ids']) == set(context['validation_ids']) | set(context['held_out_validation_ids'])
    assert set(context['train_ids']).isdisjoint(context['full_validation_ids'])
    calibrate_detector_seed(config=cfg,seed=4,gpu='cpu')
    loaded = load_registered_lee_detector(store,path,cfg,4)
    assert len(loaded.layers_) == 8
    assert not any(loaded.calibration_receipt['target_generation_work'].values())
    target = _build_model(cfg['model'],(1,120),device=torch.device('cpu'),num_classes=2,seed=7)
    meta = _load_checkpoint(target,path)
    pos = {str(value): i for i,value in enumerate(dataset.sample_ids)}
    idx = np.array([pos[i] for i in context['held_out_validation_ids']])
    x = encode_normalized32(raw[idx],tuple(meta['feature_names']),meta['normalization_mean'],meta['normalization_std'])
    scores = loaded.score(x,target,valid_mask=dataset.valid_mask[idx])
    assert np.isfinite(scores).all() and np.all((scores>=0)&(scores<=1))
    state = loaded.state_dict()
    bad = copy.deepcopy(context)
    bad['held_out_validation_ids'] = bad['validation_ids']
    with pytest.raises(ValueError, match='context'):
        RFTreeMahalanobisEnsemble().load_state_dict(state,expected_context=bad,
            expected_receipt_sha256=state['calibration_receipt_sha256'])
    bad = copy.deepcopy(cfg); bad['detector']['calibration_per_class'] = 7
    with pytest.raises(ValueError, match='context'):
        load_registered_lee_detector(store,path,bad,4)
    bad = copy.deepcopy(cfg); bad['detector']['params']['preprocessing_magnitude'] = .01
    with pytest.raises(Exception):
        validate_config(bad['detector'])
    assert _file_sha256(path) == sha_before
