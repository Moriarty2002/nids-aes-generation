"""Source-defined layer Gaussian and separately calibrated detector components."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

from models.wrapper import PyTorchModelWrapper,SklearnModelWrapper
from core.provenance import _digest_strings
from lee_test_contract import equation_receipt

pytestmark = pytest.mark.held_workstream


def _observed_loader(x, y, ids):
    return DataLoader(TensorDataset(x,y,torch.ones((len(x),1),dtype=torch.bool),
                                    torch.tensor(ids,dtype=torch.long),torch.ones_like(x,dtype=torch.bool)),batch_size=4,shuffle=False)


def _toy():
    torch.manual_seed(19)
    model=PyTorchModelWrapper(nn.Sequential(nn.Linear(3,8),nn.Tanh(),nn.Linear(8,5),nn.ReLU(),nn.Linear(5,2)))
    x=torch.randn(32,3)
    y=torch.arange(32) % 2
    return model,_observed_loader(x,y,list(range(1000,1032))),x,y


def test_multilayer_uses_real_intermediate_linear_activations():
    wrapper,_,x,_=_toy()
    layers=wrapper.extract_intermediate_features(x[:2])
    assert list(layers) == ['0','2']
    assert layers['0'].shape==(2,8)
    assert layers['2'].shape==(2,5)
    np.testing.assert_allclose(layers['0'].detach().numpy(),wrapper.model[0](x[:2]).detach().numpy())


def test_multilayer_fits_train_statistics_and_requires_val_calibration():
    from defenses.multilayer_mahalanobis import LeeMultilayerMahalanobis
    wrapper,train,x,_=_toy()
    d=LeeMultilayerMahalanobis(covariance_ridge=.02,score_batch_size=7)
    d.fit(train,wrapper,registered_train_ids=[str(v) for v in range(1000,1032)],
          registered_split_manifest_sha256='b'*64)
    with pytest.raises(RuntimeError,match='calibrat'):
        d.score(x[:2],wrapper)
    ids=list(range(2000,2012))
    validation=_observed_loader(x[:12],torch.arange(12)%2,ids)
    adv=_observed_loader(x[:12]+4.,torch.arange(12)%2,ids)
    digest=_digest_strings(tuple(map(str,ids)))
    d.calibrate(validation,adv,wrapper,partition='validation',membership_sha256=digest,
                registered_validation_ids=list(map(str,ids)),registered_split_manifest_sha256='b'*64,
                attack_source='registered_independent_surrogate:nids.pt:'+'c'*64+':targeted_fgsm_eps0.01',
                calibration_receipt=equation_receipt(d,validation,adv,source_sha='c'*64))
    scores=d.score(x[:3],wrapper)
    assert scores.shape == (3,) and np.all(np.isfinite(scores))
    state=d.state_dict()
    assert state['calibration_membership_sha256']==digest
    again=LeeMultilayerMahalanobis()
    again.load_state_dict(state,expected_context=state['calibration_receipt']['context'],expected_receipt_sha256=state['calibration_receipt_sha256'])
    np.testing.assert_allclose(scores,again.score(x[:3],wrapper))
    # Benign code edits must not invalidate an unchanged, verified calibration.
    source_changed = dict(state['calibration_receipt']['context'],
                          source_revision_sha256='1'*64, gatekeeper_sha256='2'*64)
    unchanged = LeeMultilayerMahalanobis()
    unchanged.load_state_dict(state, expected_context=source_changed,
                              expected_receipt_sha256=state['calibration_receipt_sha256'])
    np.testing.assert_allclose(scores, unchanged.score(x[:3], wrapper))
    # A different learned target, in contrast, must still be rejected.
    scientific_mismatch = dict(source_changed, target=dict(source_changed['target'],
                                model_state_sha256='0'*64))
    with pytest.raises(ValueError, match='context/receipt'):
        LeeMultilayerMahalanobis().load_state_dict(state, expected_context=scientific_mismatch,
            expected_receipt_sha256=state['calibration_receipt_sha256'])


def test_multilayer_rejects_unsupported_sklearn_without_fake_hidden_states():
    from defenses.multilayer_mahalanobis import LeeMultilayerMahalanobis
    from sklearn.ensemble import RandomForestClassifier
    wrapper=SklearnModelWrapper(RandomForestClassifier(n_estimators=3))
    d=LeeMultilayerMahalanobis()
    with pytest.raises((TypeError,ValueError),match='PyTorch'):
        d.fit([],wrapper)


def test_multilayer_gaussian_equations_and_validation_only_scope():
    from defenses.multilayer_mahalanobis import LeeMultilayerMahalanobis
    wrapper,train,x,_=_toy()
    det=LeeMultilayerMahalanobis(covariance_ridge=.02)
    det.fit(train,wrapper,registered_train_ids=[str(v) for v in range(1000,1032)],
            registered_split_manifest_sha256='b'*64)
    for name in det.layers_:
        features=[]
        for batch in train:
            features.append(wrapper.extract_intermediate_features(batch[0])[name].detach().numpy())
        v=np.concatenate(features,axis=0).astype(np.float64)
        for k,label in enumerate(det.class_labels_):
            truth=v[np.arange(len(v))%2==int(label)].mean(axis=0)
            np.testing.assert_allclose(det.means_[name][k],truth,rtol=1e-9,atol=1e-9)
        centered=v-np.stack([det.means_[name][int(c)] for c in np.arange(len(v))%2])
        cov=(centered.T @ centered)/len(v)+np.eye(v.shape[1])*.02
        np.testing.assert_allclose(det.precisions_[name],np.linalg.pinv(cov,hermitian=True),rtol=1e-8,atol=1e-8)
    ids=list(range(2000,2008))
    clean=_observed_loader(x[:8],torch.arange(8)%2,ids)
    adv=_observed_loader(x[:8]+2.,torch.arange(8)%2,ids)
    for bad in ('test', 'train', 'full_test'):
        with pytest.raises(ValueError,match='validation'):
            det.calibrate(clean,adv,wrapper,partition=bad,membership_sha256='a'*64)
    digest=_digest_strings(tuple(map(str,ids)))
    det.calibrate(clean,adv,wrapper,partition='validation',membership_sha256=digest,
                  registered_validation_ids=list(map(str,ids)), registered_split_manifest_sha256='b'*64,
                  attack_source='registered_independent_surrogate:nids.pt:'+'c'*64+':targeted_fgsm_eps0.01',
                  calibration_receipt=equation_receipt(det,clean,adv,source_sha='c'*64))
    assert np.all((det.score(x[:6],wrapper)>=0)&(det.score(x[:6],wrapper)<=1))


def test_multilayer_rejects_changed_hidden_architecture_on_scoring():
    from defenses.multilayer_mahalanobis import LeeMultilayerMahalanobis
    wrapper,train,x,_=_toy()
    det=LeeMultilayerMahalanobis().fit(train,wrapper)
    changed=PyTorchModelWrapper(nn.Sequential(nn.Linear(3,9),nn.Tanh(),nn.Linear(9,5),nn.ReLU(),nn.Linear(5,2)))
    with pytest.raises(ValueError,match='fingerprint|dimensions'):
        det.raw_layer_scores(x[:3],changed)
    with pytest.raises(ValueError,match='version'):
        det.load_state_dict({'version':0})
