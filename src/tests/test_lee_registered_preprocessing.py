"""Lee Algorithm 1 equation/mask parity and explicit registered partition checks."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from core.provenance import _digest_strings
from lee_test_contract import equation_receipt
from models.wrapper import PyTorchModelWrapper
from defenses.multilayer_mahalanobis import LeeMultilayerMahalanobis

pytestmark = pytest.mark.held_workstream


def _fixture(magnitude=0.):
    torch.manual_seed(73)
    wrapper=PyTorchModelWrapper(nn.Sequential(nn.Linear(3,9),nn.Tanh(),nn.Linear(9,6),nn.ReLU(),nn.Linear(6,2)))
    x=torch.randn(24,3)
    y=torch.arange(24)%2
    train_ids=list(range(1000,1016))
    val_ids=list(range(2000,2008))
    split='a'*64
    def loader(inputs,labels,ids):
        return DataLoader(TensorDataset(inputs,labels,torch.ones((len(inputs),1),dtype=torch.bool),
                                torch.tensor(ids), torch.ones_like(inputs,dtype=torch.bool)),batch_size=4)
    det=LeeMultilayerMahalanobis(covariance_ridge=.02,preprocessing_magnitude=magnitude)
    det.fit(loader(x[:16],y[:16],train_ids),wrapper,
            registered_train_ids=tuple(map(str,train_ids)),registered_split_manifest_sha256=split)
    clean=loader(x[16:],y[16:],val_ids)
    altered=loader(x[16:]+2.,y[16:],val_ids)
    return det,wrapper,x,clean,altered,train_ids,val_ids,split


def _calibrate(det,wrapper,clean,adv,ids,split):
    det.calibrate(clean,adv,wrapper,partition='validation',
        membership_sha256=_digest_strings(tuple(map(str,ids))),
        registered_validation_ids=tuple(map(str,ids)),
        registered_split_manifest_sha256=split,
        attack_source='registered_independent_surrogate:nids.pt:'+'b'*64+':targeted_fgsm_eps0.01',
        calibration_receipt=equation_receipt(det,clean,adv))


def test_full_lee_registered_fit_calibration_reload_and_target_binding():
    det,wrapper,x,clean,adv,train_ids,ids,split=_fixture(.012)
    _calibrate(det,wrapper,clean,adv,ids,split)
    permitted=torch.tensor([[True,False,False],[True,False,False]],dtype=torch.bool)
    score=det.score(x[:2],wrapper,score_perturbation_mask=permitted)
    assert np.isfinite(score).all() and np.all((score>=0)&(score<=1))
    assert det.last_detector_gradient_forward_records==2*len(det.layers_)
    state=det.state_dict()
    assert state['target_model_state_sha256']
    assert state['train_membership_sha256']==_digest_strings(tuple(map(str,train_ids)))
    assert state['calibration_attack_source']=='registered_independent_surrogate:nids.pt:'+'b'*64+':targeted_fgsm_eps0.01'
    loaded=LeeMultilayerMahalanobis()
    loaded.load_state_dict(state,expected_context=state['calibration_receipt']['context'],expected_receipt_sha256=state['calibration_receipt_sha256'])
    np.testing.assert_allclose(loaded.score(x[:2],wrapper,score_perturbation_mask=permitted),score)
    torch.manual_seed(99)
    other=PyTorchModelWrapper(nn.Sequential(nn.Linear(3,9),nn.Tanh(),nn.Linear(9,6),nn.ReLU(),nn.Linear(6,2)))
    with pytest.raises(ValueError,match='fingerprint'):
        loaded.score(x[:2],other,score_perturbation_mask=permitted)


def test_lee_validation_ids_cannot_be_replaced_with_train_or_arbitrary_hash():
    det,wrapper,x,clean,adv,train_ids,ids,split=_fixture()
    with pytest.raises(ValueError,match='membership|validation|provenance'):
        det.calibrate(clean,adv,wrapper,partition='validation',membership_sha256='0'*64)
    with pytest.raises(ValueError,match='overlap|membership|validation'):
        _calibrate(det,wrapper,clean,adv,train_ids[:8],split)
    # Actual ID stream must agree with authorized validation membership, not just caller claims.
    contaminated=DataLoader(TensorDataset(x[16:],torch.arange(8)%2,torch.ones((8,1),dtype=torch.bool),
                    torch.tensor(train_ids[:8]),torch.ones_like(x[16:],dtype=torch.bool)),batch_size=4)
    with pytest.raises(ValueError,match='Observed validation'):
        _calibrate(det,wrapper,contaminated,adv,ids,split)
    with pytest.raises(ValueError,match='split'):
        _calibrate(det,wrapper,clean,adv,ids,'f'*64)


def test_lee_gradient_preprocessing_is_plus_confidence_gradient_with_masks():
    det,wrapper,x,clean,adv,train_ids,ids,split=_fixture(.035)
    original=x[:2].clone()
    allowed=torch.zeros_like(original,dtype=torch.bool)
    allowed[:,0]=True
    actual=det.raw_layer_scores(original,wrapper,score_perturbation_mask=allowed)
    independent=[]
    for name in det.layers_:
        variable=original.detach().clone().requires_grad_(True)
        feat=wrapper.extract_intermediate_features(variable,differentiable=True)[name]
        mu=torch.as_tensor(det.means_[name],dtype=feat.dtype)
        precision=torch.as_tensor(det.precisions_[name],dtype=feat.dtype)
        difference=feat[:,None]-mu[None]
        distances=torch.einsum('bcd,de,bce->bc',difference,precision,difference)
        grad=torch.autograd.grad(-distances.min(1).values.sum(),variable)[0]
        expected_input=original + .035 * grad.sign() * allowed
        later=wrapper.extract_intermediate_features(expected_input)[name].double().numpy()
        delta=later[:,None]-det.means_[name][None]
        independent.append(-np.einsum('bcd,de,bce->bc',delta,det.precisions_[name],delta).min(axis=1))
    np.testing.assert_allclose(actual,np.stack(independent,axis=1),atol=1e-7,rtol=1e-7)
    torch.testing.assert_close(original,x[:2])  # detector must not mutate authoritative input
    with pytest.raises(ValueError,match='mask'):
        det.raw_layer_scores(original,wrapper)
    with pytest.raises(ValueError,match='shape'):
        det.raw_layer_scores(original,wrapper,score_perturbation_mask=torch.ones(3,3))


def test_lee_unmasked_preprocessing_zero_matches_unprocessed_scores():
    det,wrapper,x,*_=_fixture(.0)
    clean=det.raw_layer_scores(x[:3],wrapper)
    det.preprocessing_magnitude=.02
    masked=det.raw_layer_scores(x[:3],wrapper,score_perturbation_mask=torch.zeros_like(x[:3],dtype=torch.bool))
    np.testing.assert_allclose(clean,masked,rtol=1e-8,atol=1e-8)


def test_lee_source_locator_prefers_registered_collection(monkeypatch, tmp_path):
    """Production-v2 uses collection_root, not an unregistered caller path."""
    import pytest
    from core.exceptions import ConfigurationError
    from workflow import lee_registration

    parquet = tmp_path / 'registered.parquet'
    observed = []

    class Registration:
        def __init__(self, collection_root, split_seed):
            observed.append((collection_root, split_seed))
            self.parquet = parquet

    monkeypatch.setattr(lee_registration, 'RegisteredData', Registration)
    params = {'collection_root': str(tmp_path)}
    assert lee_registration._declared_source_path(params, 1) == parquet
    assert observed == [(str(tmp_path), 1)]
    with pytest.raises(ConfigurationError, match='explicit path differs'):
        lee_registration._declared_source_path({**params, 'path': str(tmp_path / 'wrong.parquet')}, 1)
    assert lee_registration._declared_source_path({'path': str(parquet)}, 1) == parquet
    with pytest.raises(ConfigurationError, match='collection_root or dataset path'):
        lee_registration._declared_source_path({}, 1)
