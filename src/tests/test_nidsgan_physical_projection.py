"""NIDS-GAN native finality, source support, and unbounded treatment."""
import numpy as np
import pytest
import torch
from torch import nn

from attacks.feature_space.nids_gan import NIDSGANAttack
from constraints.budget import check_final_budget
from core.dual_representation import encode_normalized32
from core.packet_schema import CICIOMT2024_FIELDS, validate_clean_window
from core.exceptions import ConfigurationError
from models.architectures.mlp import MLPNIDS
from models.wrapper import PyTorchModelWrapper


# Native NIDSGAN finality tests on canonical TCP/non-TCP miniature windows.
_NIDS_NAMES = CICIOMT2024_FIELDS
_NIDS_RANGES = {'PL': (0., 1500.), 'IAT': (0., 1e6), 'WIN': (0., 65535.), 'TTL': (0., 255.)}
_NIDS_PAD = (0., 0., -1., -1., -1., 0.)

class _NIDSLargeGenerator(nn.Module):
    def forward(self, x):
        return torch.full_like(x, 6.)

def _projector_fixture(flat):
    physical = np.broadcast_to(np.asarray(_NIDS_PAD, np.float64), (3, 20, 6)).copy()
    physical[0, 0] = (100., 0., 0., 0., 0., 64.)   # TCP with valid zero WIN/FLG
    physical[1, 0] = (200., 0., 0., -1., -1., 30.)  # UDP with inapplicable sentinel
    physical[2, 0] = (100., 0., 0., 0., 0., 64.)
    occupied = np.zeros((3, 20), dtype=np.bool_); occupied[:,0] = True
    applicable = np.zeros((3,20,6), dtype=np.bool_)
    applicable[:,0] = True
    applicable[1,0,3:5] = False
    for row in range(3):
        validate_clean_window(physical[row], occupied[row], applicable[row])
    std = np.array([10., 10., 1., 10., 1., 10.], dtype=np.float64)
    mean = np.zeros(6, dtype=np.float64)
    if flat:
        physical = physical.reshape(3,120)
    clean = encode_normalized32(physical,_NIDS_NAMES,mean,std)
    model = PyTorchModelWrapper(MLPNIDS(input_dim=120,num_classes=2,hidden_dims=(12,6)))
    attack = NIDSGANAttack(epsilon=.3, epochs=1, batch_size=3,
        physical_finalizer='lattice', feature_names=_NIDS_NAMES, immutable_features=('DIR','FLG'),
        clip_ranges=_NIDS_RANGES).bind_model(model)
    attack._generator = _NIDSLargeGenerator()
    attack._loaded_seed = 1
    attack._input_shape = tuple(clean.shape[1:])
    attack._class_bounds = {1:(torch.full(clean.shape[1:], -1e5), torch.full(clean.shape[1:],1e5))}
    attack._class_field_support = {1:torch.ones(6,dtype=torch.bool)}
    kwargs = dict(feature_names=_NIDS_NAMES, normalization_mean=mean, normalization_std=std,
        valid_mask=occupied, _source_applicable=applicable,
        _clean_authoritative_physical=physical, seed=1)
    return attack,clean,physical,applicable,kwargs

@pytest.mark.parametrize('flat',[True,False])
def test_native_projection_feasible_and_preserves_non_tcp(flat):
    attack, clean, physical, applicable, kwargs = _projector_fixture(flat)
    result=attack.generate(clean,np.array([1,1,0]),**kwargs)
    out=np.asarray(result.authoritative_physical)
    assert out.dtype == np.float64 and out.shape == physical.shape
    ok=check_final_budget(out,physical,_NIDS_NAMES,attack.final_budget_contract(),
                          kwargs['normalization_mean'],kwargs['normalization_std'])
    assert ok.all(), 'final framework projector must obey hard normalized L2'
    assert np.array_equal(out.reshape(3,20,6)[1,0,3:5], np.array([-1.,-1.]))
    assert out.reshape(3,20,6)[0,0,3] >= 0. and out.reshape(3,20,6)[0,0,4] == 0.
    assert np.array_equal(out.reshape(3,20,6)[2],physical.reshape(3,20,6)[2])
    assert np.array_equal(out.reshape(3,20,6)[:,1:],physical.reshape(3,20,6)[:,1:])
    assert np.any(out[:2] != physical[:2]), 'feasible altered malicious proposal must exist'
    meta=result.metadata['nidsgan_native_l2_projection']
    assert meta['raw_optimizer_over_budget']==2
    assert meta['raw_finalized_over_budget']==2
    assert meta['budget_feasible_after_projection']==3
    assert meta['normalized_noop_after_projection'] >= 1

@pytest.mark.parametrize('flat',[True,False])
def test_missing_source_authority_fails_closed(flat):
    attack,clean,physical,applicable,kwargs=_projector_fixture(flat)
    for key in ('_clean_authoritative_physical','_source_applicable','valid_mask'):
        modified=dict(kwargs)
        modified[key]=None
        with pytest.raises((ConfigurationError, ValueError), match='EVIDENCE_HOLD|Authoritative clean physical baseline'):
            attack.generate(clean,np.array([1,1,0]),**modified)

def test_unknown_malicious_class_still_fails():
    attack,clean,physical,applicable,kwargs=_projector_fixture(True)
    with pytest.raises(ValueError,match='Unknown NIDSGAN'):
        attack.generate(clean,np.array([1,2,0]),**kwargs)

def test_training_loss_still_soft_hinge_and_unbounded_bypasses_projection():
    attack,clean,physical,_,kwargs=_projector_fixture(True)
    attack.budget_mode='unbounded'
    result=attack.generate(clean,np.array([1,1,0]),**kwargs)
    assert 'nidsgan_native_l2_projection' not in result.metadata
    assert np.any(~check_final_budget(np.asarray(result.authoritative_physical),physical,_NIDS_NAMES,
            type('Budget',(),{'epsilon':.3,'norm':'l2'})(),kwargs['normalization_mean'],kwargs['normalization_std']))


def test_native_projection_respects_explicit_continuous_finalizer():
    attack, clean, physical, _, kwargs = _projector_fixture(True)
    attack.physical_finalizer = 'continuous'
    result = attack.generate(clean, np.array([1, 1, 0]), **kwargs)
    assert result.metadata['nidsgan_native_l2_projection']['physical_finalizer'] == 'continuous'
    assert check_final_budget(
        np.asarray(result.authoritative_physical), physical, _NIDS_NAMES,
        attack.final_budget_contract(), kwargs['normalization_mean'],
        kwargs['normalization_std'],
    ).all()
