"""Original Papernot pair-saliency analytic oracle under NIDS immutable masks."""
import numpy as np
import torch
from torch import nn

from attacks.feature_space.jsma import JSMAAttack
from core.query_meter import ModelQueryMeter
from models.wrapper import PyTorchModelWrapper


class _IndependentTwoClassSaliency(nn.Module):
    def forward(self, x):
        # Target-class gradients (+1,+1) on PL/WIN; the only competitor
        # has gradients (-1,-1). Papernot pair saliency = (2)*(-(-2))=4.
        score = x[:,0] + x[:,3]
        return torch.stack((score, 2-score), dim=1)


def test_original_jsma_pairwise_jacobian_golden_masks_and_oracle_count():
    surrogate = PyTorchModelWrapper(_IndependentTwoClassSaliency())
    target = PyTorchModelWrapper(_IndependentTwoClassSaliency())
    attacker = JSMAAttack(theta=.25, max_perturbed_features=2,
                          max_iterations=1, direction='increase',
                          targeted=True,target_label=0,
                          feature_names=('PL','IAT','DIR','WIN','FLG','TTL'),
                          immutable_features=('DIR','FLG')).bind_model(surrogate)
    original=torch.tensor([[0.,0.,-1.,0.,0.,64.]],dtype=torch.float32)
    with ModelQueryMeter(target,forbidden=True) as blocked, ModelQueryMeter(surrogate) as observed:
        out=attacker.generate(original,torch.tensor([1]),
                              normalization_mean=np.zeros(6,np.float32),
                              normalization_std=np.ones(6,np.float32),
                              valid_mask=np.asarray([[True]],dtype=bool),
                              _clean_authoritative_physical=original.detach().cpu().numpy().astype(np.float64))
    delta=out.adversarial.reshape(-1).detach().cpu().numpy()-original.reshape(-1).numpy()
    assert np.flatnonzero(delta).tolist()==[0,3]
    assert delta[[0,3]].tolist()==[.25,.25]
    assert observed.counts.gradient_forward_records>=1
    assert observed.counts.inference_records>=1
    assert blocked.counts.inference_records==0
