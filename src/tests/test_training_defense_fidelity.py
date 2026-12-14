"""Independent defense equations and negative controls, not research-data efficacy."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from core.provenance import _digest_strings
from defenses import robust_optimization as r
from defenses.empirical_at import _make_endpoint_perturbation_mask_fn
from defenses.multilayer_mahalanobis import LeeMultilayerMahalanobis
from models.trainer import _batch_packet_mask
from models.wrapper import PyTorchModelWrapper
from attacks.feature_space.nids_gan import NIDSGANAttack
from constraints.budget import check_final_budget
from core.dual_representation import encode_normalized32
from core.packet_schema import CICIOMT2024_FIELDS, validate_clean_window
from core.exceptions import ConfigurationError
from models.architectures.mlp import MLPNIDS


def manual_kl(clean, adv):
    def logp(z):
        if z.ndim == 1 or z.shape[-1] == 1:
            z = torch.cat((torch.zeros_like(z.reshape(-1, 1)), z.reshape(-1, 1)), 1)
        return z - torch.logsumexp(z, dim=1, keepdim=True)
    a, b = logp(clean), logp(adv)
    return (a.exp() * (a - b)).sum(1).mean()


def test_trades_outer_exact_review_gradient_golden():
    clean = torch.tensor([[1., -.3, .2]], dtype=torch.float64, requires_grad=True)
    adv = torch.tensor([[.1, .5, -.2]], dtype=torch.float64, requires_grad=True)
    loss = r._kl_from_logits(clean, adv)
    assert loss.item() == pytest.approx(.23034504520213014, abs=1e-15)
    gc, ga = torch.autograd.grad(loss, (clean, adv), allow_unused=True)
    assert gc is not None, 'Outer clean logits must receive KL gradients'
    torch.testing.assert_close(gc, torch.tensor([[.23204516111260623, -.20583204351257273,
        -.026213117600033642]], dtype=torch.float64), atol=1e-14, rtol=1e-13)
    torch.testing.assert_close(ga, torch.tensor([[-.271422649434926, .3032101367208096,
        -.031787487285883445]], dtype=torch.float64), atol=1e-14, rtol=1e-13)


@pytest.mark.parametrize('binary', [False, True])
@pytest.mark.parametrize('beta', [0., 2.7])
def test_trades_outer_composed_loss_and_both_gradients(binary, beta):
    c = torch.tensor([[1., -.3, .2], [-.4, .1, .7]], dtype=torch.float64)
    a = torch.tensor([[.1, .5, -.2], [.7, .1, -.3]], dtype=torch.float64)
    if binary:
        c, a = c[:, :1], a[:, :1]
    c, a = c.clone().requires_grad_(), a.clone().requires_grad_()
    y = torch.tensor([1, 0])
    actual = r._classification_loss(c, y) + beta * r._kl_from_logits(c, a)
    ce = (F.softplus(c[:, 0]) - y * c[:, 0]).mean() if binary else F.cross_entropy(c, y)
    expected = ce + beta * manual_kl(c, a)
    torch.testing.assert_close(actual, expected)
    ag = torch.autograd.grad(actual, (c, a), retain_graph=True)
    eg = torch.autograd.grad(expected, (c, a))
    for got, want in zip(ag, eg):
        torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)


class BNHead(nn.Module):
    def __init__(self, binary=False):
        super().__init__()
        self.bn = nn.BatchNorm1d(2)
        self.head = nn.Linear(2, 1 if binary else 3)
        self.calls = []

    def forward(self, x, valid_mask=None):
        self.calls.append((self.training, x.detach().clone(), valid_mask.detach().clone()))
        return self.head(self.bn(x))


@pytest.mark.parametrize('binary', [False, True])
def test_trades_author_separate_forward_order_bn_gradients_and_masks(binary):
    torch.manual_seed(31)
    model = BNHead(binary)
    reference = copy.deepcopy(model)
    wrapper = PyTorchModelWrapper(model)
    model.train()
    x = torch.tensor([[.1, .9], [.4, -.1], [1.2, -.6], [.7, .2]])
    y = torch.tensor([0, 1, 1, 0])
    mask = torch.tensor([[True], [False], [True], [True]])
    seed, eps, alpha, beta = 43, .2, .07, 2.3
    torch.manual_seed(seed)
    actual, logits = r._trades_loss_and_logits(wrapper, x, y, epsilon=eps,
        step_size=alpha, steps=2, beta=beta, valid_mask=mask)
    actual.backward()
    torch.manual_seed(seed)
    reference.eval()
    delta = (.001 * torch.randn_like(x)).clamp(-eps, eps)
    with torch.no_grad():
        clean = reference(x, mask)
    for _ in range(2):
        delta = delta.detach().requires_grad_()
        loss = manual_kl(clean.detach(), reference(x + delta, mask))
        grad = torch.autograd.grad(loss, delta)[0]
        delta = (delta.detach() + alpha * grad.sign()).clamp(-eps, eps)
    reference.train()
    natural = reference(x, mask)
    adv = reference((x + delta).detach(), mask)
    outer_clean = reference(x, mask)
    ce = (F.softplus(natural[:, 0]) - y * natural[:, 0]).mean() if binary else F.cross_entropy(natural, y)
    expected = ce + beta * manual_kl(outer_clean, adv)
    expected.backward()
    train_calls = [call for call in model.calls if call[0]]
    assert len(train_calls) == 3, 'Author outer procedure has three separate training forwards'
    for _, _, observed_mask in model.calls:
        torch.testing.assert_close(observed_mask, mask)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(logits, natural)
    for p, q in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=2e-5, atol=1e-6)
    for p, q in zip(model.buffers(), reference.buffers()):
        torch.testing.assert_close(p, q)


@pytest.mark.parametrize('binary', [False, True])
def test_pgd_two_step_inner_and_detached_outer_gradient(monkeypatch, binary):
    class LinearHead(nn.Module):
        def __init__(self):
            super().__init__(); self.w = nn.Parameter(torch.tensor(1., dtype=torch.float64))
        def forward(self, x):
            z = self.w * x
            return z if binary else torch.cat((torch.zeros_like(z), z), 1)
    model = LinearHead()
    x = torch.tensor([[.7]], dtype=torch.float64)
    y = torch.tensor([1])
    # Isolate the controlled zero-start subcase; the seeded real start is separate.
    monkeypatch.setattr(torch.Tensor, 'uniform_', lambda self, *a, **kw: self.zero_())
    delta = r._pgd_delta(model, x, y, .3, .1, 2)
    torch.testing.assert_close(delta, torch.tensor([[-.2]], dtype=torch.float64))
    assert not delta.requires_grad and model.w.grad is None
    step = r.make_step_fn('pgd', wrapper=PyTorchModelWrapper(model), epsilon=.3,
        alpha=.1, steps=2, trades_beta=0., perturbation_mask_fn=None)
    loss, logits = step(model, x, y)
    assert loss.item() == pytest.approx(.47407698418010663, abs=2e-8)
    loss.backward()
    assert model.w.grad.item() == pytest.approx(.5 * (1 / (1 + np.exp(-.5)) - 1), abs=2e-8)
    torch.optim.SGD(model.parameters(), lr=.2).step()
    assert model.w.item() == pytest.approx(1 - .2 * .5 * (1 / (1 + np.exp(-.5)) - 1), abs=1e-8)


@pytest.mark.parametrize('flat', [False, True])
@pytest.mark.parametrize('immutable', [None, []])
def test_pgd_seed_projection_ownership_immutable_and_occupancy(flat, immutable):
    names = ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')
    class Norm:
        mean = np.zeros(6); std = np.ones(6)
    x = torch.ones(5, 20, 6)
    x[:, :, 2] = 0; x[:, 1::2, 2] = 1
    valid = torch.arange(20)[None] < torch.tensor([0, 1, 3, 19, 20])[:, None]
    if flat: x = x.flatten(1)
    endpoint = _make_endpoint_perturbation_mask_fn(names, Norm(), immutable_features=immutable)
    def edit(a, b):
        return _batch_packet_mask(a, b, base_mask_fn=endpoint, packet_valid_mask=valid)
    model = nn.Sequential(nn.Flatten(), nn.Linear(120, 2))
    state = copy.deepcopy(model.state_dict())
    torch.manual_seed(81)
    first = r._pgd_delta(model, x, torch.ones(5, dtype=torch.long), .2, .05, 3, edit, valid)
    torch.manual_seed(81)
    second = r._pgd_delta(model, x, torch.ones(5, dtype=torch.long), .2, .05, 3, edit, valid)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    view = first.reshape(5, 20, 6)
    assert view.abs().max() <= .2
    assert not view[~valid].any()
    assert not view[x.reshape(5, 20, 6)[:, :, 2] == 1].any()
    assert not view[:, :, [2, 4]].any()
    assert model.training and all(p.grad is None for p in model.parameters())
    for k, v in state.items(): torch.testing.assert_close(v, model.state_dict()[k])
    zero = r._pgd_delta(model, x, torch.ones(5, dtype=torch.long), 0., .1, 2, edit, valid)
    assert not zero.any()


@pytest.mark.parametrize('mode,key,value', [(mode, key, value)
    for mode in ('pgd', 'trades') for key, value in
    [('epsilon', float('nan')), ('alpha', float('nan')), ('steps', 1.5), ('beta', float('inf'))]
    if mode == 'trades' or key != 'beta'])
def test_robust_parameters_fail_closed(mode, key, value):
    model = nn.Linear(2, 2)
    params = dict(epsilon=.1, alpha=.01, steps=1, beta=1.)
    params[key] = value
    with pytest.raises(ValueError):
        if mode == 'pgd':
            r._pgd_delta(model, torch.ones(2, 2), torch.ones(2, dtype=torch.long),
                params['epsilon'], params['alpha'], params['steps'])
        else:
            r._trades_loss_and_logits(PyTorchModelWrapper(model), torch.ones(2, 2),
                torch.ones(2, dtype=torch.long), epsilon=params['epsilon'],
                step_size=params['alpha'], steps=params['steps'], beta=params['beta'])


def lee_fixture(magnitude=0.):
    model = nn.Sequential(nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False),
                          nn.Linear(1, 2, bias=False))
    with torch.no_grad():
        model[0].weight.fill_(1.); model[1].weight.fill_(2.)
    wrapper = PyTorchModelWrapper(model)
    train = torch.tensor([[0.], [2.], [4.], [6.]])
    labels = torch.tensor([0, 0, 1, 1])
    def loader(x, ids):
        return DataLoader(TensorDataset(x, labels, torch.ones(4, 1, dtype=torch.bool),
            torch.tensor(ids), torch.ones_like(x, dtype=torch.bool)), batch_size=2)
    det = LeeMultilayerMahalanobis(covariance_ridge=.1, preprocessing_magnitude=magnitude)
    det.fit(loader(train, [10, 11, 12, 13]), wrapper,
        registered_train_ids=('10', '11', '12', '13'), registered_split_manifest_sha256='a'*64)
    return det, wrapper, loader(train + .3, [20, 21, 22, 23]), loader(train + 1.2, [20, 21, 22, 23])


def calibrate_lee(det, wrapper, clean, adv, **overrides):
    from lee_test_contract import equation_receipt
    args = dict(calibration_receipt=equation_receipt(det,clean,adv),partition='validation', membership_sha256=_digest_strings(('20','21','22','23')),
        registered_validation_ids=('20','21','22','23'), registered_split_manifest_sha256='a'*64,
        attack_source='registered_independent_surrogate:nids.pt:' + 'b'*64 + ':targeted_fgsm_eps0.01')
    args.update(overrides)
    return det.calibrate(clean, adv, wrapper, **args)


def test_lee_exact_gaussians_nearest_class_and_logistic_affine():
    det, wrapper, clean, adv = lee_fixture()
    assert det.layers_ == ['0', '1']
    np.testing.assert_allclose(det.means_['0'], [[1.], [5.]])
    np.testing.assert_allclose(det.means_['1'], [[2.], [10.]])
    np.testing.assert_allclose(det.precisions_['0'], [[1/1.1]], rtol=1e-14)
    np.testing.assert_allclose(det.precisions_['1'], [[1/4.1]], rtol=1e-14)
    raw = det.raw_layer_scores(torch.tensor([[2.], [4.]]), wrapper)
    np.testing.assert_allclose(raw, [[-1/1.1, -4/4.1]]*2, rtol=1e-14)
    calibrate_lee(det, wrapper, clean, adv)
    det.calibration_coef_ = np.array([.7, -.2]); det.calibration_intercept_ = .3
    score = det.score(torch.tensor([[2.], [4.]]), wrapper)
    affine = raw @ np.array([.7, -.2]) + .3
    np.testing.assert_allclose(score, 1/(1+np.exp(-affine)), rtol=1e-14)


@pytest.mark.parametrize('chunk', [1, 2, 7])
@pytest.mark.parametrize('magnitude', [0., .1])
def test_lee_virtual_gradient_costs_chunk_invariance_and_reload(chunk, magnitude, monkeypatch):
    det, wrapper, clean, adv = lee_fixture(magnitude)
    calibrate_lee(det, wrapper, clean, adv)
    inputs = torch.tensor([[2.], [4.], [2.], [4.]])
    allowed = torch.tensor([[True], [True], [False], [False]])
    original = inputs.clone(); seen = []
    extraction = wrapper.extract_intermediate_features
    def observe(x, **kw):
        seen.append((kw.get('differentiable', False), torch.as_tensor(x).detach().clone()))
        return extraction(x, **kw)
    monkeypatch.setattr(wrapper, 'extract_intermediate_features', observe)
    raw = det.raw_layer_scores(inputs, wrapper, score_perturbation_mask=allowed)
    if magnitude:
        np.testing.assert_allclose(raw, [[-.9**2/1.1, -1.8**2/4.1]]*2 + [[-1/1.1, -4/4.1]]*2,
            atol=2e-7, rtol=2e-7)
        assert len(seen) == 4 and [a for a, b in seen] == [True, False, True, False]
    det.score_batch_size = chunk
    seen.clear()
    actual = det.score(inputs, wrapper, score_perturbation_mask=allowed)
    assert det.last_detector_gradient_forward_records == (8 if magnitude else 0)
    assert det.last_detector_inference_records == (8 if magnitude else 4)
    assert sum(len(x) for grad, x in seen if grad) == det.last_detector_gradient_forward_records
    assert sum(len(x) for grad, x in seen if not grad) == det.last_detector_inference_records
    other = LeeMultilayerMahalanobis(); other.load_state_dict(det.state_dict(),expected_context=det.calibration_receipt['context'],expected_receipt_sha256=det.state_dict()['calibration_receipt_sha256'])
    other.score_batch_size = 4
    np.testing.assert_allclose(other.score(inputs, wrapper, score_perturbation_mask=allowed), actual)
    torch.testing.assert_close(inputs, original)
    assert all(p.grad is None for p in wrapper.model.parameters())


@pytest.mark.parametrize('source', ['', 'untrusted_target_oracle', 'registered_independent_surrogate:forged'])
def test_lee_untrusted_calibration_source_rejected(source):
    det, wrapper, clean, adv = lee_fixture()
    with pytest.raises(ValueError, match='source|surrogate'):
        calibrate_lee(det, wrapper, clean, adv, attack_source=source)


@pytest.mark.parametrize('field,value', [('calibration_intercept', float('nan')),
    ('score_batch_size', 0), ('covariance_ridge', float('nan')),
    ('calibration_membership_sha256', 'bad'), ('class_labels', [0, 0]),
    ('calibration_attack_source', 'untrusted_target_oracle'), ('n_fit_samples', 0)])
def test_lee_corrupted_checkpoint_rejected(field, value):
    det, wrapper, clean, adv = lee_fixture()
    calibrate_lee(det, wrapper, clean, adv)
    state = det.state_dict(); state[field] = value
    with pytest.raises(ValueError): LeeMultilayerMahalanobis().load_state_dict(state,expected_context=det.calibration_receipt['context'],expected_receipt_sha256=det.state_dict()['calibration_receipt_sha256'])


@pytest.mark.parametrize('overrides', [dict(partition='test'),
    dict(registered_validation_ids=('20','20','22','23')),
    dict(registered_validation_ids=('10','21','22','23')),
    dict(registered_validation_ids=('90','91','92','93')),
    dict(registered_split_manifest_sha256='c'*64)])
def test_lee_invalid_membership_rejected(overrides):
    det, wrapper, clean, adv = lee_fixture()
    with pytest.raises(ValueError): calibrate_lee(det, wrapper, clean, adv, **overrides)


def test_lee_wrong_mask_and_uncalibrated_scoring_rejected():
    det, wrapper, clean, adv = lee_fixture(.1)
    with pytest.raises(RuntimeError): det.score(torch.ones(2, 1), wrapper)
    with pytest.raises(ValueError):
        det.raw_layer_scores(torch.ones(2, 1), wrapper, valid_mask=torch.ones(3, 1),
            score_perturbation_mask=torch.ones(2, 1))


@pytest.mark.parametrize('bad', ['nonbinary', 'flat_padding'])
def test_lee_flat_preprocessing_rejects_unauthorized_masks(bad):
    wrapper = PyTorchModelWrapper(nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2), nn.Linear(2, 2)))
    det = LeeMultilayerMahalanobis(preprocessing_magnitude=.1)
    det.fit(DataLoader(TensorDataset(torch.randn(8, 2), torch.arange(8)%2), batch_size=4), wrapper)
    mask = torch.tensor([[True, False], [True, True]])
    allowed = torch.ones(2, 2)
    if bad == 'nonbinary': allowed *= 2
    with pytest.raises(ValueError, match='mask|padded|binary'):
        det.raw_layer_scores(torch.ones(2, 2), wrapper, valid_mask=mask,
            score_perturbation_mask=allowed)


def test_pgd_proposal_does_not_update_bn_parameters_or_existing_gradients():
    torch.manual_seed(9)
    model = BNHead(); model.train()
    state = copy.deepcopy(model.state_dict())
    for p in model.parameters(): p.grad = torch.ones_like(p)
    mask = torch.tensor([[True], [False], [True], [True]])
    r._pgd_delta(model, torch.randn(4, 2), torch.tensor([0, 1, 0, 1]), .2, .05, 3,
        valid_mask=mask)
    for key, value in state.items(): torch.testing.assert_close(value, model.state_dict()[key])
    assert model.training and all(not training for training, x, m in model.calls)
    for training, x, observed in model.calls: torch.testing.assert_close(observed, mask)
    for p in model.parameters(): torch.testing.assert_close(p.grad, torch.ones_like(p))


@pytest.mark.parametrize('case', ['duplicate', 'unregistered'])
def test_lee_observed_train_membership_rejected(case):
    det, wrapper, clean, _ = lee_fixture()
    ids = ('20','20','22','23') if case == 'duplicate' else ('90','91','92','93')
    with pytest.raises(ValueError, match='IDs|partition'):
        det.fit(clean, wrapper, registered_train_ids=ids, registered_split_manifest_sha256='a'*64)


@pytest.mark.parametrize('value', [float('nan'), 2.])
def test_empirical_packet_mask_must_be_binary(value):
    from core.exceptions import ConfigurationError
    from defenses.empirical_at import _validated_packet_mask
    with pytest.raises(ConfigurationError, match='binary'):
        _validated_packet_mask(np.full((2, 20), value), sample_count=2, input_shape=(2, 120), feature_count=6)


def test_lee_empty_virtual_score_preserves_layer_axes():
    det, wrapper, _, _ = lee_fixture(.1)
    raw = det.raw_layer_scores(torch.empty(0, 1), wrapper, valid_mask=torch.empty(0, 1, dtype=torch.bool),
        score_perturbation_mask=torch.empty(0, 1, dtype=torch.bool))
    assert raw.shape == (0, 2)
    assert det.last_detector_gradient_forward_records == det.last_detector_inference_records == 0


@pytest.mark.parametrize('corrupt', ['negative_precision', 'fractional_classes'])
def test_lee_checkpoint_gaussian_domain_rejected(corrupt):
    det, wrapper, clean, adv = lee_fixture()
    calibrate_lee(det, wrapper, clean, adv)
    state = det.state_dict()
    if corrupt == 'negative_precision': state['precisions']['0'] *= -1
    else: state['class_labels'] = np.array([.1, 1.9])
    with pytest.raises(ValueError): LeeMultilayerMahalanobis().load_state_dict(state,expected_context=det.calibration_receipt['context'],expected_receipt_sha256=det.state_dict()['calibration_receipt_sha256'])


@pytest.mark.parametrize('value', [float('nan'), float('inf')])
@pytest.mark.parametrize('loss', ['ce', 'kl'])
def test_robust_nonfinite_logits_reject_before_update(value, loss):
    logits = torch.tensor([[value, .1]], requires_grad=True)
    with pytest.raises(ValueError, match='finite'):
        if loss == 'ce': r._classification_loss(logits, torch.tensor([1]))
        else: r._kl_from_logits(logits, torch.tensor([[.2, .4]]))


@pytest.mark.parametrize('mode', ['pgd', 'trades'])
def test_robust_nonfinite_input_gradient_fails_before_outer_forward(mode):
    class BadDerivative(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x): return x.clone()
        @staticmethod
        def backward(ctx, gradient): return torch.full_like(gradient, float('nan'))
    class Model(nn.Module):
        def __init__(self):
            super().__init__(); self.head = nn.Linear(2, 2); self.modes = []
        def forward(self, x):
            self.modes.append(self.training)
            return self.head(BadDerivative.apply(x))
    model = Model(); wrapper = PyTorchModelWrapper(model); model.train()
    with pytest.raises(ValueError, match='finite'):
        if mode == 'pgd': r._pgd_delta(model, torch.ones(2, 2), torch.ones(2, dtype=torch.long), .1, .01, 1)
        else: r._trades_loss_and_logits(wrapper, torch.ones(2, 2), torch.ones(2, dtype=torch.long),
            epsilon=.1, step_size=.01, steps=1, beta=1.)
    assert model.training and not any(model.modes)
    assert all(p.grad is None for p in model.parameters())


def test_corrections_review_validator_rejects_binary_nonprefix():
    """Reconstructed control; the review's original probe file was absent."""
    from core.exceptions import ConfigurationError
    from defenses.empirical_at import _validated_packet_mask
    mask = np.zeros((1, 20), dtype=bool)
    mask[0, [0, 2]] = True
    with pytest.raises(ConfigurationError, match='prefix'):
        _validated_packet_mask(mask, sample_count=1, input_shape=(1, 120), feature_count=6)


@pytest.mark.parametrize('flat', [False, True])
@pytest.mark.parametrize('dtype', [np.bool_, np.int64, np.float64])
def test_corrections_all_prefix_lengths_and_explicit_binary_conversion(flat, dtype):
    from defenses.empirical_at import _validated_packet_mask
    mask = (np.arange(20)[None, :] < np.arange(21)[:, None]).astype(dtype)
    before = mask.copy()
    shape = (21, 120) if flat else (21, 20, 6)
    result = _validated_packet_mask(mask, sample_count=21, input_shape=shape, feature_count=6)
    assert result.dtype == torch.bool and result.shape == (21, 20)
    np.testing.assert_array_equal(result.numpy(), before)
    np.testing.assert_array_equal(mask, before)


@pytest.mark.parametrize('case', ['missing', 'nonprefix', 'two', 'nan', 'one_column',
    'wrong_n', 'wrong_t', 'oversized_t', 'wrong_features'])
@pytest.mark.parametrize('flat', [False, True])
def test_corrections_invalid_authoritative_mask_domain(case, flat):
    from core.exceptions import ConfigurationError
    from defenses.empirical_at import _validated_packet_mask
    mask = np.arange(20)[None, :] < np.array([0, 1, 3, 19, 20])[:, None]
    shape = (5, 120) if flat else (5, 20, 6)
    if case == 'missing': mask = None
    elif case == 'nonprefix': mask[2, 1] = False
    elif case == 'two': mask = mask.astype(int); mask[1, 0] = 2
    elif case == 'nan': mask = mask.astype(float); mask[1, 0] = np.nan
    elif case == 'one_column': mask = mask[:, :1]
    elif case == 'wrong_n': mask = mask[:-1]
    elif case == 'wrong_t': mask = mask[:, :19]
    elif case == 'oversized_t':
        mask = np.ones((5, 21), dtype=bool)
        shape = (5, 126) if flat else (5, 21, 6)
    with pytest.raises(ConfigurationError):
        _validated_packet_mask(mask, sample_count=5, input_shape=shape,
            feature_count=7 if case == 'wrong_features' else 6)


def test_corrections_strict_gate_declaration_preserves_admission():
    from constraints.gatekeeper import UniversalConstraintGatekeeper
    from core.dual_representation import encode_normalized32
    names = ('PL','IAT','DIR','WIN','FLG','TTL')
    physical = np.tile(np.array([0.,0.,-1.,-1.,-1.,0.]), (3,20,1))
    valid = np.arange(20)[None, :] < np.array([1,3,20])[:, None]
    # Synthetic all-TCP fixture: every occupied field is applicable, while
    # padding is never applicable. The real source authority is tested elsewhere.
    applicable = np.broadcast_to(valid[:, :, None], physical.shape).copy()
    physical[valid] = [100.,1e-210,0.,2048.,2.,64.]
    physical[2,1,2] = 1.
    candidate = physical.copy(); candidate[1,0,1] = -1.; candidate[2,1,0] += 1.
    encoded = encode_normalized32(candidate, names, np.zeros(6), np.ones(6))
    outcomes = [UniversalConstraintGatekeeper(strict=strict,
        normalization_mean=np.zeros(6), normalization_std=np.ones(6)).validate(
            encoded, names, valid_mask=valid, original_physical=physical,
            authoritative_physical=candidate,
            source_applicable=applicable) for strict in (False, True)]
    np.testing.assert_array_equal(outcomes[0].accepted, [True,False,False])
    np.testing.assert_array_equal(outcomes[0].accepted, outcomes[1].accepted)
    assert outcomes[0].realizability_rate == outcomes[1].realizability_rate
    assert [(v.rule, v.indices.tolist()) for v in outcomes[0].violations] == [(v.rule, v.indices.tolist()) for v in outcomes[1].violations]
    assert [o.metadata['strict'] for o in outcomes] == [False,True]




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
