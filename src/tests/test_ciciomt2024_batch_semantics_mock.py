"""Harmless batch/RNG probes; not published-method or model qualification."""

import numpy as np
import torch
import torch.nn.functional as F


def _torch_batch_noise(lengths, *, seed=42, width=6):
    start = 0
    parts = []
    for size in lengths:
        rng = torch.Generator(device='cpu')
        rng.manual_seed(seed + start)  # EvaluationEngine's existing per-batch seed law
        parts.append(torch.empty((size, width)).uniform_(-0.2, 0.2, generator=rng))
        start += size
    return torch.cat(parts)


def test_original_seed_plus_batch_offset_noise_is_repeatable_but_not_rebatch_invariant():
    intact = _torch_batch_noise([4]); split = _torch_batch_noise([2, 2])
    assert torch.equal(intact, _torch_batch_noise([4]))
    assert torch.equal(split, _torch_batch_noise([2, 2]))
    assert not torch.equal(intact[2:], split[2:])
    # This rejects blanket eligible rebatching for PGD and diffusion's
    # batch-shaped draws, not a claim about their adversarial effectiveness.


def test_deterministic_separable_signed_gradient_mock_is_row_local_conditionally():
    # No checkpoint or method.generate invocation: a fixed affine operator
    # with eval-mode semantics tests only the necessary independence premise.
    weights = torch.tensor([[.2, -.3, .7], [-.5, .4, .1]])
    inputs = torch.tensor([[1., 2., 3.], [3., 1., 2.], [4., 3., 2.], [2., 4., 1.]])
    labels = torch.tensor([0, 1, 0, 1])

    def signs(x, y):
        leaf = x.clone().requires_grad_(True)
        objective = F.cross_entropy(F.linear(leaf, weights), y, reduction='mean')
        return torch.autograd.grad(objective, leaf)[0].sign()

    batched = signs(inputs, labels)
    isolated = torch.cat([signs(inputs[i:i+1], labels[i:i+1]) for i in range(len(inputs))])
    assert torch.equal(batched, isolated)
    # The mock does not establish that an arbitrary trained model or runtime
    # is batch-independent, nor does it release actual FGSM/BIM evaluation.


def test_cw_shared_early_stop_and_a2pm_shared_patience_can_change_with_cohort():
    # C&W's actual source compares aggregate objective to its previous loss.
    previous_per_row = np.array([3.0, 3.0]); current_per_row = np.array([2.0, 4.0])
    def abort(previous, current):
        return current > previous * 0.9999
    assert abort(current_per_row.sum(), current_per_row.sum())
    assert not abort(previous_per_row[0], current_per_row[0])
    assert abort(previous_per_row[1], current_per_row[1])
    # A2PM's source resets shared patience when ANY active row evades.
    success_one_step = np.array([False, True])
    assert bool(success_one_step.any())
    assert not bool(success_one_step[:1].any())


def test_single_rng_for_multiple_rows_has_order_dependent_draw_assignment():
    def draws(order):
        rng = np.random.default_rng(7)
        return {source: float(rng.random()) for source in order}
    forward = draws([0, 1, 2]); reverse = draws([2, 1, 0])
    assert forward[0] != reverse[0]
    assert draws([0, 1, 2]) == forward
