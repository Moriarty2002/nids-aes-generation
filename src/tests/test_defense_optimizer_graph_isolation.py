"""Repeated bounded PGD/TRADES steps: graph release and source immutability.

These are synthetic objective/resource checks, not research effectiveness data.
"""

from __future__ import annotations

import gc
import json
import resource
import tracemalloc
import weakref

import numpy as np
import pytest
import torch
from torch import nn

from defenses.empirical_at import _make_endpoint_perturbation_mask_fn
from defenses.robust_optimization import make_step_fn
from models.trainer import _batch_packet_mask
from models.wrapper import PyTorchModelWrapper

pytestmark = pytest.mark.held_workstream


@pytest.mark.parametrize('mode', ['pgd', 'trades'])
def test_repeated_masked_updates_release_graph_and_preserve_sources(mode):
    """No stored inner graphs across independent minibatch optimizer updates."""
    torch.manual_seed(39)
    x = torch.zeros(4, 20, 6, dtype=torch.float32)
    x[:, 0, 0] = 100.
    x[:, 0, 5] = 64.
    x[:, 0, 3:5] = -1.  # non-TCP WIN/FLG remain authoritative sentinels
    x[1::2, 0, 3:5] = 0.  # valid TCP WIN/FLG=0
    original = x.clone()
    y = torch.tensor([1, 0, 1, 0], dtype=torch.long)
    occupied = torch.zeros(4, 20, dtype=torch.bool)
    occupied[:, 0] = True
    applicable = torch.zeros(4, 20, 6, dtype=torch.bool)
    applicable[:, 0, [0, 1, 2, 5]] = True
    applicable[1::2, 0, 3:5] = True

    names = ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')
    normalization = type('Norm', (), {'mean': np.zeros(6), 'std': np.ones(6)})()
    endpoint = _make_endpoint_perturbation_mask_fn(names, normalization)

    def effective_mask(a, b):
        return _batch_packet_mask(
            a, b, base_mask_fn=endpoint, packet_valid_mask=occupied,
            packet_applicable_mask=applicable,
        )

    model = nn.Sequential(nn.Flatten(), nn.Linear(120, 12), nn.ReLU(), nn.Linear(12, 2))
    wrapper = PyTorchModelWrapper(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
    step = make_step_fn(
        mode, wrapper=wrapper, epsilon=.02, alpha=.01, steps=2,
        trades_beta=2., perturbation_mask_fn=effective_mask,
    )
    gc.collect()
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    try:
        last_weakrefs = []
        for _ in range(20):
            optimizer.zero_grad(set_to_none=True)
            loss, logits = step(model, x, y, effective_mask, occupied)
            assert loss.ndim == 0 and torch.isfinite(loss)
            loss.backward()
            assert all(p.grad is not None and not p.grad.requires_grad
                       and p.grad.grad_fn is None for p in model.parameters())
            optimizer.step()
            last_weakrefs = [weakref.ref(loss), weakref.ref(logits)]
            del loss, logits
        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        assert all(ref() is None for ref in last_weakrefs), 'Autograd graph retained after update'
        assert torch.equal(x, original), 'Robust optimizer mutated its pristine source'
        after, peak = tracemalloc.get_traced_memory()
        print('ITER4_RESOURCE ' + json.dumps({
            'mode': mode, 'updates': 20, 'retained_python_bytes': after-before,
            'tracemalloc_peak_bytes': peak,
            'process_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }, sort_keys=True))
        # An operational sanity bound only; this does not prove a long-run leak absence.
        assert after-before < 5_000_000
    finally:
        tracemalloc.stop()
