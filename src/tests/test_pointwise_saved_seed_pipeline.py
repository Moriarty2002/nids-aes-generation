"""Saved physical seeds are source-bound inputs, not an RF success oracle."""
from __future__ import annotations

import numpy as np
import pytest

from attacks.feature_space.nids_constrained_pointwise import NIDSConstrainedPointwiseAttack
from evaluator.pointwise_seed_cache import load_seed_cache, save_seed_index
from fixtures.ciciomt2024.numerical_source import tcp_applicability

NAMES = ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')


def physical_source():
    source = np.tile(np.array([0., 0., -1., -1., -1., 0.]), (1, 20, 1))
    source[0, 0] = [200., 0., 0., 4000., 2., 64.]
    valid = np.zeros((1, 20), dtype=bool)
    valid[0, 0] = True
    return source, valid, tcp_applicability(valid)


class Decision:
    def __init__(self):
        self.calls = 0

    def predict(self, x):
        self.calls += len(x)
        return np.where(x.reshape(-1, 20, 6)[:, 0, 1] > .01, 0, 1)


def pointwise(source, valid, applicable, *, candidates=None, admitted=None, queries=None,
              max_queries=50, seed_provider='nids_gan'):
    oracle = Decision()
    attack = NIDSConstrainedPointwiseAttack(
        feature_names=NAMES, immutable_features=('DIR', 'FLG'),
        epsilon=.03, max_queries=max_queries, init_queries=10, binary_steps=8,
        target_label=0, physical_finalizer='lattice',
        clip_ranges={'PL': (0., 1500.), 'IAT': (0., 1000000.),
                     'WIN': (0., 65535.), 'TTL': (0., 255.)})
    attack.bind_model(oracle)
    args = {}
    if candidates is not None:
        args.update(_pointwise_starting_candidates=candidates,
                    _pointwise_seed_admitted=admitted,
                    _pointwise_seed_queries=queries,
                    _pointwise_seed_provider=seed_provider)
    result = attack.generate(
        source, np.array([1]), valid_mask=valid, _source_applicable=applicable,
        normalization_mean=np.zeros(6, dtype=np.float32),
        normalization_std=np.ones(6, dtype=np.float32),
        _clean_authoritative_physical=source, **args)
    return result, oracle


def test_saved_seed_refines_benign_surrogate_decision_with_composite_budget():
    source, valid, applicable = physical_source()
    candidates = source.copy()
    candidates[0, 0, 1] = .025
    result, oracle = pointwise(source, valid, applicable, candidates=candidates,
                               admitted=np.array([True]), queries=np.array([3], dtype=np.int64))
    assert result.success_mask.tolist() == [True]
    assert .01 < result.authoritative_physical[0, 0, 1] <= .025
    assert oracle.calls == result.queries[0]
    assert result.queries[0] + 3 <= 50
    counts = result.metadata['method_diagnostics']
    assert counts['saved_seed_surrogate_benign_count'] == 1
    assert counts['saved_seed_pointwise_budget_compatible_count'] == 1
    assert counts['saved_seed_generation_query_count'] == 3


def test_saved_seed_outside_budget_can_refine_into_budget():
    source, valid, applicable = physical_source()
    candidates = source.copy()
    candidates[0, 0, 1] = .2  # Adversarial to surrogate but beyond epsilon .03.
    result, oracle = pointwise(source, valid, applicable, candidates=candidates,
                               admitted=np.array([True]), queries=np.array([3], dtype=np.int64))
    final = result.authoritative_physical[0, 0, 1]
    assert .01 < final <= .03
    assert result.success_mask.tolist() == [True]
    counts = result.metadata['method_diagnostics']
    assert counts['saved_seed_outside_budget_count'] == 1
    assert counts['saved_seed_final_feasible_count'] == 1
    assert result.queries[0] + 3 <= 50
    assert oracle.calls == result.queries[0]


def test_saved_seed_outside_budget_without_feasible_decision_fails_closed():
    source, valid, applicable = physical_source()
    candidates = source.copy()
    candidates[0, 0, 1] = .2
    class DistantDecision:
        def predict(self, x):
            return np.where(x.reshape(-1, 20, 6)[:, 0, 1] > .1, 0, 1)
    from attacks.feature_space.nids_constrained_pointwise import NIDSConstrainedPointwiseAttack
    # The helper's surrogate is swapped only for this synthetic negative control.
    original_bind = NIDSConstrainedPointwiseAttack._require_model
    try:
        NIDSConstrainedPointwiseAttack._require_model = lambda self: DistantDecision()
        result, _ = pointwise(source, valid, applicable, candidates=candidates,
                              admitted=np.array([True]), queries=np.array([0], dtype=np.int64))
    finally:
        NIDSConstrainedPointwiseAttack._require_model = original_bind
    np.testing.assert_array_equal(result.authoritative_physical.view('u8'), source.view('u8'))
    assert result.metadata['method_diagnostics']['saved_seed_surrogate_benign_but_no_feasible_final_count'] == 1


def test_saved_seed_protected_field_is_noop():
    source, valid, applicable = physical_source()
    candidates = source.copy()
    candidates[0, 0, 2] = 1.
    result, oracle = pointwise(source, valid, applicable, candidates=candidates,
                               admitted=np.array([True]), queries=np.array([0], dtype=np.int64))
    np.testing.assert_array_equal(result.authoritative_physical.view('u8'), source.view('u8'))
    assert oracle.calls == 1
    assert not result.success_mask[0]


def test_saved_seed_query_limit_and_unadmitted_fail_closed():
    source, valid, applicable = physical_source()
    candidates = source.copy()
    candidates[0, 0, 1] = .02
    result, oracle = pointwise(source, valid, applicable, candidates=candidates,
                               admitted=np.array([True]), queries=np.array([50], dtype=np.int64))
    assert oracle.calls == 0
    assert result.queries.tolist() == [0]
    np.testing.assert_array_equal(result.authoritative_physical.view('u8'), source.view('u8'))
    result, oracle = pointwise(source, valid, applicable, candidates=candidates,
                               admitted=np.array([False]), queries=np.array([0], dtype=np.int64))
    assert oracle.calls == 1
    np.testing.assert_array_equal(result.authoritative_physical.view('u8'), source.view('u8'))


def test_saved_seed_rejects_malformed_query_claims_and_unknown_provider():
    source, valid, applicable = physical_source()
    for q, provider in ((np.array([-1], dtype=np.int64), 'nids_gan'),
                        (np.array([0.]), 'nids_gan'),
                        (np.array([0], dtype=np.int64), 'not_a_registered_provider')):
        with pytest.raises(ValueError):
            pointwise(source, valid, applicable, candidates=source.copy(),
                      admitted=np.array([True]), queries=q, seed_provider=provider)


def test_seed_cache_roundtrip_and_identity_failure_modes(tmp_path):
    source, valid, applicable = physical_source()
    candidates = source.copy()
    candidates[0, 0, 1] = .02
    directory = tmp_path / 'saved'
    directory.mkdir()
    sink = np.lib.format.open_memmap(directory / 'candidates.npy', dtype=np.float64,
                                     mode='w+', shape=candidates.shape)
    sink[:] = candidates
    sink.flush()
    del sink
    ids = ['a' * 64]
    identity = {key: key + '_registered_value' for key in (
        'experiment_id', 'split_sha256', 'target_state_sha256',
        'surrogate_state_sha256', 'normalization_sha256')}
    save_seed_index(directory, candidates=candidates, clean=source, source_ids=ids,
                    labels=np.array([1]), admitted=np.array([True]),
                    queries=np.array([7], dtype=np.int64), method='a2pm', identity=identity)
    loaded, admitted, q, provider = load_seed_cache(directory, clean=source,
        source_ids=ids, labels=np.array([1]), identity=identity)
    assert provider == 'a2pm' and q.tolist() == [7] and admitted.tolist() == [True]
    np.testing.assert_array_equal(loaded, candidates)
    bad = {**identity, 'surrogate_state_sha256': 'wrong'}
    with pytest.raises(ValueError, match='identity'):
        load_seed_cache(directory, clean=source, source_ids=ids, labels=np.array([1]), identity=bad)
    with pytest.raises(ValueError, match='ordered registered source'):
        load_seed_cache(directory, clean=source, source_ids=['b' * 64], labels=np.array([1]), identity=identity)
    tampered_source = source.copy()
    tampered_source[0, 0, 1] += .001
    with pytest.raises(ValueError, match='source physical'):
        load_seed_cache(directory, clean=tampered_source, source_ids=ids,
                        labels=np.array([1]), identity=identity)
    with pytest.raises(FileExistsError):
        save_seed_index(directory, candidates=candidates, clean=source,
            source_ids=ids, labels=np.array([1]), admitted=np.array([True]),
            queries=np.array([0], dtype=np.int64), method='a2pm', identity=identity)
