"""Synthetic report comparisons and real Pointwise receipt metadata only."""
from copy import deepcopy
import json

import numpy as np
import pytest

from attacks.budget_mode import attack_receipt
from attacks.feature_space.nids_constrained_pointwise import NIDSConstrainedPointwiseAttack
from fixtures.ciciomt2024.comparison_registry import comparison_directories, commit_comparison_fixtures
from scripts.paired_compare import _COMMON_PROTOCOL_KEYS, compare_run_dirs
from test_pointwise_saved_seed_pipeline import Decision, NAMES, physical_source

HARD = dict(norm='linf', epsilon=.10, domain='normalized_float32',
            normalization_role='authorized_surrogate_or_attack', normalization_sha256='a'*64)


def reports(tmp_path, left_budget, right_budget, *, left_extra=None, right_extra=None, missing=()):
    roots = comparison_directories(tmp_path, ('left', 'right'))
    for i, (root, budget, extra) in enumerate(zip(roots, (left_budget, right_budget),
                                                   (left_extra, right_extra))):
        protocol = {key: 'same' for key in _COMMON_PROTOCOL_KEYS}
        protocol.update(target_label=0, strict_constraints=True, budget_profile='research',
                        comparable_budget_id='same_owner_certified_id', final_hard_budget=budget,
                        attack_name=('fgsm' if i == 0 else 'pgd'))
        protocol.update(extra or {})
        if i in missing:
            protocol.pop('final_hard_budget')
        folder = root / 'per_seed'
        folder.mkdir(parents=True)
        (folder / 'evaluate_seed_1.json').write_text(json.dumps({
            'protocol': protocol, 'target_model': 'random_forest'}))
        np.savez_compressed(folder / 'matched_outcomes_seed1.npz',
            sample_ids=np.array(['a', 'b', 'c']), true_labels=np.array([1,1,0]),
            clean_predictions=np.array([1,1,0]), group_ids=np.array(['g1','g2','g2']),
            accepted_mask=np.ones(3, dtype=bool), scored_mask=np.ones(3, dtype=bool),
            constraint_gated_defended_predictions=np.array([i,1,0]))
    commit_comparison_fixtures(*roots)
    return roots


@pytest.mark.parametrize('budget', [HARD, None])
def test_matching_explicit_budget_contracts(tmp_path, budget):
    result = compare_run_dirs(*reports(tmp_path, budget, deepcopy(budget)), replicates=10)
    assert result['status'] == 'verified_paired'
    assert result['final_hard_budgets_by_seed'] == {1: budget}


@pytest.mark.parametrize('right', [dict(HARD, epsilon=.20), dict(HARD, norm='l2'),
    dict(HARD, domain='other'), dict(HARD, normalization_sha256='b'*64),
    dict(HARD, normalization_role='target'), None])
def test_owner_label_cannot_override_final_hard_budget(tmp_path, right):
    with pytest.raises(ValueError, match='final_hard_budget differs'):
        compare_run_dirs(*reports(tmp_path, HARD, right), replicates=10)


@pytest.mark.parametrize('missing', [(0,), (1,), (0,1)])
def test_missing_final_budget_is_not_explicit_null(tmp_path, missing):
    with pytest.raises(ValueError, match='explicit final_hard_budget required'):
        compare_run_dirs(*reports(tmp_path, None, None, missing=missing), replicates=10)


def test_incomplete_matching_hard_budget_not_certified(tmp_path):
    partial = dict(norm='linf', epsilon=.1)
    with pytest.raises(ValueError, match='incomplete final_hard_budget'):
        compare_run_dirs(*reports(tmp_path, partial, partial), replicates=10)


def pointwise_attack(mode='unbounded', relative=None):
    return NIDSConstrainedPointwiseAttack(budget_mode=mode, relative_init_fraction=relative,
        feature_names=NAMES, immutable_features=('DIR','FLG'), physical_finalizer='lattice',
        clip_ranges={'PL':(0.,1500.), 'IAT':(0.,1e6), 'WIN':(0.,65535.), 'TTL':(0.,255.)},
        max_queries=20, init_queries=10, binary_steps=3).bind_model(Decision())


@pytest.mark.parametrize('mode,relative,provider,initialization', [
    ('native', None, None, 'uniform_epsilon_intersection_then_round'),
    ('unbounded', None, None, 'uniform_legal_support_then_round'),
    ('unbounded', .5, None, 'source_relative'),
    ('unbounded', None, 'a2pm', 'external_adversarial_seed'),
    ('unbounded', None, 'nids_gan', 'external_adversarial_seed'),
    ('native', None, 'nids_gan', 'external_adversarial_seed'),
])
def test_actual_pointwise_generation_receipt(mode, relative, provider, initialization):
    source, valid, applicable = physical_source()
    attack = pointwise_attack(mode, relative)
    kwargs = {}
    if provider:
        candidate = source.copy()
        candidate[0,0,1] = .025
        kwargs.update(_pointwise_starting_candidates=candidate, _pointwise_seed_provider=provider,
                      _pointwise_seed_admitted=np.array([True]),
                      _pointwise_seed_queries=np.array([3], dtype=np.int64))
    result = attack.generate(source, np.array([1]), valid_mask=valid, _source_applicable=applicable,
        normalization_mean=np.zeros(6, dtype=np.float32), normalization_std=np.ones(6, dtype=np.float32),
        _clean_authoritative_physical=source, **kwargs)
    receipt = result.metadata['budget_contract']
    assert receipt == attack_receipt(attack, seed_provider=provider)
    assert receipt['initialization'] == initialization
    assert receipt['relative_fraction'] == relative
    assert receipt['seed_provider'] == provider
    assert receipt['zero_source'] == ('frozen' if relative is not None else None)
    assert (receipt['final_hard_budget'] is None) == (mode == 'unbounded')


def pointwise_protocol(receipt):
    return dict(attack_name='nids_constrained_pointwise', budget_contract=receipt,
                target_defense_mode='none', target_architecture_params_sha256='same')


@pytest.mark.parametrize('mode',['attack','defense'])
def test_same_pointwise_name_does_not_certify_distinct_treatments(tmp_path, mode):
    standalone = pointwise_protocol(attack_receipt(pointwise_attack(relative=.5)))
    hybrid = pointwise_protocol(attack_receipt(pointwise_attack(), seed_provider='a2pm'))
    with pytest.raises(ValueError, match='Pointwise treatments differ'):
        compare_run_dirs(*reports(tmp_path, None, None, left_extra=standalone, right_extra=hybrid),
                         mode=mode, replicates=10)


@pytest.mark.parametrize('mode',['attack','defense'])
def test_identical_pointwise_receipts_can_pair(tmp_path, mode):
    hybrid = pointwise_protocol(attack_receipt(pointwise_attack(), seed_provider='a2pm'))
    result = compare_run_dirs(*reports(tmp_path, None, None, left_extra=hybrid,
                                      right_extra=deepcopy(hybrid)), mode=mode, replicates=10)
    assert result['final_hard_budgets_by_seed'] == {1: None}


def test_unidentified_pointwise_receipts_are_not_matched(tmp_path):
    previous = pointwise_protocol({'initialization': 'uniform_legal_support_then_round'})
    with pytest.raises(ValueError, match='explicit Pointwise treatment required'):
        compare_run_dirs(*reports(tmp_path, None, None, left_extra=previous,
                                  right_extra=previous), replicates=10)
