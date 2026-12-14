"""Model-free controls for the existing matched-outcomes reporting adapter."""

import numpy as np
import pytest

from evaluator.engine import build_feature_preflight_ledger, completed_feature_outcome_columns


def _ledger(n=4, *, unsupported=None):
    return build_feature_preflight_ledger(
        source_ids=[f'{i+1:064x}' for i in range(n)], method_id='fgsm',
        unsupported=unsupported,
    )


def _columns(ledger, *, accepted=None, scored=None, noop=None, queries=None,
             strict=True, ids=None):
    n = len(ledger.rows)
    return completed_feature_outcome_columns(
        ledger, source_ids=([row.registered_source_id for row in ledger.rows]
                            if ids is None else ids),
        accepted=np.ones(n, dtype=bool) if accepted is None else accepted,
        scored=np.ones(n, dtype=bool) if scored is None else scored,
        physical_noop=np.zeros(n, dtype=bool) if noop is None else noop,
        inference_queries=queries, strict_constraints=strict,
    )


def test_completed_run_separates_actual_noop_gate_reject_and_diagnostic_score():
    ledger = _ledger()
    columns = _columns(
        ledger,
        accepted=np.array([True, False, True, False]),
        scored=np.array([True, False, True, False]),
        noop=np.array([False, True, True, False]),
        queries=np.array([3, 0, 5, 1], dtype=np.int64),
        strict=True,
    )
    assert columns['generation_attempted_mask'].tolist() == [True] * 4
    assert columns['generation_physical_noop_mask'].tolist() == [False, True, True, False]
    assert columns['per_flow_execution_stage'].tolist() == [
        'GENERATED_GATE_ACCEPTED_SCORED',
        'GENERATED_NOOP_GATE_REJECTED_UNSCORED',
        'GENERATED_NOOP_GATE_ACCEPTED_SCORED',
        'GENERATED_GATE_REJECTED_UNSCORED',
    ]
    assert columns['selection_index'].tolist() == list(range(4))
    assert columns['registered_source_id'].tolist() == [r.registered_source_id for r in ledger.rows]
    assert columns['surrogate_inference_queries_per_sample'].tolist() == [3, 0, 5, 1]


def test_non_strict_diagnostic_scores_independently_rejected_candidates():
    columns = _columns(_ledger(2), accepted=np.array([True, False]),
                       scored=np.array([True, True]), strict=False)
    assert columns['per_flow_execution_stage'].tolist() == [
        'GENERATED_GATE_ACCEPTED_SCORED',
        'GENERATED_GATE_REJECTED_DIAGNOSTIC_SCORED',
    ]


def test_completed_run_rejects_missing_scores_after_gate_or_diagnostic():
    with pytest.raises(ValueError, match='score|gate'):
        _columns(_ledger(2), accepted=np.array([True, True]),
                 scored=np.array([True, False]), strict=True)
    with pytest.raises(ValueError, match='score|diagnostic'):
        _columns(_ledger(2), accepted=np.array([True, False]),
                 scored=np.array([True, False]), strict=False)


def test_unattributed_queries_do_not_mean_zero_gradient_or_inference_cost():
    columns = _columns(_ledger(2), queries=None)
    assert columns['surrogate_inference_queries_per_sample'].tolist() == [-1, -1]
    assert columns['generation_attempted_mask'].tolist() == [True, True]


def test_held_or_mixed_preflight_never_becomes_a_completed_attack():
    ledger = _ledger(3, unsupported={1: 'METHOD_BOX'})
    with pytest.raises(ValueError, match='preflight|held|supported'):
        _columns(ledger)


def test_identity_and_strict_gate_mismatch_fail_closed():
    ledger = _ledger(3)
    with pytest.raises(ValueError, match='identity|order'):
        _columns(ledger, ids=[r.registered_source_id for r in ledger.rows][::-1])
    with pytest.raises(ValueError, match='strict|scored|gate'):
        _columns(ledger, accepted=np.array([True, False, True]),
                 scored=np.array([True, True, True]), strict=True)


@pytest.mark.parametrize('bad', [
    np.array([1, 0], dtype=np.int64),
    np.zeros((2, 1), dtype=bool),
    np.zeros((1,), dtype=bool),
])
def test_non_boolean_or_misaligned_stage_masks_rejected(bad):
    with pytest.raises((ValueError, TypeError), match='mask|boolean|length|shape'):
        _columns(_ledger(2), noop=bad)


@pytest.mark.parametrize('queries', [
    np.array([-1, 2], dtype=np.int64),
    np.array([0.0, 2.0], dtype=np.float64),
    np.array([1], dtype=np.int64),
])
def test_invalid_attributed_query_counts_rejected(queries):
    with pytest.raises((ValueError, TypeError), match='quer|shape|nonnegative'):
        _columns(_ledger(2), queries=queries)


def test_empty_preflight_valid_but_no_completed_run():
    with pytest.raises(ValueError, match='empty|nonempty'):
        _columns(_ledger(0))


def test_existing_matched_outcomes_npz_accepts_source_ordered_stage_columns(tmp_path):
    ledger = _ledger(3)
    observed = _columns(
        ledger, accepted=np.array([True, False, True]),
        scored=np.array([True, False, True]),
        noop=np.array([False, True, False]),
        queries=None)
    path = tmp_path / 'matched_outcomes_seed1.npz'
    # The production workflow already writes this NPZ; the adapter extends
    # its arrays rather than creating a parallel evaluation receipt.
    np.savez_compressed(
        path,
        sample_ids=np.array([row.registered_source_id for row in ledger.rows]),
        accepted_mask=np.array([True, False, True]),
        scored_mask=np.array([True, False, True]),
        **{key: value for key, value in observed.items()
           if key != 'surrogate_inference_queries_per_sample'},
        surrogate_inference_queries_per_sample=observed['surrogate_inference_queries_per_sample'],
    )
    with np.load(path) as loaded:
        assert loaded['registered_source_id'].tolist() == loaded['sample_ids'].tolist()
        assert loaded['generation_attempted_mask'].sum() == 3
        assert loaded['per_flow_execution_stage'][1] == 'GENERATED_NOOP_GATE_REJECTED_UNSCORED'
        assert loaded['surrogate_inference_queries_per_sample'].tolist() == [-1] * 3
