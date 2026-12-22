"""Lee source-applicability integration (synthetic miniature, not production results)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core.dual_representation import encode_normalized32
from core.exceptions import ConfigurationError
from core.normalization import FeatureNormalization
from core.packet_schema import CICIOMT2024_FIELDS, CICIOMT2024_PAD_VALUES
from constraints.budget import FinalAttackBudget
from workflow.calibrate_detector import (
    _admit_pair, _clean_admission, _editable_mask,
    _structurally_potential,
)
from evaluator.engine import _batched_detector_score
from defenses.empirical_at import _registered_applicability_for_indices
from test_ciciomt2024_curated_source import miniature, dataset_for

pytestmark = pytest.mark.held_workstream


NAMES = CICIOMT2024_FIELDS
RANGES = {'PL': (0., 1500.), 'IAT': (0., 1e6),
          'WIN': (0., 65535.), 'TTL': (0., 255.)}


def clean_pair(flat):
    padded = [CICIOMT2024_PAD_VALUES[name] for name in NAMES]
    physical = np.broadcast_to(np.array(padded, dtype=np.float64), (2, 20, 6)).copy()
    physical[0, 0] = [100., 0., 0., -1., -1., 64.]  # non-TCP
    physical[1, 0] = [100., 0., 0., 0., 0., 64.]    # TCP WIN/FLG zero is valid
    occupied = np.zeros((2, 20), dtype=np.bool_)
    occupied[:, 0] = True
    applicable = np.zeros((2, 20, 6), dtype=np.bool_)
    applicable[:, 0, [0, 1, 2, 5]] = True
    applicable[1, 0, [3, 4]] = True
    if flat:
        physical = physical.reshape(2, 120)
    norm = FeatureNormalization(np.zeros(6, np.float32), np.ones(6, np.float32), NAMES)
    dataset = SimpleNamespace(pad_values=CICIOMT2024_PAD_VALUES)
    return physical, occupied, applicable, norm, dataset


@pytest.mark.parametrize('flat', [False, True])
def test_lee_non_tcp_clean_range_and_tcp_zero(flat):
    physical, occupied, applicable, norm, dataset = clean_pair(flat)
    for i in range(2):
        accepted, rules = _clean_admission(physical[i:i+1], norm, NAMES,
            occupied[i:i+1], dataset, RANGES, applicable[i:i+1])
        assert accepted, rules
    with pytest.raises(ConfigurationError, match='EVIDENCE_HOLD'):
        _clean_admission(physical[:1], norm, NAMES, occupied[:1], dataset, RANGES)
    for incorrect in (applicable[:1].astype(np.int32), np.ones((1,20), dtype=np.bool_)):
        with pytest.raises(ConfigurationError, match='EVIDENCE_HOLD'):
            _clean_admission(physical[:1], norm, NAMES, occupied[:1], dataset, RANGES, incorrect)


@pytest.mark.parametrize('flat', [False, True])
def test_lee_virtual_score_mask_and_structural_potential(flat):
    physical, occupied, applicable, norm, dataset = clean_pair(flat)
    normalized = encode_normalized32(physical, NAMES, norm.mean, norm.std)
    mask = _editable_mask(normalized, norm, NAMES, occupied, ('DIR','FLG'), applicable)
    mask = mask.reshape(2, 20, 6)
    assert mask[0,0].tolist() == [True,True,False,False,False,True]
    assert mask[1,0].tolist() == [True,True,False,True,False,True]
    assert not mask[:,1:].any()
    for i in range(2):
        result = _structurally_potential(physical[i:i+1], occupied[i:i+1], NAMES,
            ('PL','IAT','TTL','DIR','FLG'), RANGES, applicable[i:i+1])
        assert bool(result) == (i == 1), 'Only TCP can vary WIN in this fixture'
    with pytest.raises(ConfigurationError, match='EVIDENCE_HOLD'):
        _editable_mask(normalized[:1], norm, NAMES, occupied[:1], ('DIR','FLG'))


def test_lee_gate_rejects_non_tcp_win_edit_and_accepts_feasible_pl():
    physical, occupied, applicable, norm, dataset = clean_pair(flat=True)
    original = physical[0:1].copy()
    valid = occupied[:1]
    supp = applicable[:1]
    proposed = original.copy()
    proposed.reshape(1,20,6)[0,0,0] += 1.
    result, restored, enc = _admit_pair(original, proposed, (120,), norm, norm, NAMES,
        valid, dataset, ('DIR','FLG'), RANGES, FinalAttackBudget('linf',2.), supp)
    assert result['D'] and result['G'] and result['P'] and result['S'] and result['Q']
    assert restored[0].reshape(20,6)[0,3] == -1.
    proposed = original.copy()
    proposed.reshape(1,20,6)[0,0,3] = 0.
    rejected, _, _ = _admit_pair(original, proposed, (120,), norm, norm, NAMES,
        valid, dataset, ('DIR','FLG'), RANGES, FinalAttackBudget('linf',2.), supp)
    assert not rejected['G']
    assert any('inapplicable' in reason or 'ciciomt_candidate' in reason for reason in rejected['gate_rules'])


@pytest.mark.parametrize('flatten', [False, True])
def test_lee_source_selection_requires_actual_registered_order(miniature, flatten):
    with dataset_for(miniature, flatten=flatten) as dataset:
        raw, _ = dataset.raw_arrays()
        selected = np.array([4, 1, 7], dtype=np.int64)
        verified = _registered_applicability_for_indices(
            dataset.raw_traffic, raw, dataset.valid_mask, dataset.sample_ids, selected)
        assert verified.shape == (3,20,6) and verified.dtype == np.bool_
        assert not verified[~dataset.valid_mask[selected]].any()
        with pytest.raises(ConfigurationError, match='EVIDENCE_HOLD'):
            _registered_applicability_for_indices(
                None, raw, dataset.valid_mask, dataset.sample_ids, selected)
        perturbed = raw.copy(); perturbed[selected[0]].flat[0] += 1.
        with pytest.raises((ConfigurationError, ValueError)):
            _registered_applicability_for_indices(dataset.raw_traffic, perturbed,
                dataset.valid_mask, dataset.sample_ids, selected)


def test_scoring_helper_preserves_score_mask_row_alignment():
    class Recorder:
        def __init__(self):self.observed=[]
        def score(self, data, model, valid_mask=None, *, score_perturbation_mask=None):
            assert score_perturbation_mask is not None
            self.observed.extend(score_perturbation_mask[:,0].tolist())
            return np.arange(len(data),dtype=np.float64)
    detector = Recorder()
    x = np.arange(6*2,dtype=np.float32).reshape(6,2)
    mask = np.array([[i%2==0,i%3==0] for i in range(6)], dtype=np.bool_)
    score = _batched_detector_score(detector, None, x, 2,
        valid_mask=np.ones((6,1), dtype=np.bool_), score_perturbation_mask=mask)
    assert score.shape == (6,)
    assert detector.observed == mask[:,0].tolist()
