"""Research integrity: differentiable mask propagation, strictness labels,
physical source admission and assumption-aware statistical inference.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from attacks.feature_space.bim import BIMAttack
from attacks.feature_space.cw import CWL2Attack
from attacks.feature_space.deepfool import DeepFoolAttack
from attacks.feature_space.fgsm import FGSMAttack
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.packet_schema import validate_clean_window
from data.ciciomt2024 import SequenceParquetDataset
from evaluator.engine import EvaluationEngine
from evaluator.statistical import (
    IndependentAcquisitionDesign, aggregate_by_seed, compare_against_baseline,
    holm_adjust, paired_record_delta,
)
from models.architectures.lstm import BiLSTMNIDS
from models.wrapper import PyTorchModelWrapper

NAMES = ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')
PADDING = {'PL': 0., 'IAT': 0., 'DIR': -1., 'WIN': -1., 'FLG': -1., 'TTL': 0.}


def physical(lengths):
    result = np.tile(np.array([0., 0., -1., -1., -1., 0.], dtype=np.float64),
                     (len(lengths), 20, 1))
    occupancy = np.zeros((len(lengths), 20), dtype=np.bool_)
    for row, count in enumerate(lengths):
        result[row, :count, :] = [100., 1e-230, 0., 2048., 2., 64.]
        occupancy[row, :count] = True
    return result, occupancy


@pytest.mark.parametrize('attack_name', ('fgsm', 'bim', 'cw', 'deepfool'))
@pytest.mark.parametrize('length', (0, 1, 3, 19, 20))
def test_gradient_surrogate_forwards_receive_exact_packet_mask(attack_name, length):
    torch.manual_seed(9)
    source, valid = physical([length])
    wrapper = PyTorchModelWrapper(BiLSTMNIDS(6, 2, hidden_dim=4, layers=1, dropout=0))
    original_forward = wrapper.forward_differentiable
    masks_seen = []

    def observed_forward(x, valid_mask=None):
        assert valid_mask is not None, 'Mask must reach the differentiable wrapper'
        actual = np.asarray(valid_mask, dtype=np.bool_)
        np.testing.assert_array_equal(actual, valid)
        masks_seen.append(actual.copy())
        return original_forward(x, valid_mask=valid_mask)

    wrapper.forward_differentiable = observed_forward
    params = {'feature_names': NAMES}
    if attack_name == 'fgsm':
        attack = FGSMAttack(epsilon=.01, physical_finalizer='auto',
            immutable_features=('DIR', 'FLG'),
            clip_ranges=dict(PL=(0,1500), IAT=(0,1e6), WIN=(0,65535), TTL=(0,255)), **params)
    elif attack_name == 'bim':
        attack = BIMAttack(epsilon=.01, alpha=.01, steps=1, **params)
    elif attack_name == 'cw':
        attack = CWL2Attack(target_label=0, max_steps=1, binary_search_steps=1, **params)
    else:
        attack = DeepFoolAttack(target_label=0, max_steps=1, **params)
    attack.bind_model(wrapper)
    result = attack.generate(
        source.astype(np.float32), np.array([1]), valid_mask=valid,
        normalization_mean=np.zeros(6, dtype=np.float32),
        normalization_std=np.ones(6, dtype=np.float32),
        _clean_authoritative_physical=source,
    )
    assert masks_seen, 'All optimization/final-scoring forwards must use the wrapper'
    assert result.adversarial.shape == source.shape
    authoritative = (
        result.authoritative_physical.detach().cpu().numpy()
        if isinstance(result.authoritative_physical, torch.Tensor)
        else result.authoritative_physical
    )
    assert authoritative.dtype == np.float64
    np.testing.assert_array_equal(authoritative[:, length:], source[:, length:])
    assert authoritative[:, :length, 1].tolist() == source[:, :length, 1].tolist()


def test_clean_packet_domains_preserve_tiny_iat_and_reject_real_sentinels():
    source, masks = physical([1, 19, 20])
    # Declared TCP/IPv4 fixture, not applicability inferred from values.
    for window, occupied in zip(source, masks):
        applicable = np.broadcast_to(occupied[:, None], window.shape).copy()
        validate_clean_window(window, occupied, applicable)
    window, occupied = source[0], masks[0]
    applicable = np.broadcast_to(occupied[:, None], window.shape).copy()
    assert window[0, 1] == 1e-230
    for index, bad_value in ((0, 100.00005), (2, -1.), (3, -1.), (4, -1.), (5, 64.2)):
        changed = window.copy()
        changed[0, index] = bad_value
        with pytest.raises(ValueError, match='INVALID_'):
            validate_clean_window(changed, occupied, applicable)
    changed = window.copy()
    changed[5, 0] = 12.0
    with pytest.raises(ValueError, match='NONCANONICAL_PADDING'):
        validate_clean_window(changed, occupied, applicable)
    changed_mask = occupied.copy()
    changed_mask[2] = True
    with pytest.raises(ValueError, match='NONPREFIX_OCCUPANCY'):
        validate_clean_window(window, changed_mask, applicable)


@pytest.mark.parametrize('flatten', (False, True))
def test_active_dataset_rejects_invalid_clean_source_before_normalizing(monkeypatch, tmp_path, flatten):
    path = tmp_path / 'source.parquet'
    path.write_bytes(b'synthetic source declaration')
    def make_frame(invalid=False):
        frame = pd.DataFrame({'Index': ['a', 'b'], 'LABEL': ['Benign', 'Attack'], 'FEAT_PAD': [19,19]})
        example = {'PL': 100., 'IAT': 1e-230, 'DIR': 0., 'WIN': 2048., 'FLG': 2., 'TTL': 64.}
        if invalid:
            example['DIR'] = -1.
        for name in NAMES:
            frame[name] = [[example[name]], [example[name]]]
        return frame
    monkeypatch.setattr(pd, 'read_parquet', lambda _: make_frame())
    ds = SequenceParquetDataset(path, label_column='LABEL', fields=NAMES, flatten=flatten)
    result, _ = ds.raw_arrays()
    assert result.dtype == np.float64
    assert ds.state_dict()['clean_physical_validation_policy'] == 'clean_source_wire_domain_v1'
    assert result.reshape(2, 20, 6)[0, 0, 1] == 1e-230
    monkeypatch.setattr(pd, 'read_parquet', lambda _: make_frame(invalid=True))
    with pytest.raises(ValueError, match='Invalid clean physical packet'):
        SequenceParquetDataset(path, label_column='LABEL', fields=NAMES, flatten=flatten)


def independent_design():
    seeds = range(1, 6)
    return IndependentAcquisitionDesign(
        unit_ids={s: f'independent_capture_{s}' for s in seeds},
        source_sha256={s: hashlib.sha256(f'acquisition-{s}'.encode()).hexdigest() for s in seeds},
        evidence='Independent acquisition logs, disjoint devices and collection windows',
    )


def test_statistics_keep_t_and_wilcoxon_with_verified_independent_acquisitions():
    design = independent_design()
    seed_metrics = [{'seed': seed, 'asr': .10 * seed,
                     'dataset_source_sha256': design.source_sha256[seed]}
                    for seed in range(1, 6)]
    descriptive = aggregate_by_seed(seed_metrics)['asr']
    assert np.isnan(descriptive.ci95_low)
    assert descriptive.n == 5
    inferred = aggregate_by_seed(seed_metrics, independent_design=design)['asr']
    assert np.isfinite(inferred.ci95_low) and np.isfinite(inferred.ci95_high)
    assert inferred.ci95_low < inferred.mean < inferred.ci95_high
    base = [dict(row, asr=row['asr'] - .05, pairing_fingerprint='verified_same_protocol',
                 dataset_source_sha256=design.source_sha256[row['seed']]) for row in seed_metrics]
    attack = [dict(row, pairing_fingerprint='verified_same_protocol',
                   dataset_source_sha256=design.source_sha256[row['seed']]) for row in seed_metrics]
    assert compare_against_baseline(base, attack) == {}
    result = compare_against_baseline(base, attack, independent_design=design)
    assert result['asr']['n_matched_seeds'] == 5
    assert 0 <= result['asr']['p_value'] <= 1
    assert result['asr']['p_value_holm'] == result['asr']['p_value']
    assert result['asr']['paired_delta_mean'] == pytest.approx(.05)


def test_inference_refuses_repeated_corpus_and_unjustified_flow_bootstrap():
    design = independent_design()
    duplicate = IndependentAcquisitionDesign(design.unit_ids,
        {s: 'a'*64 for s in range(1, 6)}, design.evidence)
    with pytest.raises(ValueError, match='distinct valid source'):
        aggregate_by_seed([{'seed': s, 'asr': .1,
                            'dataset_source_sha256': duplicate.source_sha256[s]}
                           for s in range(1, 6)],
                          independent_design=duplicate)
    no_group = paired_record_delta(['a','b'], [0,1], ['a','b'], [1,1])
    assert np.isnan(no_group['ci95_low'])
    assert no_group['interval_status'] == 'undefined_without_capture_groups'
    assert holm_adjust({'attack_a': .01, 'attack_b': .04}) == {
        'attack_a': pytest.approx(.02), 'attack_b': pytest.approx(.04)
    }


def test_non_strict_diagnostic_mode_is_allowed_but_loudly_labeled():
    class Target:
        def predict(self, x):
            return np.ones(len(x), dtype=np.int64)
    from attacks.base import FeatureSpaceAttack
    from attacks.base import AttackResult
    class IdentityAttack(FeatureSpaceAttack):
        def generate(self, x, y, **kwargs):
            return AttackResult(adversarial=np.asarray(x, dtype=np.float32).copy(),
                                feature_names=NAMES)
    with pytest.warns(UserWarning, match='NON-STRICT DIAGNOSTIC'):
        evaluator = EvaluationEngine(Target(), IdentityAttack(feature_names=NAMES),
                                     UniversalConstraintGatekeeper(),
                                     strict_constraints=False, class_labels=(0,1))
    assert evaluator.strict_constraints is False


def _paired_runs_for_inference(tmp_path, *, strict=True, reuse_source=False):
    import json
    from scripts.paired_compare import _COMMON_PROTOCOL_KEYS
    paths = (tmp_path / 'left', tmp_path / 'right')
    design = independent_design()
    for side, root in enumerate(paths):
        folder = root / 'per_seed'
        folder.mkdir(parents=True)
        for seed in range(1, 6):
            protocol = {key: 'common' for key in _COMMON_PROTOCOL_KEYS}
            protocol.update(
                target_label=0, strict_constraints=strict,
                comparable_budget_id='verified_same_protocol_budget',
                dataset_source_sha256=(
                    design.source_sha256[1] if reuse_source else design.source_sha256[seed]
                ),
            )
            (folder / f'evaluate_seed_{seed}.json').write_text(
                json.dumps({'protocol': protocol}), encoding='utf-8'
            )
            clean = np.array([1, 1, 0], dtype=np.int64)
            defended = np.array([0, 0, 0], dtype=np.int64) if side else clean.copy()
            np.savez_compressed(
                folder / f'matched_outcomes_seed{seed}.npz',
                sample_ids=np.asarray([f'capture{seed}_a', f'capture{seed}_b', f'capture{seed}_c']),
                true_labels=clean, clean_predictions=clean,
                constraint_gated_defended_predictions=defended,
                accepted_mask=np.ones(3, dtype=np.bool_),
                scored_mask=np.ones(3, dtype=np.bool_),
                group_ids=np.asarray([], dtype=str),
            )
    return paths, design


def test_paired_report_retains_wilcoxon_only_for_independent_acquisitions(tmp_path):
    from scripts.paired_compare import compare_run_dirs
    paths, design = _paired_runs_for_inference(tmp_path)
    ordinary = compare_run_dirs(*paths, replicates=20)
    assert ordinary['inference']['status'] == 'descriptive_repeated_splits'
    assert np.isnan(ordinary['inference']['wilcoxon_p_value'])
    assert np.isnan(ordinary['across_seed_delta']['delta_asr_ci95_low'])
    independent = compare_run_dirs(*paths, replicates=20, independent_design=design)
    assert independent['inference']['n_paired_units'] == 5
    assert independent['inference']['status'] == 'conditional_on_declared_independent_acquisitions'
    assert independent['inference']['wilcoxon_p_value'] == pytest.approx(.0625)
    assert np.isfinite(independent['across_seed_delta']['delta_asr_ci95_low'])


def test_paired_report_rejects_reused_corpus_and_labels_nonstrict_diagnostic(tmp_path):
    from scripts.paired_compare import compare_run_dirs
    (left, right), design = _paired_runs_for_inference(tmp_path, reuse_source=True)
    with pytest.raises(ValueError, match='source hash mismatch'):
        compare_run_dirs(left, right, independent_design=design, replicates=20)
    other_root = tmp_path / 'diagnostic'
    (dleft, dright), _ = _paired_runs_for_inference(other_root, strict=False)
    diagnostic = compare_run_dirs(dleft, dright, replicates=20)
    assert diagnostic['status'] == 'paired_non_strict_diagnostic_not_sota_certified'
    assert diagnostic['inference']['status'] == 'non_strict_diagnostic_no_inferential_claim'
    with pytest.raises(ValueError, match='strict feasibility'):
        compare_run_dirs(dleft, dright, independent_design=design, replicates=20)
