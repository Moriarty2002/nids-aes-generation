"""Attack access descriptions and scientific publication eligibility."""
from __future__ import annotations

import json

import pytest

from scripts import native_recipe_report as reporting
from test_native_recipe_reporting import _fixture, _refresh_registered_outputs

TRANSFER_MECHANISM = {
    'fgsm': 'surrogate gradients for one-step proposals',
    'a2pm': 'surrogate decision queries for pattern proposals',
    'nids_constrained_pointwise': 'surrogate decision queries for pointwise search',
    'tdtce': 'surrogate-gradient offline fitting and surrogate inference during generation',
    'transformer_gan': 'offline surrogate-output distillation; feed-forward generation',
}


def _report_with_method(tmp_path, method: str, *, access: str = 'transfer') -> dict:
    root, runs = _fixture(tmp_path)
    run = runs['pgd']
    cfg_path = run / 'resolved_config.json'
    config = json.loads(cfg_path.read_text(encoding='utf-8'))
    config['attack']['name'] = method
    cfg_path.write_text(json.dumps(config), encoding='utf-8')
    for seed in (1, 2):
        path = run / 'per_seed' / f'evaluate_seed_{seed}.json'
        report = json.loads(path.read_text(encoding='utf-8'))
        report['protocol']['attack_name'] = method
        report['protocol']['attack_access'] = access
        if access == 'model_independent':
            report['protocol']['surrogate_checkpoint_sha256'] = None
        path.write_text(json.dumps(report), encoding='utf-8')
    # Keep a distinct comparison arm even when the tested method is FGSM.
    other = runs['fgsm']
    other_cfg = other / 'resolved_config.json'
    companion = json.loads(other_cfg.read_text(encoding='utf-8'))
    companion['attack']['name'] = 'bim'
    other_cfg.write_text(json.dumps(companion), encoding='utf-8')
    for seed in (1, 2):
        path = other / 'per_seed' / f'evaluate_seed_{seed}.json'
        report = json.loads(path.read_text(encoding='utf-8'))
        report['protocol']['attack_name'] = 'bim'
        path.write_text(json.dumps(report), encoding='utf-8')
    _refresh_registered_outputs(root)
    return reporting.summarize_native_runs(runs, experiment_dir=root,
                                           expected_seeds=(1, 2), reference='pgd')


@pytest.mark.parametrize('method', (
    'fgsm', 'a2pm', 'nids_constrained_pointwise', 'tdtce', 'transformer_gan',
))
def test_transfer_reporting_describes_isolation_not_gradient_method(tmp_path, method):
    result = _report_with_method(tmp_path, method)
    for seed in result['per_seed']:
        assert seed['pgd']['attack_access'] == 'transfer'
        assert seed['pgd']['attack_access_description'] == (
            'authorized surrogate transfer; ' + TRANSFER_MECHANISM[method]
            + '; no frozen-target attack access; see separately recorded oracle telemetry'
        )
        if method in {'a2pm', 'nids_constrained_pointwise'}:
            assert 'gradient' not in seed['pgd']['attack_access_description']


def test_centroid_report_is_model_independent_without_surrogate(tmp_path):
    result = _report_with_method(tmp_path, 'benign_centroid_drift', access='model_independent')
    for seed in result['per_seed']:
        assert seed['pgd']['surrogate_checkpoint_sha256'] is None
        assert seed['pgd']['attack_access_description'] == (
            'model-independent; no frozen-target attack access'
        )


def test_centroid_fidelity_inventory_present_but_excluded_from_original_source_view():
    evidence = reporting._method_publication_evidence('benign_centroid_drift')
    assert evidence == {'publication_role': 'unverified',
                        'source_fidelity_status': 'source_fidelity_unverified'}
    assert not reporting._paper_admitted(evidence)
    primary = reporting._primary_original_attack_view(
        {'centroid': evidence, 'fgsm': {
            'publication_role': 'primary_evasion',
            'source_fidelity_status': 'source_supported_nids_adaptation'}},
        ['centroid', 'fgsm'])
    assert 'centroid' not in primary['included_arm_labels']
    assert primary['excluded_arms']['centroid'] == 'unverified'
