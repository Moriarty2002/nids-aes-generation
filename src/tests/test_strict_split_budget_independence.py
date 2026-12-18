"""One strict split contract, independent of execution resource ceilings."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from core.exceptions import ConfigurationError
from core.provenance import (
    create_split_manifest, load_split_manifest, manifest_hash,
    save_split_manifest, validate_registered_split_protocol,
)


def population(tmp_path, labels=None):
    labels = np.repeat([0, 1], 60) if labels is None else np.asarray(labels)
    path = tmp_path / 'source.bin'
    path.write_bytes(b'controlled split fixture')
    return SimpleNamespace(path=path, sample_ids=tuple(map(str, range(len(labels)))),
                           feature_names=('PL',), classes=('benign', 'attack'),
                           group_ids=None), labels


@pytest.mark.parametrize('grouped,expected', [
    (False, 'ca1625ad20b4e826398627ce9510e67f4df555f9d3ac35f60b3d2c23d930fad7'),
    (True, '0e9b9dfe05af6d925e128155eee5d66dbb6f530b44baceecd778aa818e4969fc'),
])
def test_original_strict_manifest_hash_is_preserved(tmp_path, grouped, expected):
    # Captured from the pre-change strict splitter, not recomputed expectations.
    ds, labels = population(tmp_path)
    if grouped:
        ds.group_ids = np.repeat(np.arange(30), 4)
    assert manifest_hash(create_split_manifest(ds, labels, 42)) == expected


@pytest.mark.parametrize('budget', ['smoke', 'research'])
def test_execution_budget_does_not_change_split_or_caller_acceptance(tmp_path, budget):
    ds, labels = population(tmp_path)
    manifest = create_split_manifest(ds, labels, 42)
    cfg = dict(budget=dict(name=budget), seed_roles=dict(split=42), data_split={})
    validate_registered_split_protocol(manifest, cfg, 7)
    assert manifest['split_policy']['policy'] == 'research'
    assert manifest['split_policy']['class_coverage'] == {
        part: [0, 1] for part in ('train', 'validation', 'test')}


@pytest.mark.parametrize('policy', ['smoke', 'research', None])
def test_removed_policy_selector_is_rejected(tmp_path, policy):
    ds, labels = population(tmp_path)
    with pytest.raises(ConfigurationError, match='data_split.policy.*removed'):
        create_split_manifest(ds, labels, 42, dict(policy=policy))
    manifest = create_split_manifest(ds, labels, 42)
    with pytest.raises(ConfigurationError, match='data_split.policy.*removed'):
        validate_registered_split_protocol(manifest, dict(data_split=dict(policy=policy)), 42)


def test_default_split_never_falls_back(tmp_path):
    ds, labels = population(tmp_path, [0] * 59 + [1])
    with pytest.raises(ConfigurationError, match='stratification'):
        create_split_manifest(ds, labels, 42)


@pytest.mark.parametrize('change', ['smoke', 'fallback', 'missing_class', 'overlap'])
def test_loading_always_checks_strict_contract(tmp_path, change):
    ds, labels = population(tmp_path)
    manifest = copy.deepcopy(create_split_manifest(ds, labels, 42))
    if change == 'smoke':
        manifest['split_policy']['policy'] = 'smoke'
    elif change == 'fallback':
        manifest['split_policy']['test_split_algorithm'] = 'random_fallback'
    elif change == 'missing_class':
        manifest['split_policy']['class_support']['validation']['1'] = 0
    else:
        manifest['test_ids'][0] = manifest['train_ids'][0]
    path = tmp_path / 'split.json'
    save_split_manifest(path, manifest)
    with pytest.raises(ConfigurationError):
        load_split_manifest(path, ds, labels, 42, expected_hash=manifest_hash(manifest))


@pytest.mark.parametrize('budget', ['smoke', 'research'])
def test_default_seed_and_fractions_are_always_checked(tmp_path, budget):
    ds, labels = population(tmp_path)
    manifest = create_split_manifest(ds, labels, 42, dict(validation_fraction=.25))
    cfg = dict(budget=dict(name=budget), seed_roles=dict(split=42))
    with pytest.raises(ConfigurationError, match='validation_fraction'):
        validate_registered_split_protocol(manifest, cfg, 7)
    cfg['data_split'] = dict(validation_fraction=.25)
    cfg['seed_roles'] = {}
    with pytest.raises(ConfigurationError, match='split seed'):
        validate_registered_split_protocol(manifest, cfg, 7)
