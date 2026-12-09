"""Evaluation split/protocol engineering only: metadata and physically compliant synthetic rows.

No genuine-data fitting, official partition claim, or acquisition independence.
Temporary checkpoints below exercise the accepted registered workflow, not genuine-data efficacy.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from defenses.lee_contract import POLICIES
import torch
from test_learned_feature_method_workflow import native_attack

from core.dual_representation import encode_normalized32
from core.exceptions import ConfigurationError
from attacks.provenance import authorized_attack_training_indices
from core.provenance import (
    create_split_manifest,
    load_split_manifest,
    manifest_hash,
    save_split_manifest,
    split_indices,
    validate_research_split_manifest,
)
from runtime.experiment import ExperimentStore
from core.seed_roles import role_seed

NAMES = ('PL', 'IAT', 'DIR', 'WIN', 'FLG', 'TTL')
OPTIONS = dict(policy='research', test_fraction=.2, validation_fraction=.2)
SEEDS = tuple(range(1, 6))


def metadata(tmp_path, flatten=True, per_class=100):
    source = tmp_path / 'metadata-only.bin'
    source.write_bytes(b'E2 synthetic metadata source; no packet features')
    labels = np.repeat(np.arange(13, dtype=np.int64), per_class)
    dataset = SimpleNamespace(path=source, sample_ids=tuple(f'synthetic-{i}' for i in range(len(labels))),
        classes=tuple(f'class{i}' for i in range(13)), group_ids=None, feature_names=NAMES)
    state = dict(fields=list(NAMES), feature_names=list(NAMES), flatten=flatten, sequence_length=20,
                 class_mapping={name: i for i, name in enumerate(dataset.classes)})
    dataset.state_dict = lambda: copy.deepcopy(state)
    return dataset, labels


def receipt(tmp_path, *, config_change=None, manifest_change=None, split_options=None):
    dataset, labels = metadata(tmp_path)
    options = dict(OPTIONS if split_options is None else split_options)
    manifest = create_split_manifest(dataset, labels, 42, options)
    if manifest_change:
        manifest_change(manifest)
    checkpoint = tmp_path / 'nids.pt'
    checkpoint.write_bytes(b'not learned state: metadata-only provenance fixture')
    save_split_manifest(tmp_path / 'split_manifest.json', manifest)
    (tmp_path / 'training_provenance.json').write_text(json.dumps(dict(
        seed=1, benchmark_protocol_version=2, split_manifest_sha256=manifest_hash(manifest),
        seed_roles={'split': 42}, dataset_identity=manifest['identity'])))
    config = dict(surrogate_model=dict(checkpoint=str(checkpoint)), budget={'name': options['policy']},
                  data_split=options, seed_roles={'split': 42, 'surrogate': 1})
    if config_change:
        config_change(config)
    return dataset, labels, config, manifest


def test_fixed_split_all_replicates_families_and_registry(tmp_path):
    store = ExperimentStore(tmp_path / 'registry', dataset='synthetic', create=True)
    canonical = None
    fit_seeds = []
    for seed in SEEDS:
        for name, flatten in [('mlp', True), ('cnn', False), ('random_forest', True), ('jmila_surrogate', True)]:
            dataset, labels = metadata(tmp_path, flatten)
            split_seed = role_seed({'seed_roles': {'split': 42}}, 'split', seed)
            manifest = create_split_manifest(dataset, labels, split_seed, OPTIONS)
            validate_research_split_manifest(manifest, labels, dataset)
            parts = [manifest[f'{p}_ids'] for p in ('train', 'validation', 'test')]
            assert tuple(map(len, parts)) == (832, 208, 260)
            assert all(not set(parts[a]) & set(parts[b]) for a, b in ((0, 1), (0, 2), (1, 2)))
            assert set().union(*map(set, parts)) == set(dataset.sample_ids)
            current = store._canonical_split(manifest)
            canonical = canonical or current
            assert current == canonical
            path = store.model_path(name, 'none', seed)
            staged = store.new_staging_directory(path.parent)
            (staged / 'nids.pt').write_bytes(f'synthetic locator {name} {seed}'.encode())
            (staged / 'training_provenance.json').write_text('{}')
            save_split_manifest(staged / 'split_manifest.json', manifest)
            store.publish_model(staged, path, manifest, state_sha256=f'fixture-{name}-{seed}',
                                seed=seed, split_hash=manifest_hash(manifest))
            assert store.require('model', path, seed=seed)['split_seed'] == 42
        fit_seeds.append(role_seed({'seed_roles': {'split': 42}}, 'target', seed))
    assert fit_seeds == list(SEEDS)
    assert list(store.read()['splits']) == ['42']
    assert json.loads((store.root / 'splits/seed42.json').read_text()) == canonical
    other = create_split_manifest(dataset, labels, 43, OPTIONS)
    assert other['test_ids'] != manifest['test_ids']
    assert manifest_hash(other) != manifest_hash(manifest)
    with pytest.raises(ConfigurationError, match='membership|physical identity'):
        store.validate_partition({**manifest, 'test_ids': list(reversed(manifest['test_ids']))})


def test_rounding_is_two_stage_and_not_fraction_reinterpretation(tmp_path):
    dataset, labels = metadata(tmp_path, per_class=101)
    manifest = create_split_manifest(dataset, labels, 42, OPTIONS)
    assert [len(manifest[p + '_ids']) for p in ('train', 'validation', 'test')] == [840, 210, 263]


@pytest.mark.parametrize('change', ['duplicate', 'missing', 'overlap', 'hash', 'source', 'labels', 'order', 'schema', 'class_mapping'])
def test_load_rejects_identity_or_membership_tampering(tmp_path, change):
    dataset, labels = metadata(tmp_path)
    manifest = create_split_manifest(dataset, labels, 42, OPTIONS)
    expected = manifest_hash(manifest)
    if change == 'duplicate': dataset.sample_ids = (dataset.sample_ids[1], *dataset.sample_ids[1:])
    elif change == 'missing': manifest['train_ids'].pop()
    elif change == 'overlap': manifest['test_ids'][0] = manifest['train_ids'][0]
    elif change == 'hash': expected = '0' * 64
    elif change == 'source': dataset.path.write_bytes(b'changed source')
    elif change == 'labels': labels = labels[::-1].copy()
    elif change == 'order': dataset.sample_ids = dataset.sample_ids[::-1]
    elif change == 'schema': dataset.feature_names = NAMES[::-1]
    elif change == 'class_mapping': dataset.state_dict = lambda: {'class_mapping': {'benign': 12}}
    save_split_manifest(tmp_path / 'split.json', manifest)
    with pytest.raises(ConfigurationError):
        load_split_manifest(tmp_path / 'split.json', dataset, labels, 42, expected_hash=expected)


@pytest.mark.parametrize('kind', ['support', 'coverage', 'fallback', 'groups'])
def test_research_validator_rejects_forged_policy(tmp_path, kind):
    dataset, labels = metadata(tmp_path)
    manifest = create_split_manifest(dataset, labels, 42, OPTIONS)
    policy = manifest['split_policy']
    if kind == 'support': policy['class_support']['train']['0'] += 1
    elif kind == 'coverage': policy['class_coverage']['test'] = [0]
    elif kind == 'fallback': policy['test_split_algorithm'] = 'random_fallback'
    else: policy['grouped'] = True
    with pytest.raises(ConfigurationError): validate_research_split_manifest(manifest, labels, dataset)


def test_insufficient_declared_class_coverage_fails(tmp_path):
    dataset, labels = metadata(tmp_path, per_class=1)
    with pytest.raises(ConfigurationError): create_split_manifest(dataset, labels, 42, OPTIONS)
    dataset, labels = metadata(tmp_path)
    dataset.classes += ('absent',)
    with pytest.raises(ConfigurationError): create_split_manifest(dataset, labels, 42, OPTIONS)


def test_offline_receipt_returns_exact_train_and_never_repartitions(tmp_path, monkeypatch):
    dataset, labels, config, manifest = receipt(tmp_path)
    def forbidden(*args, **kwargs): raise AssertionError('downstream splitter invoked')
    monkeypatch.setattr('core.provenance.create_split_manifest', forbidden)
    actual = authorized_attack_training_indices(dataset, labels, config, 5, role='surrogate_model')
    np.testing.assert_array_equal(actual, split_indices(manifest, dataset, 'train'))


@pytest.mark.parametrize('kind', ['seed', 'test_fraction', 'validation_fraction', 'policy', 'support'])
def test_offline_receipt_rejects_inconsistent_research_configuration(tmp_path, kind):
    def change(config):
        if kind == 'seed': config['seed_roles']['split'] = 99
        elif kind in ('test_fraction', 'validation_fraction'): config['data_split'][kind] = .25
        elif kind == 'policy': config['data_split']['policy'] = 'smoke'
    def forge(manifest):
        if kind == 'support': manifest['split_policy']['class_support']['train']['0'] += 1
    dataset, labels, config, _ = receipt(tmp_path, config_change=change, manifest_change=forge)
    with pytest.raises(ConfigurationError):
        authorized_attack_training_indices(dataset, labels, config, 5, role='surrogate_model')


@pytest.fixture(scope='module')
def registered(tmp_path_factory):
    """Twenty actual tiny independent fits on synthetic rows; no genuine Parquet reads."""
    from core.registry import discover_all
    from data.ciciomt2024 import SequenceParquetDataset
    from models.wrapper import PyTorchModelWrapper, SklearnModelWrapper
    from workflow.train import train_nids_seed
    torch.set_num_threads(1)
    discover_all()
    directory = tmp_path_factory.mktemp('g2_e2_synthetic')
    labels = ['benign', *[f'class-{i:02d}' for i in range(1, 13)]]
    rows = {'Index': [], 'LABEL': [], 'FEAT_PAD': [], **{name: [] for name in NAMES}}
    for label, name in enumerate(labels):
        for i in range(25):
            length = (1, 3, 19, 20, 2)[i % 5]
            rows['Index'].append(f'class{label}-row{i}')
            rows['LABEL'].append(name)
            rows['FEAT_PAD'].append(20 - length)
            for feature in NAMES:
                rows[feature].append([dict(PL=80. + label * 25 + i + t, IAT=(t + 1) * 1e-210,
                    DIR=float(t == length - 1 and length > 1), WIN=2048., FLG=2., TTL=64.)[feature]
                    for t in range(length)])
    frame = pd.DataFrame(rows)
    path = directory / 'synthetic.parquet'
    path.write_bytes(b'G2-E2 controlled physical fixture, not genuine data')
    patch = pytest.MonkeyPatch()
    patch.setattr(pd, 'read_parquet', lambda *_args, **_kwargs: frame.copy(deep=True))
    fits, normalizations, configs, states = {}, {}, {}, {}
    active = []
    original_norm = SequenceParquetDataset.fit_normalization
    def observe_norm(self, raw, valid_mask=None):
        normalizations[active[0]] = (np.array(raw), np.array(valid_mask))
        return original_norm(self, raw, valid_mask=valid_mask)
    patch.setattr(SequenceParquetDataset, 'fit_normalization', observe_norm)
    original_fits = {}
    for wrapper in (PyTorchModelWrapper, SklearnModelWrapper):
        original = wrapper.fit
        original_fits[wrapper] = original
        def observe_fit(self, train, validation, *args, _original=original, **kwargs):
            fits[active[0]] = tuple(tuple(v.detach().cpu().numpy().copy() for v in loader.dataset.tensors)
                                    for loader in (train, validation))
            return _original(self, train, validation, *args, **kwargs)
        patch.setattr(wrapper, 'fit', observe_fit)
    try:
        for name in ('jmila_surrogate', 'mlp', 'cnn', 'random_forest'):
            for seed in SEEDS:
                role = 'surrogates' if name == 'jmila_surrogate' else 'targets'
                params = ({'channels': [4, 8], 'dropout': 0.} if name == 'cnn' else
                          {'n_estimators': 3, 'max_depth': 3, 'n_jobs': 1} if name == 'random_forest' else
                          {'hidden_dims': [8, 4], 'dropout': 0.})
                config = dict(dataset=dict(name='ciciomt2024', immutable_features=['DIR', 'FLG'],
                    params=dict(path=str(path), fields=NAMES, max_length=20, strict_feat_pad=True,
                                label_column='LABEL', benign_string='benign')),
                    model=dict(name=name, requires_flatten=name != 'cnn', params=params,
                        checkpoint=str(directory / 'experiment' / 'checkpoints' / role / name / 'none' / 'seed{seed}' / 'nids.pt'),
                        training=dict(defense_mode='none', strategy='sklearn' if name == 'random_forest' else 'pytorch',
                                      epochs=1, batch_size=64, lr=.001, early_stopping_patience=0)),
                    budget={'name': 'research'}, data_split=dict(OPTIONS), seed_roles={'split': 42},
                    experiment_dir=str(directory / 'experiment'), output_dir=str(directory / f'fit-{name}-{seed}'),
                    detector={'enabled': False})
                active[:] = [(name, seed)]
                train_nids_seed(config=config, seed=seed, gpu='cpu')
                configs[name, seed] = config
                states[name, seed] = torch.load(Path(config['model']['checkpoint'].format(seed=seed)), weights_only=False)
        # Observers are no longer needed, but projected synthetic reads remain active for workflow checks.
        patch.setattr(SequenceParquetDataset, 'fit_normalization', original_norm)
        for wrapper, original in original_fits.items():
            patch.setattr(wrapper, 'fit', original)
        yield SimpleNamespace(directory=directory, configs=configs, states=states, fits=fits,
                              normalizations=normalizations, frame=frame)
    finally:
        patch.undo()


def test_real_registered_fits_share_ids_and_isolate_states(registered):
    from data.ciciomt2024 import SequenceParquetDataset
    store = ExperimentStore(registered.directory / 'experiment', dataset='ciciomt2024')
    assert list(store.read()['splits']) == ['42']
    membership = None
    for key, config in registered.configs.items():
        name, seed = key
        saved = registered.states[key]
        ds = SequenceParquetDataset(**config['dataset']['params'], flatten=name != 'cnn')
        raw, labels = ds.raw_arrays()
        manifest = json.loads(Path(config['model']['checkpoint'].format(seed=seed)).with_name('split_manifest.json').read_text())
        current = store._canonical_split(manifest)
        membership = membership or current
        assert current == membership
        assert saved['seed_roles'] == {'split': 42, 'model': seed}
        train = split_indices(manifest, ds, 'train')
        expected_raw, expected_mask = registered.normalizations[key]
        np.testing.assert_array_equal(expected_raw, raw[train])
        np.testing.assert_array_equal(expected_mask, ds.valid_mask[train])
        occupied = raw[train].reshape(len(train), 20, 6)[ds.valid_mask[train]]
        means = occupied.mean(axis=0)
        stds = np.maximum(occupied.std(axis=0), 1e-12)
        expected_mean = np.tile(means, 20) if name != 'cnn' else means
        expected_std = np.tile(stds, 20) if name != 'cnn' else stds
        # The accepted checkpoint serializes float32 statistics; physical64
        # remains authoritative even when a tiny IAT mean rounds to zero here.
        np.testing.assert_array_equal(saved['normalization_mean'], expected_mean.astype(np.float32))
        np.testing.assert_array_equal(saved['normalization_std'], expected_std.astype(np.float32))
        assert raw.dtype == np.float64 and np.any((raw[..., 1] > 0) & (raw[..., 1] < 1e-200))
        for part, actual in zip(('train', 'validation'), registered.fits[key]):
            idx = split_indices(manifest, ds, part)
            expected = encode_normalized32(raw[idx], NAMES, saved['normalization_mean'], saved['normalization_std'])
            np.testing.assert_array_equal(actual[0], expected)
            np.testing.assert_array_equal(actual[1], labels[idx])
        norm = ds.fit_normalization(raw[train], valid_mask=ds.valid_mask[train])
        outliers = raw.copy()
        held_out = np.concatenate([split_indices(manifest, ds, p) for p in ('validation', 'test')])
        outliers[held_out, ...] = 1e30
        later = ds.fit_normalization(outliers[train], valid_mask=ds.valid_mask[train])
        np.testing.assert_array_equal(norm.mean, later.mean)
        np.testing.assert_array_equal(norm.std, later.std)
    for seed in SEEDS:
        assert registered.states['mlp', seed]['model_state_sha256'] != registered.states['jmila_surrogate', seed]['model_state_sha256']
    for name in ('mlp', 'cnn', 'random_forest', 'jmila_surrogate'):
        assert len({registered.states[name, seed]['model_state_sha256'] for seed in SEEDS}) == 5


def lee_config(registered, name):
    config = copy.deepcopy(registered.configs[name, 1])
    config['surrogate_model'] = {**registered.configs['jmila_surrogate', 1]['model'], 'enabled': True}
    config['detector'] = dict(enabled=True, name='mahalanobis_multilayer_val_calibrated', **POLICIES,
        params=dict(covariance_ridge=1e-5, score_batch_size=32, preprocessing_magnitude=0.))
    config['dataset']['clip_ranges'] = dict(PL=[0,1500], IAT=[0,1e6], WIN=[0,65535], TTL=[0,255])
    config['evaluation'] = dict(strict_constraints=True, attack_access='transfer')
    return config


def test_lee_cross_layout_fit_and_val_calibration_use_registered_ids(registered, monkeypatch):
    from workflow.calibrate_detector import calibrate_detector_seed, LeeMultilayerMahalanobis
    observed = {}
    original_fit, original_calibrate = LeeMultilayerMahalanobis.fit, LeeMultilayerMahalanobis.calibrate
    def fit(self, loader, *args, **kwargs):
        observed['train'] = tuple(loader.dataset.ids)
        return original_fit(self, loader, *args, **kwargs)
    def calibrate(self, clean, adversarial, *args, **kwargs):
        observed['validation'] = tuple(clean.dataset.ids)
        assert tuple(adversarial.dataset.ids) == observed['validation']
        return original_calibrate(self, clean, adversarial, *args, **kwargs)
    monkeypatch.setattr(LeeMultilayerMahalanobis, 'fit', fit)
    monkeypatch.setattr(LeeMultilayerMahalanobis, 'calibrate', calibrate)
    cfg = lee_config(registered, 'cnn')
    result = calibrate_detector_seed(config=cfg, seed=1, gpu='cpu')
    manifest = json.loads(Path(cfg['model']['checkpoint'].format(seed=1)).with_name('split_manifest.json').read_text())
    assert observed['train'] == tuple(manifest['train_ids'])
    saved = torch.load(Path(cfg['model']['checkpoint'].format(seed=1)).with_name('detector.pt'),weights_only=False)
    receipt = saved['state_dict']['calibration_receipt']
    assert observed['validation'] == tuple(receipt['accepted_validation_ids'])
    assert receipt['validation_ids'] == manifest['validation_ids']
    assert 0 < len(observed['validation']) < len(manifest['validation_ids'])
    assert all(c['used_pairs'] > 0 for c in receipt['summary']['per_class'].values())
    assert not set(observed['validation']) & set(manifest['test_ids'])
    assert result['lee_detector_only'] == 1
    from lee_test_contract import save_synthetic_receipt
    save_synthetic_receipt('allclass-cnn',saved)


@pytest.mark.parametrize('kind', ['seed', 'test_fraction', 'validation_fraction', 'policy'])
def test_lee_rejects_inconsistent_split_before_fitting(registered, monkeypatch, kind):
    from workflow.calibrate_detector import calibrate_detector_seed, LeeMultilayerMahalanobis
    cfg = lee_config(registered, 'mlp')
    if kind == 'seed': cfg['seed_roles']['split'] = 99
    elif kind == 'policy': cfg['data_split']['policy'] = 'smoke'
    else: cfg['data_split'][kind] = .25
    def no_fit(*args, **kwargs): raise AssertionError('must reject before detector fit')
    monkeypatch.setattr(LeeMultilayerMahalanobis, 'fit', no_fit)
    with pytest.raises(ConfigurationError): calibrate_detector_seed(config=cfg, seed=1, gpu='cpu')


def test_absent_asserted_group_column_fails_without_manufacturing_groups(registered):
    from data.ciciomt2024 import SequenceParquetDataset
    config = registered.configs['mlp', 1]
    with pytest.raises(ValueError, match='Unknown group_column'):
        SequenceParquetDataset(**config['dataset']['params'], group_column='unverified_capture')


def test_rejected_eligible_attempts_keep_denominator_and_surrogate_costs():
    from attacks.base import AttackResult, FeatureSpaceAttack
    from constraints.gatekeeper import UniversalConstraintGatekeeper
    from evaluator.engine import EvaluationEngine
    from core.normalization import FeatureNormalization
    raw = np.tile(np.array([0., 0., -1., -1., -1., 0.], dtype=np.float64), (3, 20, 1))
    raw[:, 0] = [100., 1e-210, 0., 2048., 2., 64.]
    valid = np.zeros((3, 20), dtype=bool)
    valid[:, 0] = True
    class Oracle:
        def __init__(self): self.calls = []
        def predict(self, x):
            self.calls.append(len(x))
            return np.full(len(x), 1 if len(self.calls) == 1 else 0, dtype=np.int64)
    class Proposal(FeatureSpaceAttack):
        def generate(self, x, y, **kwargs):
            self.model.predict(x)
            candidate = raw.copy()
            candidate[0, 0, 0] = 101.
            candidate[1, 0, 0] = 1501.
            return AttackResult(adversarial=encode_normalized32(candidate, NAMES, None, None),
                authoritative_physical=candidate, queries=np.ones(3, dtype=np.int64),
                intrinsic_feasible_mask=np.array([True, True, False]))
    target, surrogate = Oracle(), Oracle()
    normalization = FeatureNormalization(np.zeros(6, np.float32), np.ones(6, np.float32), NAMES)
    result = EvaluationEngine(target, Proposal(feature_names=NAMES),
        UniversalConstraintGatekeeper(strict=True), attack_model=surrogate,
        attack_normalization=normalization, target_normalization=normalization, strict_constraints=True,
        batch_size=3, class_labels=[0, 1]).run(normalization.normalize(raw), np.ones(3, dtype=np.int64),
                                              feature_names=NAMES, clean_physical=raw, valid_mask=valid)
    assert result.accepted_mask.tolist() == [True, False, False]
    assert target.calls == [3, 1] and surrogate.calls == [3]
    assert result.metrics['attack_eligible_sample_count'] == 3
    assert result.metrics['asr'] == pytest.approx(1 / 3)
    assert result.metrics['surrogate_generation_inference_records'] == 3
    np.testing.assert_array_equal(result.attack_result.queries, np.ones(3, dtype=np.int64))


@pytest.mark.parametrize('name', ['mlp', 'cnn', 'random_forest'])
def test_evaluation_reload_preserves_full_ordered_test_ids(registered, name):
    from workflow.evaluate import evaluate_attack_seed
    expected = None
    for seed in (1, 5):
        cfg = copy.deepcopy(registered.configs[name, seed])
        cfg['surrogate_model'] = {**registered.configs['jmila_surrogate', seed]['model'], 'enabled': True}
        cfg['attack'] = dict(name='fgsm', params={'epsilon': .001}, immutable_features=['DIR', 'FLG'],
            physical_finalizer='auto',
            clip_ranges=dict(PL=(0,1500), IAT=(0,1e6), WIN=(0,65535), TTL=(0,255)))
        cfg['evaluation'] = dict(attack_access='transfer', strict_constraints=True, strict_multiclass=True,
                                 max_samples=None, benign_label=0, batch_size=32)
        cfg['output_dir'] = str(registered.directory / f'evaluate-{name}-{seed}')
        result = evaluate_attack_seed(config=cfg, seed=seed, gpu='cpu')
        path = Path(cfg['model']['checkpoint'].format(seed=seed))
        manifest = json.loads(path.with_name('split_manifest.json').read_text())
        with np.load(Path(cfg['output_dir']) / 'per_seed' / f'matched_outcomes_seed{seed}.npz') as outcomes:
            ids = outcomes['sample_ids'].tolist()
            assert ids == manifest['test_ids']
            expected = expected or ids
            assert ids == expected
        assert result['full_test_sample_count'] == 65
        assert result['target_adversarial_scored_inference_records'] == result['scored_sample_count']
        assert result['scored_sample_count'] + result['rejected_sample_count'] == 65
        bad = copy.deepcopy(cfg)
        bad['seed_roles']['split'] = 99
        with pytest.raises(ConfigurationError, match='split seed'):
            evaluate_attack_seed(config=bad, seed=seed, gpu='cpu')


CORRECTION_NEGATIVES = ['smoke_caller', 'null_split', 'absent_split', 'omitted_quarter',
                        'research_caller_smoke_receipt', 'implicit_smoke_policy']
BAD_FRACTIONS = [float('nan'), float('inf'), -float('inf'), 0., 1., -.1, 1.1, None, 'invalid']
CORRECTION_POSITIVES = ['explicit', 'default_fractions', 'explicit_quarter', 'null_matching',
                        'absent_matching', 'compatible_smoke']


def _correction_options(case):
    fraction = .25 if case in {'omitted_quarter', 'explicit_quarter', 'compatible_smoke'} else .2
    policy = 'smoke' if case in {'research_caller_smoke_receipt', 'compatible_smoke'} else 'research'
    return dict(policy=policy, test_fraction=fraction, validation_fraction=fraction)


def _correction_caller(config, case):
    config = copy.deepcopy(config)
    worker = 5
    config.setdefault('seed_roles', {}).update(target=1, surrogate=1)
    if case in {'smoke_caller', 'implicit_smoke_policy'}:
        config['budget']['name'] = 'smoke'
        config['data_split']['policy'] = 'smoke'
        if case == 'implicit_smoke_policy': config['data_split'].pop('policy')
    elif case == 'research_caller_smoke_receipt':
        config['budget']['name'] = config['data_split']['policy'] = 'research'
    elif case in {'null_split', 'null_matching'}:
        config['seed_roles']['split'] = None
        if case == 'null_matching': worker = 42
    elif case in {'absent_split', 'absent_matching'}:
        config['seed_roles'].pop('split')
        if case == 'absent_matching': worker = 42
    if case in {'omitted_quarter', 'default_fractions'}:
        config['data_split'].pop('test_fraction')
        config['data_split'].pop('validation_fraction')
    return config, worker


def _artifact_bytes(directory):
    import hashlib
    return {p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in directory.rglob('*') if p.is_file()}


@pytest.mark.parametrize('case', CORRECTION_NEGATIVES)
def test_correction_generator_rejects_protocol_contradictions(tmp_path, case):
    dataset, labels, cfg, _ = receipt(tmp_path, split_options=_correction_options(case))
    cfg, worker = _correction_caller(cfg, case)
    before = _artifact_bytes(tmp_path)
    with pytest.raises(ConfigurationError):
        authorized_attack_training_indices(dataset, labels, cfg, worker, role='surrogate_model')
    assert _artifact_bytes(tmp_path) == before


@pytest.mark.parametrize('case', CORRECTION_POSITIVES)
def test_correction_generator_accepts_compatible_protocol(tmp_path, monkeypatch, case):
    dataset, labels, cfg, manifest = receipt(tmp_path, split_options=_correction_options(case))
    cfg, worker = _correction_caller(cfg, case)
    def no_split(*args, **kwargs): raise AssertionError('must use immutable TRAIN receipt')
    monkeypatch.setattr('core.provenance.create_split_manifest', no_split)
    actual = authorized_attack_training_indices(dataset, labels, cfg, worker, role='surrogate_model')
    np.testing.assert_array_equal(actual, split_indices(manifest, dataset, 'train'))


@pytest.mark.parametrize('name', ['test_fraction', 'validation_fraction'])
@pytest.mark.parametrize('value', BAD_FRACTIONS)
def test_correction_generator_rejects_invalid_effective_fractions(tmp_path, name, value):
    dataset, labels, cfg, _ = receipt(tmp_path)
    cfg['data_split'][name] = value
    with pytest.raises(ConfigurationError):
        authorized_attack_training_indices(dataset, labels, cfg, 5, role='surrogate_model')


@pytest.fixture(scope='module')
def correction_pairs(registered, tmp_path_factory):
    """Actual tiny classifier receipts for research/smoke and both fraction recipes."""
    from workflow.train import train_nids_seed
    pairs = {}
    def pair(case):
        options = _correction_options(case)
        source_policy = 'smoke' if case == 'smoke_source' else options['policy']
        key = (options['policy'], options['test_fraction'], source_policy)
        if key not in pairs:
            directory = tmp_path_factory.mktemp('g2_e2_correction_pair')
            configs = {}
            for name in ('jmila_surrogate', 'mlp'):
                cfg = copy.deepcopy(registered.configs[name, 1])
                cfg['experiment_dir'] = str(directory / 'experiment')
                role = 'surrogates' if name == 'jmila_surrogate' else 'targets'
                cfg['model']['checkpoint'] = str(directory / 'experiment' / 'checkpoints' / role / name / 'none' / 'seed{seed}' / 'nids.pt')
                cfg['output_dir'] = str(directory / name)
                cfg['data_split'] = dict(options)
                cfg['budget']['name'] = options['policy']
                if name == 'jmila_surrogate':
                    cfg['budget']['name'] = cfg['data_split']['policy'] = source_policy
                train_nids_seed(config=cfg, seed=1, gpu='cpu')
                configs[name] = cfg
            cfg = configs['mlp']
            cfg['surrogate_model'] = {**configs['jmila_surrogate']['model'], 'enabled': True}
            cfg['detector'] = dict(enabled=True, name='mahalanobis_multilayer_val_calibrated', **POLICIES,
                params=dict(covariance_ridge=1e-5, score_batch_size=32, preprocessing_magnitude=0.))
            cfg['dataset']['clip_ranges'] = dict(PL=[0,1500], IAT=[0,1e6], WIN=[0,65535], TTL=[0,255])
            cfg['evaluation'] = dict(strict_constraints=True, attack_access='transfer')
            pairs[key] = cfg
        return copy.deepcopy(pairs[key])
    return pair


@pytest.mark.parametrize('case', CORRECTION_NEGATIVES + ['smoke_source'])
def test_correction_lee_rejects_before_fit_and_publication(correction_pairs, monkeypatch, case):
    from workflow.calibrate_detector import calibrate_detector_seed, LeeMultilayerMahalanobis
    cfg, worker = _correction_caller(correction_pairs(case), case)
    root = Path(cfg['experiment_dir'])
    before = _artifact_bytes(root)
    def no_fit(*args, **kwargs): raise AssertionError('contradiction reached Lee fit')
    monkeypatch.setattr(LeeMultilayerMahalanobis, 'fit', no_fit)
    try:
        with pytest.raises(ConfigurationError): calibrate_detector_seed(config=cfg, seed=worker, gpu='cpu')
    finally:
        assert _artifact_bytes(root) == before


@pytest.mark.parametrize('name', ['test_fraction', 'validation_fraction'])
@pytest.mark.parametrize('value', BAD_FRACTIONS)
def test_correction_lee_rejects_invalid_effective_fractions(correction_pairs, monkeypatch, name, value):
    from workflow.calibrate_detector import calibrate_detector_seed, LeeMultilayerMahalanobis
    cfg, worker = _correction_caller(correction_pairs('explicit'), 'explicit')
    cfg['data_split'][name] = value
    root = Path(cfg['experiment_dir'])
    before = _artifact_bytes(root)
    def no_fit(*args, **kwargs): raise AssertionError('invalid fraction reached Lee fit')
    monkeypatch.setattr(LeeMultilayerMahalanobis, 'fit', no_fit)
    try:
        with pytest.raises(ConfigurationError): calibrate_detector_seed(config=cfg, seed=worker, gpu='cpu')
    finally:
        assert _artifact_bytes(root) == before


@pytest.mark.parametrize('case', CORRECTION_POSITIVES)
def test_correction_lee_accepts_and_preserves_train_val_roles(correction_pairs, tmp_path, monkeypatch, case):
    import shutil
    from core.provenance import _digest_strings
    from workflow.calibrate_detector import calibrate_detector_seed, LeeMultilayerMahalanobis
    # Relocate the complete registered experiment so each accepted calibration
    # has its own unoccupied immutable detector path and matching classifier bytes.
    cfg = correction_pairs(case)
    original = cfg['experiment_dir']
    destination = tmp_path / 'experiment'
    shutil.copytree(original, destination)
    cfg['experiment_dir'] = str(destination)
    for block in ('model', 'surrogate_model'):
        cfg[block]['checkpoint'] = cfg[block]['checkpoint'].replace(original, str(destination))
    cfg, worker = _correction_caller(cfg, case)
    observed = {}
    fit, calibrate = LeeMultilayerMahalanobis.fit, LeeMultilayerMahalanobis.calibrate
    def observe_fit(self, loader, *args, **kwargs):
        observed['train'] = tuple(loader.dataset.ids)
        return fit(self, loader, *args, **kwargs)
    def observe_calibrate(self, clean, adversarial, *args, **kwargs):
        observed['validation'] = tuple(clean.dataset.ids)
        assert tuple(adversarial.dataset.ids) == observed['validation']
        return calibrate(self, clean, adversarial, *args, **kwargs)
    monkeypatch.setattr(LeeMultilayerMahalanobis, 'fit', observe_fit)
    monkeypatch.setattr(LeeMultilayerMahalanobis, 'calibrate', observe_calibrate)
    result = calibrate_detector_seed(config=cfg, seed=worker, gpu='cpu')
    target = Path(cfg['model']['checkpoint'].format(seed=1))
    manifest = json.loads(target.with_name('split_manifest.json').read_text())
    assert observed['train'] == tuple(manifest['train_ids'])
    saved = torch.load(target.with_name('detector.pt'),weights_only=False)
    receipt = saved['state_dict']['calibration_receipt']
    assert observed['validation'] == tuple(receipt['accepted_validation_ids'])
    assert receipt['validation_ids'] == manifest['validation_ids']
    assert 0 < len(observed['validation']) < len(manifest['validation_ids'])
    assert all(c['used_pairs'] > 0 for c in receipt['summary']['per_class'].values())
    assert not set(manifest['test_ids']) & (set(observed['train']) | set(observed['validation']))
    saved = torch.load(target.with_name('detector.pt'), weights_only=False)
    assert saved['validation_membership_sha256'] == _digest_strings(manifest['validation_ids'])
    assert result['lee_detector_only'] == 1
    from lee_test_contract import save_synthetic_receipt
    save_synthetic_receipt('allclass-mlp-'+case,saved)


def test_correction_all_114_fixed_research_profiles_remain_compatible(tmp_path):
    from core.provenance import validate_registered_split_protocol
    dataset, labels, _, manifest = receipt(tmp_path)
    manifest = load_split_manifest(tmp_path / 'split_manifest.json', dataset, labels, 42,
                                   expected_hash=manifest_hash(manifest))
    root = Path(__file__).resolve().parents[2]
    # Historical resolved profiles are not in the supplied baseline or public tree.
    # This evidence-only test can be run with the separately archived profiles.
    directory = os.environ.get('NIDS_HISTORICAL_RESOLVED_PROFILES')
    if directory is None:
        pytest.skip('External historical 114-profile evidence not supplied')
    paths = sorted(Path(directory).glob('*.json'))
    assert len(paths) == 114
    for path in paths:
        cfg = json.loads(path.read_text())
        for worker in SEEDS:
            validate_registered_split_protocol(manifest, cfg, worker)


@pytest.mark.parametrize('name', ['a2pm', 'nids_gan', 'tdtce'])
def test_e3_one_source_generator_reused_across_target_layouts(registered, name):
    """E3 dependency feasibility only: tiny synthetic fits, never native efficacy.

    The source checkpoint owns generator coordinates and normalization. Reuse
    must survive actual registered reload into flat and sequence target routes,
    rather than assuming equally sized tensors have interchangeable identities.
    """
    from core.provenance import _file_sha256
    from workflow.train import train_attack_seed
    from workflow.evaluate import evaluate_attack_seed

    cfg = copy.deepcopy(registered.configs['mlp', 1])
    cfg['surrogate_model'] = {**registered.configs['jmila_surrogate', 1]['model'], 'enabled': True}
    # Reuse the established reduced F2 engineering recipe. It is not a change
    # to any of the 114 native research configurations or a pilot on real data.
    cfg['attack'] = native_attack(cfg, name)
    cfg['output_dir'] = str(registered.directory / f'e3-{name}-fit')
    train_attack_seed(config=cfg, seed=1, gpu='cpu')
    store = ExperimentStore(cfg['experiment_dir'], dataset='ciciomt2024')
    generator = store.generator_path(name, cfg['attack']['variant'], 1)
    generator_hash = _file_sha256(generator)
    source = Path(cfg['surrogate_model']['checkpoint'].format(seed=1))
    source_hash = _file_sha256(source)
    payload = torch.load(generator, map_location='cpu', weights_only=False)
    assert payload['artifact_provenance']['authorized_source_checkpoint_sha256'] == source_hash
    assert payload['artifact_provenance']['input_shape'] == [120]
    membership = None
    for target in ('mlp', 'cnn', 'random_forest'):
        arm = copy.deepcopy(registered.configs[target, 1])
        arm['surrogate_model'] = cfg['surrogate_model']
        arm['attack'] = cfg['attack']
        arm['evaluation'] = dict(attack_access='transfer', strict_constraints=True,
            strict_multiclass=True, benign_label=0, max_samples=None, batch_size=16)
        arm['output_dir'] = str(registered.directory / f'e3-{name}-{target}-reload')
        target_path = Path(arm['model']['checkpoint'].format(seed=1))
        target_hash = _file_sha256(target_path)
        result = evaluate_attack_seed(config=arm, seed=1, gpu='cpu')
        with np.load(Path(arm['output_dir']) / 'per_seed/matched_outcomes_seed1.npz') as outcomes:
            ids = outcomes['sample_ids'].tolist()
            membership = membership or ids
            assert ids == membership
            np.testing.assert_array_equal(outcomes['accepted_mask'], outcomes['scored_mask'])
        assert result['full_test_sample_count'] == 65
        assert result['scored_sample_count'] + result['rejected_sample_count'] == 65
        assert result['target_adversarial_scored_inference_records'] == result['scored_sample_count']
        assert _file_sha256(generator) == generator_hash
        assert _file_sha256(source) == source_hash
        assert _file_sha256(target_path) == target_hash
        store.require('generator', generator, seed=1, configuration=cfg['attack'])


@pytest.mark.parametrize('name', ['a2pm', 'nids_gan', 'tdtce'])
@pytest.mark.parametrize('field', ['authorized_source_checkpoint_sha256', 'class_mapping',
                                 'training_ids_sha256', 'input_shape'])
def test_e3_generator_load_rejects_incompatible_contract_before_inference(tmp_path, name, field):
    """Normalizer bytes are bound by the complete source checkpoint digest.

    Deliberately incomplete payloads prove each loader rejects the contract
    before constructing a generator or using any learned pattern or weights.
    """
    from attacks.feature_space.a2pm import A2PMAttack
    from attacks.feature_space.nids_gan import NIDSGANAttack
    from attacks.feature_space.tdtce import TDTCEAttack

    expected = dict(authorized_source_checkpoint_sha256='a' * 64,
        class_mapping={'benign': 0, 'attack': 1}, training_ids_sha256='b' * 64,
        input_shape=[120])
    actual = copy.deepcopy(expected)
    actual[field] = 'contradictory registered dependency'
    path = tmp_path / 'seed1.pt'
    version = {'a2pm': 5, 'nids_gan': 2, 'tdtce': 3}[name]
    torch.save(dict(attack_name=name, format_version=version, seed=1,
                    source_recipe_status='paper_table1_GI_packet_adaptation',
                    artifact_provenance=actual), path)
    cls = {'a2pm': A2PMAttack, 'nids_gan': NIDSGANAttack, 'tdtce': TDTCEAttack}[name]
    attack = cls(feature_names=NAMES, checkpoint=str(path))
    attack.expected_provenance = expected
    with pytest.raises(ConfigurationError, match='provenance'):
        if name == 'a2pm':
            attack._load_patterns(1)
        elif name == 'nids_gan':
            attack._load_generator_once(1, (120,), torch.device('cpu'))
        else:
            attack._load_generator(torch.device('cpu'), 1)
