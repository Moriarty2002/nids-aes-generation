"""Final native admission, reporting, and registered training policy tests."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ciciomt_evidence.barrier import require_action_release
from ciciomt_evidence.deepred_semantics import DeepRedLimits, deepred_method
from ciciomt_evidence.native_candidate import preflight_native_cohort
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.packet_schema import CICIOMT2024_FIELDS
from core.provenance import _file_sha256
from evaluator.engine import EvaluationEngine, NativeArtifact
from models.wrapper import PyTorchModelWrapper
from test_ciciomt2024_curated_source import dataset_for, miniature
from test_ciciomt2024_deepred_native_admission import changed_source
from test_ciciomt2024_registered_raw_validation import bound_test_source
from workflow.native_execution import (
    _persist_native_result, native_attack_parameters, native_method_spec,
)
from workflow.native_support import fixed_nonbenign_test_rows

pytestmark = pytest.mark.held_workstream


def test_raw_changed_but_canonical_rejected_does_not_inflate_accepted_counts(
    miniature, tmp_path, monkeypatch,
):
    with dataset_for(miniature) as dataset:
        source = bound_test_source(dataset)
        plan = preflight_native_cohort(
            (source,), deepred_method(DeepRedLimits()), scratch_dir=tmp_path)
        assert plan.ready
        changed, _ = changed_source(source, tmp_path)
        stats = dataset.registered_normalization()
        gate = UniversalConstraintGatekeeper(
            strict=True, normalization_mean=stats.mean, normalization_std=stats.std)

        def strict_rejection(*args, **kwargs):
            assert kwargs['candidate_applicable'] is not None
            assert kwargs['is_problem_space'] is True
            return SimpleNamespace(
                accepted=np.asarray([False], dtype=np.bool_),
                violations=(SimpleNamespace(rule='FORCED_CANONICAL_NEGATIVE'),),
            )

        monkeypatch.setattr(gate, 'validate', strict_rejection)
        model = PyTorchModelWrapper(
            torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(120, 2)))
        result = EvaluationEngine.run_registered_native(
            target_model=model, gatekeeper=gate, preflight=plan,
            artifacts=(NativeArtifact(source.sample_id, 'READY', changed,
                                      _file_sha256(changed)),),
            scratch_dir=tmp_path, diagnostic_only=True,
        )
        receipt = result.to_dict()
        assert receipt['status'] == 'DIAGNOSTIC_COMPLETED'
        assert receipt['attempted'] == 1
        assert receipt['accepted'] == receipt['scored'] == 0
        assert receipt['raw_rejected'] == 1
        assert receipt['rows'][0]['changed_raw'] is True
        assert receipt['rows'][0]['outcome'] == 'CANONICAL_REJECTED'
        assert receipt['changed_raw_accepted'] == 0
        assert receipt['model_visible_changed_accepted'] == 0
        assert receipt['metrics']['raw_changed_accepted_count'] == 0.0
        assert receipt['metrics']['model_visible_changed_accepted_count'] == 0.0
        assert result.output is not None
        assert result.output.adversarial_predictions.tolist() == [-1]
        # Ordinary predictions must never present the -1 sentinel as a class.
        output = tmp_path / 'final-reports'
        _persist_native_result(output, 1, result, {'status': 'NOT_USED'},
                               (source.row,), (source.group_id,))
        with np.load(output / 'predictions/seed_1_preds.npz') as predictions:
            assert predictions['labels'].shape == (0,)
            assert predictions['baseline_preds'].shape == (0,)
            assert predictions['adversarial_preds'].shape == (0,)
        with np.load(output / 'per_seed/matched_outcomes_seed1.npz') as matched:
            assert matched['sample_ids'].tolist() == [source.sample_id]
            assert matched['scored_mask'].tolist() == [False]
            assert matched['adversarial_predictions_scored_only'].tolist() == [-1]
            assert matched['raw_changed_mask'].tolist() == [True]


def test_deepred_flat_and_nested_settings_have_identical_independent_limits():
    flat = {
        'name': 'deepred', 'mtu': 1200, 'max_added_packets': 2,
        'max_delta_bytes': 120, 'max_delta_max_ps': 40,
        'attack_features': ['src2dst_bytes'],
    }
    nested = {'name': 'deepred', 'params': {key: value for key, value in flat.items()
                                           if key != 'name'}}
    flat_params = native_attack_parameters(flat)
    nested_params = native_attack_parameters(nested)
    assert flat_params == nested_params
    assert native_method_spec('deepred', flat_params).policy == native_method_spec(
        'deepred', nested_params).policy
    with pytest.raises(ValueError, match='NATIVE_ATTACK_PARAMETER_CONFLICT:mtu'):
        native_attack_parameters({**flat, 'params': {'mtu': 1500}})
    assert native_attack_parameters({'name': 'mirage', 'params': {'min_payload': 5}}) == {
        'min_payload': 5}


def test_general_declared_cohort_is_not_artificially_limited_to_four():
    labels = np.asarray([1, 1, 1, 1, 1, 1, 0, 0], dtype=np.int64)
    selected, population = fixed_nonbenign_test_rows(
        labels, tuple(range(8)), (0, 1, 2, 3, 4), limit=5)
    assert selected == (0, 1, 2, 3, 4)
    assert population == 6
    with pytest.raises(ValueError, match='NATIVE_EXPLICIT_COHORT_LIMIT'):
        fixed_nonbenign_test_rows(labels, tuple(range(8)), selected, limit=4)
    with pytest.raises(ValueError, match='NATIVE_EXPLICIT_COHORT_NOT_REGISTERED_TEST_NONBENIGN'):
        fixed_nonbenign_test_rows(labels, tuple(range(8)), (0, 1, 2, 3, 6), limit=5)


def test_native_train_releases_only_registered_native_methods():
    for name in ('deepred', 'mirage', 'tantra'):
        require_action_release('ciciomt2024', 'train_attack', CICIOMT2024_FIELDS,
                               attack_name=name)
    from core.exceptions import ConfigurationError
    with pytest.raises(ConfigurationError, match='DEFERRED_WORKSTREAM'):
        require_action_release('ciciomt2024', 'train_attack', CICIOMT2024_FIELDS,
                               attack_name='problem_space_dummy')
    with pytest.raises(ConfigurationError, match='DEFERRED_WORKSTREAM'):
        require_action_release('ciciomt2024', 'evaluate_attack', CICIOMT2024_FIELDS,
                               attack_name='tantra')


@pytest.mark.parametrize('method,expected_role', (
    ('tantra', 'model'), ('deepred', 'surrogate_model'),
    ('mirage', 'surrogate_model'),
))
def test_ordinary_native_train_entry_uses_registered_access_role(
    method, expected_role, monkeypatch, tmp_path,
):
    """Reach the fitting entry with registered identity but never run training."""
    from contextlib import nullcontext
    from workflow import train as training

    inspected = []

    class Store:
        def __init__(self, path, *, dataset):
            assert dataset == 'ciciomt2024'

        def model_path(self, name, defense, seed, role=None):
            inspected.append(('model_path', role))
            assert (role == 'surrogates') == (method != 'tantra')
            return tmp_path / 'registered_source.pt'

        def validate_template(self, configured, expected, seed, role):
            inspected.append(('validate', role))
            assert role in (expected_role, 'attack')

        def require(self, kind, path, *, seed):
            inspected.append(('require', kind))
            assert kind == 'model'

        def generator_path(self, name, variant, seed):
            return tmp_path / 'generator.pt'

        def claim_generator(self, path):
            return nullcontext()

        def publish_generator(self, path, *, seed, configuration):
            inspected.append(('published', configuration['name']))

    class FakeAttack:
        @classmethod
        def train(cls, *, config, seed, gpu):
            inspected.append(('fitting_role', expected_role))
            source = config[expected_role]
            assert source['checkpoint'] == str(tmp_path / 'registered_source.pt')
            return {'training_provenance_stub_only': 1.0}

    monkeypatch.setattr(training, 'ExperimentStore', Store)
    monkeypatch.setattr(training, 'ATTACKS', SimpleNamespace(get=lambda _: FakeAttack))
    config = {
        'dataset': {'name': 'ciciomt2024'},
        'attack': {'name': method, 'variant': 'v1', 'budget_mode': 'native',
                   'params': {}},
        'model': {'name': 'mlp', 'checkpoint': 'registered-target-{seed}.pt',
                  'training': {'defense_mode': 'none'}},
        'experiment_dir': str(tmp_path / 'experiment'),
    }
    if method != 'tantra':
        config['surrogate_model'] = {
            'name': 'mlp', 'checkpoint': 'registered-surrogate-{seed}.pt',
            'enabled': True,
        }
    result = training.train_attack_seed(config=config, seed=3, gpu='cpu')
    assert result == {'training_provenance_stub_only': 1.0}
    assert ('validate', expected_role) in inspected
    assert ('fitting_role', expected_role) in inspected
    assert ('published', method) in inspected


def test_tantra_training_refuses_an_independent_surrogate_role(monkeypatch, tmp_path):
    from workflow import train as training

    class NoLookups:
        def __init__(self, *args, **kwargs):
            pass
        def __getattr__(self, name):
            raise AssertionError('No model lookup is allowed before rejecting a forbidden role')

    monkeypatch.setattr(training, 'ExperimentStore', NoLookups)
    monkeypatch.setattr(training, 'ATTACKS', SimpleNamespace(get=lambda _: type(
        'AttackWithTraining', (), {'train': lambda **kwargs: None})))
    config = {
        'dataset': {'name': 'ciciomt2024'},
        'attack': {'name': 'tantra', 'variant': 'v1', 'budget_mode': 'native',
                   'params': {}},
        'model': {'name': 'mlp', 'checkpoint': 'registered-target-{seed}.pt'},
        'surrogate_model': {'enabled': True, 'name': 'mlp',
                            'checkpoint': 'registered-surrogate-{seed}.pt'},
        'experiment_dir': str(tmp_path),
    }
    from core.exceptions import ConfigurationError
    with pytest.raises(ConfigurationError, match='model-independent fitting must not bind'):
        training.train_attack_seed(config=config, seed=1, gpu='cpu')


def test_five_source_registered_native_cohort_keeps_full_atomic_ledger(
    miniature, monkeypatch, tmp_path,
):
    """The ordinary entry does not truncate research-sized explicit selections."""
    import json
    from test_ciciomt2024_native_registered_workflow import _config, _stubs
    from workflow import native_execution as native

    with dataset_for(miniature) as dataset:
        rows = [int(i) for i in dataset.partition_indices['test']
                if int(dataset._labels[i]) != 0][:5]
        assert len(rows) == 5
        _stubs(monkeypatch, dataset, tmp_path / 'registered-experiment')
        output = tmp_path / 'research-native-ledger'
        config = _config(miniature[0], output, attack='mirage',
                         mode='registered_generator_diagnostic', rows=rows)
        config['budget']['name'] = 'research'
        config['evaluation']['native_max_sources'] = 5
        metrics = native.evaluate_registered_native_seed(config=config, seed=1)
        assert metrics['native_selected'] == 5
        receipt = json.loads((output / 'per_seed/native_outcomes_seed1.json').read_text())
        assert receipt['selected_count'] == 5
        assert [row['source_id'] for row in receipt['rows']] == [
            dataset.sample_ids[row] for row in rows]
        assert receipt['status'] == 'HOLD'
        assert receipt['attempted'] == 0
        assert receipt['metrics'] is None
        assert receipt['target_eligible'] is None
        assert not (output / 'predictions').exists()


def test_native_capability_receipt_is_conditional_not_unrestricted():
    from attacks.budget_mode import contract
    for name in ('deepred', 'mirage', 'tantra'):
        result = contract(name, 'native')
        assert result['support_status'] == 'conditional'
    assert contract('problem_space_dummy', 'native')['support_status'] == 'blocked'
