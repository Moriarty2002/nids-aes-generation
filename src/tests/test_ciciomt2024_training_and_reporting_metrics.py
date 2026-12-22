"""Saved-checkpoint training statistics and undefined reporting values."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from attacks.feature_space.amd_gan import _finite_spearman_mean
from models import wrapper as wrapper_module
from models.trainer import TrainingSummary, train_classifier
from models.wrapper import PyTorchModelWrapper
from runtime.checkpoints import _strict_json_values
from workflow.native_execution import _native_execution_metrics


def _opposing_loaders():
    # Training improves on class 1 while validation deteriorates on class 0.
    train = TensorDataset(torch.ones(8, 1), torch.ones(8, dtype=torch.long))
    val = TensorDataset(torch.ones(8, 1), torch.zeros(8, dtype=torch.long))
    return DataLoader(train, batch_size=4), DataLoader(val, batch_size=4)


def test_early_stopping_summary_matches_restored_checkpoint():
    torch.manual_seed(63)
    wrapper = PyTorchModelWrapper(torch.nn.Linear(1, 2))
    train, val = _opposing_loaders()
    summary = train_classifier(wrapper, train, val, epochs=4, lr=.4,
                               weight_decay=0., early_stopping_patience=1,
                               early_stopping_monitor='val_loss')
    assert summary.epochs == 2
    assert summary.best_epoch == summary.checkpoint_epoch == 1
    assert summary.checkpoint_monitor == 'val_loss'
    assert summary.checkpoint_monitor_value == pytest.approx(summary.history[0]['val_loss'])
    assert summary.last_epoch_validation_loss == pytest.approx(summary.history[-1]['val_loss'])
    assert summary.validation_loss == pytest.approx(summary.history[0]['val_loss'])
    assert summary.validation_loss < summary.last_epoch_validation_loss
    assert summary.train_loss == summary.last_epoch_train_loss
    with torch.no_grad():
        expected = torch.nn.functional.cross_entropy(wrapper.model(torch.ones(8, 1)),
                                                      torch.zeros(8, dtype=torch.long)).item()
    assert summary.validation_loss == pytest.approx(expected, rel=1e-6)


def test_without_early_stopping_saved_checkpoint_is_last_epoch():
    torch.manual_seed(63)
    wrapper = PyTorchModelWrapper(torch.nn.Linear(1, 2))
    train, val = _opposing_loaders()
    summary = train_classifier(wrapper, train, val, epochs=3, lr=.4,
                               weight_decay=0., early_stopping_patience=0)
    assert summary.best_epoch == 1  # Historical lowest validation loss.
    assert summary.checkpoint_epoch == 3  # Actual serialized model is final.
    assert summary.validation_loss == pytest.approx(summary.history[-1]['val_loss'])
    assert summary.checkpoint_monitor is None


def test_wrapper_missing_validation_loss_is_not_zero(monkeypatch):
    replacement = TrainingSummary(epochs=1, train_loss=1.2,
                                  validation_loss=None, best_epoch=1)
    monkeypatch.setattr(wrapper_module, 'train_classifier', lambda *args, **kwargs: replacement)
    wrapper = PyTorchModelWrapper(torch.nn.Linear(1, 2))
    train, _ = _opposing_loaders()
    result = wrapper.fit(train, train, {'epochs': 1})
    assert result['validation_loss'] is None


def test_native_projection_keeps_completed_zero_and_undefined_conditional():
    result = SimpleNamespace(status='COMPLETED', output=SimpleNamespace(metrics={
        'asr': 0.0, 'asr_conditional_on_feasibility': float('nan'),
        'attack_eligible_sample_count': 10.0, 'feasible_eligible_sample_count': 0.0,
        'successful_sample_count': 0.0,
        'other_attack_misclassification_count': 0.0,
    }))
    metrics = _native_execution_metrics(result)
    assert metrics['native_operational_completed'] == 1.0
    assert metrics['native_attack_eligible'] == 10.0
    assert metrics['native_attack_successful'] == 0.0
    assert metrics['native_asr'] == 0.0
    assert np.isnan(metrics['native_asr_conditional_on_feasibility'])


def test_native_projection_never_claims_diagnostic_or_hold_effectiveness():
    for status in ('HOLD', 'DIAGNOSTIC_COMPLETED'):
        result = SimpleNamespace(status=status, output=SimpleNamespace(metrics={
            'asr': 1.0, 'attack_eligible_sample_count': 1.0,
            'successful_sample_count': 1.0}))
        metrics = _native_execution_metrics(result)
        assert metrics['native_operational_completed'] == 0.0
        assert np.isnan(metrics['native_attack_eligible'])
        assert np.isnan(metrics['native_attack_successful'])
        assert np.isnan(metrics['native_asr'])


@pytest.mark.held_workstream
def test_amd_gan_nonfinite_correlation_is_undefined_not_zero():
    mean, count = _finite_spearman_mean([float('-inf'), float('nan')])
    assert np.isnan(mean) and count == 0
    mean, count = _finite_spearman_mean([float('nan'), -0.5, 0.5])
    assert mean == pytest.approx(0.0) and count == 2


def test_training_without_validation_keeps_checkpoint_loss_undefined():
    torch.manual_seed(63)
    wrapper = PyTorchModelWrapper(torch.nn.Linear(1, 2))
    train, _ = _opposing_loaders()
    summary = train_classifier(wrapper, train, None, epochs=1,
                               lr=.01, early_stopping_patience=0)
    assert summary.checkpoint_epoch == 1
    assert summary.validation_loss is None
    assert summary.last_epoch_validation_loss is None


def test_native_reporting_json_marks_unavailable_rates_as_null():
    result = SimpleNamespace(status='DIAGNOSTIC_COMPLETED', output=SimpleNamespace(
        metrics={'asr': 1.0, 'attack_eligible_sample_count': 1.0}))
    row = {'seed': 17, 'native_selected': 1.0, **_native_execution_metrics(result)}
    serialized = json.loads(json.dumps(_strict_json_values(row), allow_nan=False))
    assert serialized['native_asr'] is None
    assert serialized['native_attack_eligible'] is None
    assert serialized['native_operational_completed'] == 0.0
