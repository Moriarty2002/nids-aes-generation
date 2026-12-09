"""Focused progress regressions; workers remain separate spawned processes."""
from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import threading
import time

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path

from orchestrator.runner import run_seed_jobs
from orchestrator.progress import ProgressPublisher, ProgressRenderer, read_snapshot
from evaluator.logger import setup_logger
from models.wrapper import PyTorchModelWrapper
from models.trainer import train_classifier


def slow_worker(*, config, seed, gpu, logger=None, progress=None):
    """Each worker completes real units before the slow seed finishes."""
    if logger:
        logger.info('synthetic.worker.test seed=%s', seed)
    if progress is not None:
        progress('training_minibatches', completed=0, total=6, unit='batches')
    for idx in range(6):
        time.sleep(0.32 if seed == 1 else 0.27)
        if config.get('fail_seed') == seed and idx == 2:
            raise RuntimeError(f'synthetic worker failure seed={seed}')
        if progress is not None:
            progress('training_minibatches', completed=idx + 1, total=6, unit='batches')
    return {'work': float(seed)}


def test_slow_spawned_worker_advances_units_before_job_completion(tmp_path, capfd):
    """The old Seeds 0/N display stays stagnant through 12 completed minibatches."""
    out = tmp_path / 'execution'
    # A diagnostic replay may reuse a scratch directory; the parent must
    # ignore/discard older observational snapshots before workers start.
    old = ProgressPublisher(out / 'logs', 1, 'slow_worker', min_interval=0)
    old('obsolete_completed_run', status='completed')
    result = []
    errors = []
    def run():
        try:
            result.extend(run_seed_jobs(
                target='test_progress_reporting:slow_worker',
                config={'output_dir': str(out), 'progress': 'on'},
                seeds=[1, 2], gpus=['cpu'], max_workers=2,
            ))
        except BaseException as exc:
            errors.append(exc)
    thread = threading.Thread(target=run)
    thread.start()
    saw_completed_batch_before_seed_done = False
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline and thread.is_alive():
        for seed in (1, 2):
            snapshot = out / 'logs' / f'progress_seed_{seed}.json'
            if snapshot.is_file():
                try:
                    data = json.loads(snapshot.read_text())
                except (ValueError, OSError):
                    continue
                if data.get('phase') == 'training_minibatches' and 0 < data.get('completed', 0) < 6:
                    saw_completed_batch_before_seed_done = True
                    break
        if saw_completed_batch_before_seed_done:
            break
        time.sleep(.025)
    thread.join(timeout=40)
    assert not thread.is_alive(), 'spawned worker did not terminate'
    assert not errors, errors
    assert saw_completed_batch_before_seed_done, 'Seeds 0/N never reports completed minibatches'
    assert [r['seed'] for r in result] == [1, 2]
    captured = capfd.readouterr()
    assert 'obsolete_completed_run' not in captured.out + captured.err
    assert 'logger.ready' not in captured.out + captured.err
    assert 'synthetic.worker.test' not in captured.out + captured.err
    for seed in (1, 2):
        assert 'synthetic.worker.test' in (out / 'logs' / f'seed_{seed}.log').read_text()


def test_atomic_monotonic_phase_snapshots_and_corruption(tmp_path):
    writer = ProgressPublisher(tmp_path, 7, 'train_nids', min_interval=0)
    writer('train_epoch_1', completed=0, total=7, unit='batches')
    writer('train_epoch_1', completed=4, total=7, unit='batches')
    assert read_snapshot(writer.path, seed=7)['completed'] == 4
    with pytest.raises(ValueError, match='monotonic'):
        writer('train_epoch_1', completed=3, total=7)
    with pytest.raises(ValueError, match='completed units'):
        writer('train_epoch_1', completed=8, total=7)
    writer('validation_epoch_1', completed=0, total=3, unit='batches')
    writer('validation_epoch_1', completed=3, total=3, unit='batches')
    assert read_snapshot(writer.path, seed=7)['completed'] == 3
    assert read_snapshot(writer.path, seed=8) is None
    assert not list(tmp_path.glob('*.tmp'))
    writer.path.write_text('{incomplete JSON')
    assert read_snapshot(writer.path, seed=7) is None
    other = ProgressPublisher(tmp_path, 13, 'train_nids', min_interval=0)
    other('fit_sklearn')
    assert read_snapshot(other.path, seed=13)['total'] is None
    assert read_snapshot(writer.path, seed=13) is None


def test_progress_snapshot_throttles_and_io_failure_is_nonfatal(tmp_path):
    writer = ProgressPublisher(tmp_path, 1, 'evaluate_attack', min_interval=500)
    writer('clean_inference', completed=0, total=8)
    old = writer.path.read_bytes()
    writer('clean_inference', completed=4, total=8)
    assert writer.path.read_bytes() == old
    writer('generate_and_gate', completed=0, total=8)
    assert read_snapshot(writer.path, seed=1)['completed'] == 0
    unavailable = tmp_path / 'nowrite'
    unavailable.write_text('not a directory')
    bad = ProgressPublisher(unavailable, 1, 'evaluate_attack')
    bad('loading')
    bad('generating')
    assert bad._disabled


def test_nontty_parent_lines_are_short_no_controls_or_false_overall_eta(tmp_path):
    stream = io.StringIO()
    publisher = ProgressPublisher(tmp_path, 3, 'evaluate_attack', min_interval=0)
    view = ProgressRenderer(seeds=[3], logs_dir=tmp_path, action='evaluate_attack',
                            model='mlp', attack='pgd', enabled=True, stream=stream,
                            tty=False, plaintext_interval=999)
    publisher('load_dataset')
    view.refresh([3])
    publisher('clean_inference', completed=2, total=7, unit='flows')
    view.refresh([3])
    publisher('clean_inference', completed=7, total=7, unit='flows')
    view.refresh([3])
    publisher('finished', status='completed')
    view.refresh([3])
    view.refresh([3])
    view.finish_seed(3, ok=True, log_path=tmp_path / 'seed_3.log')
    view.close()
    output = stream.getvalue()
    assert 'no measured total' in output
    assert 'processed=2/7 flows (29%)' in output
    assert 'completed jobs=1/1' in output
    assert output.count('phase=finished') == 1
    assert '\x1b' not in output and '\r' not in output
    assert 'run 29%' not in output.lower()


def test_tty_mock_tqdm_counts_only_actual_stage_units(tmp_path, monkeypatch):
    import orchestrator.progress as module
    bars = []
    class FakeBar:
        def __init__(self, **kwargs):
            self.total = kwargs['total']; self.n = 0; self.desc = kwargs['desc']
            self.events = []; bars.append(self)
        def reset(self, total): self.total = total; self.n = 0
        def set_description_str(self, value, refresh=False): self.desc = value
        def update(self, amount): self.n += amount; self.events.append(amount)
        def refresh(self): pass
        def close(self): pass
    monkeypatch.setattr(module, 'tqdm', FakeBar)
    publisher = ProgressPublisher(tmp_path, 1, 'train_nids', min_interval=0)
    view = ProgressRenderer(seeds=[1], logs_dir=tmp_path, action='train_nids',
                            model='mlp', attack='none', enabled=True, stream=io.StringIO(), tty=True)
    for completed in range(8):
        publisher('train_epoch_1', completed=completed, total=7, unit='batches')
        view.refresh([1])
    assert bars[0].n == 7 and bars[0].total == 7
    for completed in range(4):
        publisher('validation_epoch_1', completed=completed, total=3, unit='batches')
        view.refresh([1])
    assert bars[0].n == 3 and bars[0].total == 3
    view.finish_seed(1, ok=True, log_path=tmp_path / 'seed_1.log')
    assert bars[1].n == 1 and bars[1].total == 1
    view.close()


def test_tty_phase_without_total_does_not_retain_previous_batch_percentage(tmp_path):
    # Real tqdm retains the previous total on reset(total=None) unless cleared.
    publisher = ProgressPublisher(tmp_path, 1, 'train_nids', min_interval=0)
    view = ProgressRenderer(seeds=[1], logs_dir=tmp_path, action='train_nids',
                            model='mlp', attack='none', enabled=True,
                            stream=io.StringIO(), tty=True)
    try:
        publisher('train_epoch_1', completed=4, total=7, unit='batches')
        view.refresh([1])
        assert view._bars[1].total == 7
        publisher('fitting_sklearn')
        view.refresh([1])
        assert view._bars[1].total is None, 'Opaque stage must not display the prior percentage'
    finally:
        view.close()


def test_actual_training_minibatch_counts_early_stop_and_same_weights():
    train_x = torch.linspace(-1, 1, 14).reshape(-1, 1).repeat(1, 2)
    train_y = (train_x[:, 0] > 0).long()
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=2, shuffle=False)
    val_loader = DataLoader(TensorDataset(train_x[:6], train_y[:6]), batch_size=2)
    def run(progress):
        torch.manual_seed(51)
        wrapper = PyTorchModelWrapper(torch.nn.Linear(2, 2))
        summary = train_classifier(wrapper, train_loader, val_loader, epochs=1,
                                   lr=0.001, weight_decay=0, progress=progress)
        return summary, {k: v.detach().clone() for k,v in wrapper.model.state_dict().items()}
    events = []
    with_progress, state1 = run(lambda phase, **kw: events.append((phase, kw.get('completed'), kw.get('total'))))
    without_progress, state2 = run(None)
    assert [(c,t) for phase,c,t in events if phase == 'train_epoch_1'] == [(i,7) for i in range(8)]
    assert [(c,t) for phase,c,t in events if phase == 'validation_epoch_1'] == [(i,3) for i in range(4)]
    assert with_progress.train_loss == without_progress.train_loss
    assert with_progress.validation_loss == without_progress.validation_loss
    for name in state1:
        assert torch.equal(state1[name], state2[name])
    early = []
    torch.manual_seed(51)
    early_model = PyTorchModelWrapper(torch.nn.Linear(2,2))
    summary = train_classifier(early_model, train_loader, val_loader, epochs=4,
                               lr=0.0, early_stopping_patience=1,
                               early_stopping_monitor='val_loss',
                               progress=lambda phase,**kw: early.append((phase,kw)))
    assert summary.epochs == 2
    assert any(phase == 'training_stopped_early' for phase,_ in early)
    assert not any(phase == 'train_epoch_3' for phase,_ in early)


def test_logging_has_no_worker_terminal_handler(tmp_path):
    logger = setup_logger('progress_worker_test_logger', tmp_path/'worker.log', console=False)
    logger.info('audit-record')
    assert not any(type(h) is logging.StreamHandler for h in logger.handlers)
    assert 'audit-record' in (tmp_path/'worker.log').read_text()
    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()


def test_benign_label_override_rejected_before_target_access(monkeypatch):
    from workflow import evaluate as workflow
    from core.exceptions import ConfigurationError
    class Adapter:
        class_mapping = {'Benign': 0, 'Attack': 1}
        benign_string = 'Benign'
        def raw_arrays(self):
            return np.ones((2, 4), dtype=np.float64), np.array([0, 1],dtype=np.int64)
    monkeypatch.setattr(workflow, '_instantiate_dataset', lambda cfg: Adapter())
    monkeypatch.setattr(workflow, '_inject_dynamic_dataset_shape', lambda cfg: None)
    with pytest.raises(ConfigurationError, match='benign class is encoded as label 0'):
        workflow.evaluate_attack_seed(config={
            'dataset': {'name':'ciciomt2024'}, 'evaluation':{'benign_label':1},
            'model': {'name':'mlp'}, 'attack': {'name':'pgd'},
        }, seed=1, gpu='cpu')


def test_engine_progress_has_identical_predictions_masks_and_query_counts():
    from types import SimpleNamespace
    from attacks.base import AttackResult, FeatureSpaceAttack
    from constraints.gatekeeper import UniversalConstraintGatekeeper
    from evaluator.engine import EvaluationEngine
    from core.dual_representation import encode_normalized32

    names = ('PL','IAT','DIR','WIN','FLG','TTL')
    clean_physical = np.array([[100., .3, 0., 2048., 2., 64.],
                               [100., .3, 0., 2048., 2., 64.],
                               [101., .2, 0., 2048., 2., 64.]],dtype=np.float64)
    class Oracle:
        def __init__(self): self.calls=[]
        def predict(self, x):
            self.calls.append(len(x)); return np.ones(len(x),dtype=np.int64)
    class SurrogateAttack(FeatureSpaceAttack):
        def generate(self, x, y, **kwargs):
            self.model.predict(x)
            return AttackResult(adversarial=np.array(x, dtype=np.float32, copy=True),
                                queries=np.ones(len(x),dtype=np.int64))
    def run(progress):
        target, surrogate = Oracle(),Oracle()
        norm = SimpleNamespace(mean=np.zeros(6,dtype=np.float32),std=np.ones(6,dtype=np.float32))
        engine = EvaluationEngine(target, SurrogateAttack(feature_names=names),
            UniversalConstraintGatekeeper(strict=True), attack_model=surrogate,
            target_normalization=norm, attack_normalization=norm,
            batch_size=2, strict_constraints=True, class_labels=(0,1))
        result = engine.run(encode_normalized32(clean_physical,names,None,None),
             np.ones(3,dtype=np.int64), feature_names=names,
             clean_physical=clean_physical, progress=progress)
        return result, target.calls, surrogate.calls
    out0, tar0, sur0 = run(None)
    events=[]
    out1, tar1, sur1 = run(lambda phase, **kw: events.append((phase,kw.get('completed'),kw.get('total'))))
    assert tar0 == tar1 == [2,1,2,1]
    assert sur0 == sur1 == [2,1]
    for key in ('surrogate_generation_inference_records','surrogate_generation_gradient_forward_records',
                'target_clean_inference_records','target_adversarial_scored_inference_records',
                'attack_eligible_sample_count','feasible_eligible_sample_count','successful_sample_count','asr'):
        assert out0.metrics[key] == out1.metrics[key],key
    for name in ('accepted_mask','scored_mask','baseline_predictions','defended_predictions'):
        np.testing.assert_array_equal(getattr(out0,name),getattr(out1,name))
    assert [(c,t) for phase,c,t in events if phase=='clean_inference'] == [(0,3),(2,3),(3,3)]
    assert [(c,t) for phase,c,t in events if phase=='generate_and_gate'] == [(0,3),(2,3),(3,3)]


def test_shell_matrix_actual_command_counts_and_fail_fast(tmp_path):
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'run_matrix_benchmark.sh'
    fake = tmp_path/'fake_python.sh'
    fake.write_text('''#!/usr/bin/env bash
if [[ "$1" == -c ]]; then
    if [[ "$2" == *uuid* ]]; then echo fixeduuid; fi
    exit 0
fi
if [[ "$1" == -u ]]; then
    echo "$*" >> "$FAKE_COMMANDS"
    n=$(wc -l < "$FAKE_COMMANDS")
    if [[ "${FAIL_AT:-0}" == "$n" ]]; then exit 42; fi
fi
''')
    fake.chmod(0o755)
    source = tmp_path/'dataset.parquet'; source.touch()
    def call(models, attacks, fail_at='0'):
        log = tmp_path/'commands.txt'; log.unlink(missing_ok=True)
        env = os.environ.copy()
        env.update({'PYTHON_BIN':str(fake), 'FAKE_COMMANDS':str(log),
                    'DATASET_PARQUET':str(source), 'EXPERIMENT_DIR':str(tmp_path/'matrix'),
                    'TARGET_MODELS':models, 'ATTACK_MATRIX':attacks,
                    'BUDGET_PROFILE':'smoke', 'PROGRESS':'off','FAIL_AT':fail_at})
        result = subprocess.run(['bash',str(script)], env=env, capture_output=True,
                                text=True,timeout=20)
        commands = log.read_text().splitlines() if log.exists() else []
        return result, commands
    small, rows = call('mlp','pgd nids_constrained_pointwise')
    assert small.returncode==0,small.stderr
    assert len(rows)==4
    assert '1 surrogate + 1 targets + 0 offline generators + 2 evaluations = 4' in small.stdout
    assert small.stdout.count('Command ') == 4
    assert all('progress=off' in row for row in rows)
    big, rows = call('mlp cnn random_forest','pgd nids_constrained_pointwise nids_gan')
    assert big.returncode==0,big.stderr
    assert len(rows)==14
    assert '1 surrogate + 3 targets + 1 offline generators + 9 evaluations = 14' in big.stdout
    assert big.stdout.count('Command ') == 14
    failed, rows = call('mlp', 'pgd nids_constrained_pointwise', fail_at='2')
    assert failed.returncode==42
    assert len(rows)==2
    assert 'FAILED command 2/4 [target]' in failed.stderr


def test_spawned_failure_preserves_traceback_and_no_scientific_success(tmp_path, capfd):
    output = tmp_path / 'failed_execution'
    with pytest.raises(RuntimeError, match='synthetic worker failure seed=2'):
        run_seed_jobs(target='test_progress_reporting:slow_worker',
                      config={'output_dir':str(output),'progress':'on','fail_seed':2},
                      seeds=[1,2], gpus=['cpu'], max_workers=2)
    text = (output/'logs'/'seed_2.log').read_text()
    assert 'Traceback' in text
    assert 'synthetic worker failure seed=2' in text
    failure_status = read_snapshot(output/'logs'/'progress_seed_2.json',seed=2)
    assert failure_status['status'] == 'failed'
    assert failure_status['phase'] == 'training_minibatches'
    assert failure_status['completed'] == 2 and failure_status['total'] == 6
    terminal = capfd.readouterr()
    assert 'logger.ready' not in terminal.out + terminal.err
    assert 'seed=2 failed' in terminal.err
    assert 'seed_2.log' in terminal.err


def test_spawned_progress_off_leaves_only_audit_logs(tmp_path):
    output = tmp_path / 'off_execution'
    stale = ProgressPublisher(output / 'logs', 3, 'slow_worker', min_interval=0)
    stale('old_completed', status='completed')
    rows = run_seed_jobs(target='test_progress_reporting:slow_worker',
                         config={'output_dir':str(output),'progress':'off'},
                         seeds=[3],gpus=['cpu'],max_workers=1)
    assert rows[0]['seed'] == 3
    assert (output/'logs'/'seed_3.log').is_file()
    assert not list((output/'logs').glob('progress_seed_*.json'))
