"""Independent native DeepRed verification using real serialized capture bytes."""

from ipaddress import IPv4Address
from pathlib import Path
import struct

import numpy as np
import pytest
import torch

from attacks.problem_space.deepred import DeepRed, _checksum, _mutate, _write_pcap
from ciciomt_evidence import capture
from ciciomt_evidence.clean_input import prepare_clean_representation, selected_capture
from ciciomt_evidence.deepred_semantics import DeepRedLimits, deepred_method
from ciciomt_evidence.native_candidate import verify_native_candidate
from core.provenance import _file_sha256, frozen_model_state_sha256
from evaluator.engine import score_registered_raw_diagnostic
from constraints.gatekeeper import UniversalConstraintGatekeeper
from models.wrapper import PyTorchModelWrapper
from test_ciciomt2024_curated_source import miniature, dataset_for
from test_ciciomt2024_registered_raw_validation import bound_test_source
from workflow.registered_deepred_smoke import _settings, run_registered_deepred_smoke
from runtime.experiment import ExperimentStore
import workflow.registered_deepred_smoke as smoke

pytestmark = pytest.mark.held_workstream


def changed_source(selected, tmp_path, *, delta=48):
    clean = selected_capture(selected, scratch_dir=tmp_path)
    decoded = clean.ledger['entries'][0]['decoded']
    native = prepare_clean_representation(clean, 'deepred', (decoded['src'], decoded['sport'])).native
    modified, counts = _mutate(native, IPv4Address(decoded['src']).packed,
                               np.asarray([float(delta), 0.0], dtype=np.float64),
                               ('src2dst_bytes',), 1500, 4)
    path = tmp_path / 'changed.pcap'
    _write_pcap(path, modified)
    return path, counts


@pytest.mark.parametrize('flatten', (False, True))
def test_real_deepred_mutation_is_independently_qualified(miniature, tmp_path, flatten):
    with dataset_for(miniature, flatten=flatten) as dataset:
        selected = bound_test_source(dataset)
        path, generated = changed_source(selected, tmp_path)
        qualified = verify_native_candidate(
            selected, path, _file_sha256(path), scratch_dir=tmp_path,
            method=deepred_method(DeepRedLimits()))
        assert qualified.registered.source_id == selected.sample_id
        assert qualified.method_evidence['inserted_ip_bytes'] == generated['injected_ip_bytes'] == 48
        assert qualified.registered.evidence.changed_raw
        assert qualified.registered.evidence.changed_visible
        assert qualified.registered.partition == 'test'
        stats = dataset.registered_normalization()
        gate = UniversalConstraintGatekeeper(normalization_mean=stats.mean,
                                             normalization_std=stats.std)
        target = PyTorchModelWrapper(torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(120, 2)))
        diagnostic = score_registered_raw_diagnostic(
            target, gate, selected, path, _file_sha256(path), scratch_dir=tmp_path,
            policy=deepred_method(DeepRedLimits()).policy)
        assert diagnostic.target_candidate_inference_records == 1
        assert diagnostic.candidate_sha256 == qualified.registered.evidence.candidate_sha256
        assert diagnostic.qualification.startswith('MODEL_DIAGNOSTIC_ONLY')


def test_deepred_independent_budget_and_payload_rejections(miniature, tmp_path):
    with dataset_for(miniature) as dataset:
        selected = bound_test_source(dataset)
        path, _ = changed_source(selected, tmp_path)
        with pytest.raises(capture.Hold, match='DEEPRED_BYTE_OBJECTIVE_BUDGET'):
            verify_native_candidate(selected, path, _file_sha256(path), scratch_dir=tmp_path,
                                    method=deepred_method(DeepRedLimits(max_delta_bytes=32)))
        contents = bytearray(path.read_bytes())
        # Modify a new payload byte; repair its UDP checksum to leave a valid
        # wire packet that only the independent method template test rejects.
        pos = len(contents) - 1
        contents[pos] ^= 0x11
        last = contents.rfind(b'\x08\x00\x45') - 12
        assert last > 0
        ip = last + 14
        udp = ip + 20
        struct.pack_into('!H', contents, udp + 6, 0)
        udp_length = struct.unpack_from('!H', contents, udp + 4)[0]
        pseudo = contents[ip+12:ip+20] + struct.pack('!BBH', 0, 17, udp_length)
        value = _checksum(bytes(pseudo + contents[udp:udp+udp_length])) or 0xffff
        struct.pack_into('!H', contents, udp + 6, value)
        path.write_bytes(contents)
        with pytest.raises(capture.Hold, match='DEEPRED_INSERTION_TEMPLATE_OR_BUDGET'):
            verify_native_candidate(selected, path, _file_sha256(path), scratch_dir=tmp_path,
                                    method=deepred_method(DeepRedLimits()))


def test_raw_noop_cannot_be_native_qualified(miniature, tmp_path):
    with dataset_for(miniature) as dataset:
        selected = bound_test_source(dataset)
        clean = selected_capture(selected, scratch_dir=tmp_path)
        path = tmp_path / 'clean.pcap'
        path.write_bytes(clean.raw)
        with pytest.raises(capture.Hold, match='NATIVE_RAW_NO_OP'):
            verify_native_candidate(selected, path, _file_sha256(path), scratch_dir=tmp_path,
                                    method=deepred_method(DeepRedLimits()))


def test_deepred_separate_noise_seed_and_checkpoint_identity(monkeypatch, tmp_path):
    attack = DeepRed(checkpoint=str(tmp_path / 'not-present.pt'), attacker_ip='10.0.0.1')
    loaded = []
    def fake_load(seed):
        loaded.append(seed)
    monkeypatch.setattr(attack, '_load', fake_load)
    # Empty batch still triggers the checkpoint-selection boundary.
    attack.generate_raw([], [], seed=17, checkpoint_seed=1)
    assert loaded == [1]


def test_bounded_run_and_explicit_configuration_constraints(tmp_path):
    with pytest.raises(ValueError, match='DEEPRED_SMOKE_BOUNDS'):
        run_registered_deepred_smoke(dataset_root=tmp_path, experiment_dir=tmp_path,
                                     target_checkpoint=tmp_path / 'not-registered.pt',
                                     scratch_dir=tmp_path / 'output', source_count=5)
    with pytest.raises(ValueError, match='DEEPRED_REGISTERED_CONFIG_REQUIRED'):
        _settings({'attack': {'name': 'mirage'}})
    with pytest.raises(ValueError, match='DEEPRED_UNKNOWN_GENERATOR_SETTINGS'):
        _settings({'attack': {'name': 'deepred', 'bad_runtime_override': 1}})


def test_nonbenign_cohort_is_fixed_and_generator_hold_is_atomic(miniature, tmp_path, monkeypatch):
    dataset = dataset_for(miniature)
    store = ExperimentStore(tmp_path / 'experiment', dataset='ciciomt2024', create=True)
    model = PyTorchModelWrapper(torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(120, 2)))
    meta = {'seed_roles': {'split': 1}, 'input_shape': (20, 6),
            'model_state_sha256': frozen_model_state_sha256(model)}
    checkpoint = tmp_path / 'mock-target.pt'
    torch.save(meta, checkpoint)
    stats = dataset.registered_normalization()
    monkeypatch.setattr(smoke, '_dataset_for_target', lambda *_args: dataset)
    monkeypatch.setattr(smoke, '_qualified_target', lambda *_args: (
        model, UniversalConstraintGatekeeper(normalization_mean=stats.mean,
                                             normalization_std=stats.std), {}))
    result = run_registered_deepred_smoke(
        dataset_root=miniature[0], experiment_dir=store.root,
        target_checkpoint=checkpoint, scratch_dir=tmp_path / 'attempts',
        source_count=2)
    assert len(result['rows']) == 2
    assert all(r['label'] != 0 and not r['attempted'] for r in result['rows'])
    assert all(r['preflight'] == 'NATIVE_INPUT_PREFLIGHT_PASS' for r in result['rows'])
    assert result['status'] == 'HOLD'
    assert result['reason'] == 'REGISTERED_DEEPRED_GENERATOR_CONFIG_REQUIRED'
    assert result['native_generations'] == result['scored'] == 0
    assert result['attack_asr'] is None
    assert (tmp_path / 'attempts' / 'deepred_receipt.json').is_file()


def test_native_generate_raw_writes_a_real_qualified_scratch_pcap(miniature, tmp_path, monkeypatch):
    with dataset_for(miniature) as dataset:
        selected = bound_test_source(dataset)
        clean = selected_capture(selected, scratch_dir=tmp_path)
        first = clean.ledger['entries'][0]['decoded']
        source = tmp_path / 'registered-copy.pcap'
        source.write_bytes(clean.raw)
        attack = DeepRed(output_dir=str(tmp_path / 'native'),
                         checkpoint=str(tmp_path / 'fixture-generator.pt'), seed=1)
        loaded = []
        monkeypatch.setattr(attack, '_load', lambda seed: loaded.append(seed))
        monkeypatch.setattr(attack, '_delta', lambda features, seed: np.array([48., 0.]))
        result = attack.generate_raw([str(source)], [1], attacker_ip=first['src'],
                                     seed=123, checkpoint_seed=1)
        assert loaded == [1]
        assert result.intrinsic_feasible_mask.tolist() == [True]
        path = result.raw_adversarial[0]
        assert path != str(source) and path.startswith(str(tmp_path / 'native'))
        assert _file_sha256(source) == capture.digest(clean.raw)
        verified = verify_native_candidate(selected, path, _file_sha256(Path(path)),
                                           scratch_dir=tmp_path,
                                           method=deepred_method(DeepRedLimits()))
        assert verified.method_evidence['inserted_ip_bytes'] == 48
