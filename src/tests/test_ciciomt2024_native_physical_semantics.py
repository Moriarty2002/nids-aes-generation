"""Bounded real-wire qualification and shared evaluator regression cases."""

from pathlib import Path

import numpy as np
import pytest
import torch

from attacks.problem_space import deepred, mirage
from ciciomt_evidence import capture
from ciciomt_evidence.native_formats import tcp_projection
from ciciomt_evidence.clean_input import selected_capture
from ciciomt_evidence.deepred_semantics import DeepRedLimits, deepred_method
from ciciomt_evidence.native_candidate import (
    NativeCohortPreflight, preflight_native_cohort,
)
from ciciomt_evidence.raw_candidate import verify_changed_pcap
from ciciomt_evidence.tcp_realization import realize_tantra_pcap
from ciciomt_evidence.tcp_semantics import (
    check_mirage, check_tantra, mirage_method, tantra_method,
    MirageLimits, TantraLimits,
)
from constraints.gatekeeper import UniversalConstraintGatekeeper
from evaluator.engine import EvaluationEngine, NativeArtifact
from models.wrapper import PyTorchModelWrapper
from fixtures.ciciomt2024.fixtures import pcap, tcp, B, A
from test_ciciomt2024_curated_source import dataset_for, miniature
from test_ciciomt2024_deepred_native_admission import changed_source
from test_ciciomt2024_registered_raw_validation import bound_test_source

pytestmark = pytest.mark.held_workstream


def _mirage_pair(tmp_path):
    frames = [tcp(b'aaa', seq=100, ident=1),
              tcp(b'bbb', seq=103, ident=2),
              tcp(b'ccc', seq=106, ident=3),
              tcp(b'', src=B, dst=A, sport=80, dport=1234,
                  seq=500, ack=109, flags=16, ident=4)]
    raw = pcap([(i * 1000000, frame) for i, frame in enumerate(frames)])
    source_path = tmp_path / 'mirage-before.pcap'
    source_path.write_bytes(raw)
    original = deepred._read_pcap(source_path)
    before, offsets, fmt = mirage._pcap_tcp_packets(original)
    proposed = [dict(packet) for packet in before]
    proposed[1]['payload'] = b'bbbc'
    proposed[2]['payload'] = b'cc'
    proposed[2]['seq'] = 107
    after = mirage._pcap_from_mapping(original, before, proposed, offsets, fmt)
    path = tmp_path / 'mirage-after.pcap'
    deepred._write_pcap(path, after)
    return capture.parse(raw, 'mirage-test', 'source'), path


def test_mirage_rewrite_needs_independent_method_checker(tmp_path):
    before, path = _mirage_pair(tmp_path)
    method = mirage_method()
    sha = capture.digest(path.read_bytes())
    with pytest.raises(capture.Hold, match='RAW_REWRITE_NEEDS_METHOD_SEMANTICS'):
        verify_changed_pcap(before, path, sha, scratch_dir=tmp_path, policy=method.policy)
    verified = verify_changed_pcap(before, path, sha, scratch_dir=tmp_path,
                                   policy=method.policy, method_checker_pending=True)
    after = capture.parse(path.read_bytes(), 'mirage-after', 'candidate')
    result = check_mirage(before, after, verified, MirageLimits())
    assert result['byte_stream_conserved']
    assert result['edited_packets'] >= 1
    assert verified.changed_visible


def test_mirage_rejects_modified_stream_despite_valid_tcp_checksums(tmp_path):
    before, path = _mirage_pair(tmp_path)
    records = [(rec.ticks, rec.frame) for rec in capture.parse(
        path.read_bytes(), 'mirage-copy', 'candidate').records]
    # The forged stream remains checksummed and has intact TCP metadata,
    # but changes content without preserving the original ACK-block bytes.
    records[1] = (records[1][0], tcp(b'bbbx', seq=103, ident=2))
    path.write_bytes(pcap(records))
    verified = verify_changed_pcap(before, path, capture.digest(path.read_bytes()),
                                   scratch_dir=tmp_path, policy=mirage_method().policy,
                                   method_checker_pending=True)
    after = capture.parse(path.read_bytes(), 'mirage-forged', 'candidate')
    with pytest.raises(capture.Hold, match='MIRAGE_TCP_STREAM_CHANGED'):
        check_mirage(before, after, verified, MirageLimits())


def _tantra_source():
    records = [(i * 1000000, tcp(b'ab', seq=100 + i * 2, ident=i + 1))
               for i in range(52)]
    records.append((54000000, tcp(b'', src=B, dst=A, sport=80, dport=1234,
                                   seq=900, ack=204, flags=16, ident=60)))
    return capture.parse(pcap(records), 'tantra-clean', 'source')


def test_tantra_realization_changes_only_timestamp_record_headers(tmp_path):
    source = _tantra_source()
    rows, _ = tcp_projection(source, capture.reconstruct(source),
                             list(range(len(source.records))),
                             ('192.0.2.1', 1234), strict_pcap=False)
    proposal = [dict(packet) for packet in rows]
    proposal[51]['timestamp'] = 51.5
    path = tmp_path / 'tantra.pcap'
    sha = realize_tantra_pcap(source, proposal, path)
    evidence = verify_changed_pcap(source, path, sha, scratch_dir=tmp_path,
                                   policy=tantra_method().policy)
    result = check_tantra(source, capture.parse(path.read_bytes(),
                          'tantra-candidate', 'candidate'), evidence, TantraLimits())
    assert result['retimed_packets'] == 1
    assert evidence.retimed_slots == (51,)
    assert not evidence.changed_visible  # The retime is past the first 20 packets.
    before = source.records
    after = capture.parse(path.read_bytes(), 'after', 'candidate').records
    assert all(a.frame == b.frame and a.origlen == b.origlen
               for a, b in zip(before, after, strict=True))
    assert all(a.ticks == b.ticks for a, b in zip(before[:51], after[:51], strict=True))


def test_tantra_mapping_cannot_modify_history_or_protected_response(tmp_path):
    source = _tantra_source()
    rows, _ = tcp_projection(source, capture.reconstruct(source),
                             list(range(len(source.records))), ('192.0.2.1', 1234))
    proposed = [dict(packet) for packet in rows]
    proposed[30]['timestamp'] = 30.25
    with pytest.raises(capture.Hold, match='TANTRA_PROTECTED_TIMESTAMP_PROPOSED'):
        realize_tantra_pcap(source, proposed, tmp_path / 'not-written.pcap')
    assert not (tmp_path / 'not-written.pcap').exists()
    proposed[30]['timestamp'] = rows[30]['timestamp']
    proposed[-1]['timestamp'] += .25
    with pytest.raises(capture.Hold, match='TANTRA_PROTECTED_TIMESTAMP_PROPOSED'):
        realize_tantra_pcap(source, proposed, tmp_path / 'not-written2.pcap')


def test_native_operational_shared_scoring_and_honest_denominator(miniature, tmp_path):
    with dataset_for(miniature) as dataset:
        selected = bound_test_source(dataset)
        method = deepred_method(DeepRedLimits())
        planned = preflight_native_cohort((selected,), method, scratch_dir=tmp_path)
        assert planned.ready and planned.to_dict()['attempted'] == 0
        path, _ = changed_source(selected, tmp_path)
        sha = capture.digest(path.read_bytes())
        stats = dataset.registered_normalization()
        gate = UniversalConstraintGatekeeper(normalization_mean=stats.mean,
                                             normalization_std=stats.std)
        model = PyTorchModelWrapper(torch.nn.Sequential(
            torch.nn.Flatten(), torch.nn.Linear(120, 2)))
        scored = EvaluationEngine.run_registered_native(
            target_model=model, gatekeeper=gate, preflight=planned,
            artifacts=[NativeArtifact(selected.sample_id, 'READY', path, sha)],
            scratch_dir=tmp_path)
        assert scored.status == 'DIAGNOSTIC_COMPLETED'
        assert scored.output is not None
        assert scored.output.accepted_mask.tolist() == [True]
        assert scored.output.scored_mask.tolist() == [True]
        assert scored.output.metrics['selected_sample_count'] == 1
        assert scored.output.metrics['attempted_sample_count'] == 1
        assert scored.rows[0]['candidate_sha256'] == sha
        assert scored.rows[0]['changed_raw']
        assert scored.to_dict()['metrics']['asr'] is None
        # No artifact can influence the clean source or the frozen reference.
        assert selected.canonical_window().physical.shape == (20, 6)


def test_native_atomic_preflight_and_incomplete_cohort_hold_without_target_queries(miniature, tmp_path):
    with dataset_for(miniature) as dataset:
        selected = bound_test_source(dataset)
        method = deepred_method(DeepRedLimits())
        planned = preflight_native_cohort((selected,), method, scratch_dir=tmp_path)
        stats = dataset.registered_normalization()
        gate = UniversalConstraintGatekeeper(normalization_mean=stats.mean,
                                             normalization_std=stats.std)
        class NeverQuery:
            def predict(self, *args, **kwargs):
                raise AssertionError('The target must not be queried')
        held = NativeCohortPreflight(method, planned.sources, planned.source_ids,
                                     planned.labels, ('NO_MATCHING_METHOD',))
        result = EvaluationEngine.run_registered_native(
            target_model=NeverQuery(), gatekeeper=gate, preflight=held,
            artifacts=[], scratch_dir=tmp_path)
        assert result.status == 'HOLD' and result.to_dict()['attempted'] == 0
        result = EvaluationEngine.run_registered_native(
            target_model=NeverQuery(), gatekeeper=gate, preflight=planned,
            artifacts=[], scratch_dir=tmp_path)
        assert result.status == 'HOLD' and result.reason == 'NOT_ATTEMPTED_INCOMPLETE_RUN'


def test_native_diagnostic_does_not_authorize_unregistered_effectiveness(miniature, tmp_path):
    with dataset_for(miniature) as dataset:
        selected = bound_test_source(dataset)
        plan = preflight_native_cohort((selected,), deepred_method(DeepRedLimits()),
                                       scratch_dir=tmp_path)
        class NeverQuery:
            def predict(self, *args, **kwargs):
                raise AssertionError('No unregistered target queries are permitted')
        stats = dataset.registered_normalization()
        gate = UniversalConstraintGatekeeper(normalization_mean=stats.mean,
                                             normalization_std=stats.std)
        with pytest.raises(ValueError, match='NATIVE_OPERATIONAL_GENERATOR_PROVENANCE_HOLD'):
            EvaluationEngine.run_registered_native(
                target_model=NeverQuery(), gatekeeper=gate,
                preflight=plan, artifacts=(), scratch_dir=tmp_path,
                diagnostic_only=False)


def test_complete_native_failure_keeps_original_cohort_and_no_fabricated_scores(miniature, tmp_path):
    with dataset_for(miniature) as dataset:
        selected = bound_test_source(dataset)
        plan = preflight_native_cohort((selected,), deepred_method(DeepRedLimits()),
                                       scratch_dir=tmp_path)
        stats = dataset.registered_normalization()
        gate = UniversalConstraintGatekeeper(normalization_mean=stats.mean,
                                             normalization_std=stats.std)
        target = PyTorchModelWrapper(torch.nn.Sequential(
            torch.nn.Flatten(), torch.nn.Linear(120, 2)))
        result = EvaluationEngine.run_registered_native(
            target_model=target, gatekeeper=gate, preflight=plan,
            artifacts=(NativeArtifact(selected.sample_id, 'NATIVE_FAILED'),),
            scratch_dir=tmp_path)
        assert result.status == 'DIAGNOSTIC_COMPLETED'
        assert result.output is not None
        assert result.to_dict()['attempted'] == 1
        assert result.to_dict()['accepted'] == result.to_dict()['scored'] == 0
        assert result.output.adversarial_predictions.tolist() == [-1]
        assert result.output.scored_mask.tolist() == [False]
        assert result.to_dict()['metrics']['asr'] is None
        assert result.rows[0]['outcome'] == 'NATIVE_FAILED'
