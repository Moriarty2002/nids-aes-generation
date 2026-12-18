"""Registered ordinary workflow for independently checked native PCAP candidates.

This path uses the same registered target, canonical gate and evaluator as
feature-space attacks. A native generator supplies only packet proposals;
its self-reported feature arrays and feasibility decisions have no authority.
"""

from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from attacks.problem_space.deepred import DeepRed, PcapFlow, _write_pcap
from attacks.problem_space.mirage import MirageProblemSpaceAttack
from attacks.problem_space.tantra import TantraProblemSpaceAttack
from attacks.provenance import generator_artifact_provenance, verify_generator_artifact_provenance
from ciciomt_evidence import capture
from ciciomt_evidence.clean_input import prepare_clean_representation, selected_capture
from ciciomt_evidence.deepred_semantics import DeepRedLimits, deepred_method
from ciciomt_evidence.native_candidate import NativeCohortPreflight, preflight_native_cohort
from ciciomt_evidence.tcp_realization import realize_tantra_pcap
from ciciomt_evidence.tcp_semantics import (MirageLimits, TantraLimits,
                                            mirage_method, tantra_method,
                                            mirage_clean_profile_diagnostics)
from core.provenance import (
    _digest_strings, _file_sha256, load_split_manifest, manifest_hash,
    source_revision_sha256,
)
from core.registry import discover_modules
from core.seed_roles import role_seed
from evaluator.engine import (EvaluationEngine, NativeArtifact, NativeEvaluationResult,
                              NativeGeneratorQualification)
from evaluator.metrics import CLASSIFICATION_METRIC_POLICY_VERSION
from evaluator.logger import ExperimentReporter
from runtime.checkpoints import _load_checkpoint_metadata, _normalization_from_checkpoint
from workflow.detector_loading import load_registered_detector
from runtime.experiment import ExperimentStore
from workflow.native_support import fixed_nonbenign_test_rows
from workflow.registered_raw_smoke import _dataset_for_target, _qualified_target, diagnostic_udp_append


_NATIVE = {
    'deepred': (DeepRed, deepred_method),
    'mirage': (MirageProblemSpaceAttack, mirage_method),
    'tantra': (TantraProblemSpaceAttack, tantra_method),
}


_DEEPRED_SETTINGS = frozenset({
    'checkpoint', 'training_npz', 'attack_features', 'attacker_ip', 'output_dir',
    'max_delta_bytes', 'max_delta_max_ps', 'mtu', 'max_added_packets',
    'latent_dim', 'batch_size', 'gan_epochs', 'learning_rate',
})


def native_attack_parameters(attack_config: Mapping) -> dict:
    """Resolve native settings once for the generator and physical checker.

    DeepRed's original configuration is flat, unlike Mirage and TANTRA. Both
    declarations are supported, but conflicting values are never silently
    assigned to different sides of the physical validity contract.
    """
    params = attack_config.get('params') or {}
    if not isinstance(params, Mapping):
        raise ValueError('NATIVE_ATTACK_PARAMS_MUST_BE_MAPPING')
    result = dict(params)
    if str(attack_config.get('name')) == 'deepred':
        for name in _DEEPRED_SETTINGS & set(attack_config):
            value = attack_config[name]
            if name in result and result[name] != value:
                raise ValueError(f'NATIVE_ATTACK_PARAMETER_CONFLICT:{name}')
            result[name] = value
    return result


def native_method_spec(name: str, params: Mapping):
    """Use exactly the independent checker for each declared native mechanism."""
    if name == 'deepred':
        options = {k: params[k] for k in ('mtu', 'max_added_packets', 'max_delta_bytes', 'max_delta_max_ps')
                   if k in params}
        if 'attack_features' in params:
            options['selected_features'] = tuple(params['attack_features'])
        return deepred_method(DeepRedLimits(**options))
    if name == 'mirage':
        return mirage_method(MirageLimits(**{k: params[k] for k in ('min_payload', 'max_payload')
                                            if k in params}))
    if name == 'tantra':
        return tantra_method(TantraLimits(**{k: params[k] for k in ('window_size', 'max_payload')
                                            if k in params}))
    raise ValueError('NATIVE_UNSUPPORTED_METHOD')


def _registered_generator(dataset, store: ExperimentStore, config: Mapping,
                          target_manifest: Mapping, seed: int):
    """Bind learned proposals to an immutable generator and independent TRAIN source.

    This is performed before the first generator call. A filename or returned
    checkpoint hash alone never establishes fitting membership or independence.
    """
    attack_cfg = dict(config['attack'])
    name = str(attack_cfg['name'])
    if name not in _NATIVE:
        raise ValueError('NATIVE_GENERATOR_METHOD_UNSUPPORTED')
    source_cfg = dict(config.get('surrogate_model') or {})
    mode = str(config.get('evaluation', {}).get('attack_access', 'transfer')).lower()
    if name in ('deepred', 'mirage') and (not source_cfg or not source_cfg.get('enabled', True)
                                            or mode != 'transfer'):
        raise ValueError('NATIVE_INDEPENDENT_SURROGATE_REQUIRED')
    if name == 'tantra' and mode != 'model_independent':
        raise ValueError('TANTRA_MODEL_INDEPENDENT_TRAIN_REQUIRED')
    if mode == 'transfer':
        source_seed = role_seed(config, 'surrogate', seed)
        source_path = store.model_path(source_cfg['name'], 'none', source_seed, role='surrogates')
        store.validate_template(source_cfg.get('checkpoint'), source_path, source_seed, role='surrogate_model')
        store.require('model', source_path, seed=source_seed)
        meta = _load_checkpoint_metadata(source_path)
        source_manifest = load_split_manifest(
            source_path.parent / 'split_manifest.json', dataset, dataset._labels,
            int(meta['seed_roles']['split']), expected_hash=meta.get('split_manifest_sha256'))
        if (meta.get('experiment_id') != store.read()['experiment_id']
                or meta.get('dataset_identity') != source_manifest['identity']
                or meta.get('class_mapping') != dataset.class_mapping
                or meta.get('num_classes') != len(dataset.class_mapping)
                or meta.get('model_state_sha256') == config['_native_target_state']):
            raise ValueError('NATIVE_SURROGATE_INDEPENDENCE_OR_IDENTITY_HOLD')
        for partition in ('train_ids', 'validation_ids', 'test_ids'):
            if source_manifest[partition] != target_manifest[partition]:
                raise ValueError('NATIVE_SURROGATE_SPLIT_DIFFERENCE')
        source_state = meta.get('model_state_sha256')
        source_sha = _file_sha256(source_path)
        source_shape = tuple(meta['input_shape'])
        source_role = 'surrogate_model'
    else:
        source_manifest = target_manifest
        source_state, source_sha = '', None
        source_shape = tuple(config['_native_target_shape'])
        source_role = 'model'
    checkpoint = store.generator_path(name, str(attack_cfg.get('variant', 'default')), seed)
    configured_path = attack_cfg.get('checkpoint', (attack_cfg.get('params') or {}).get('checkpoint'))
    store.validate_template(configured_path, checkpoint, seed, role='attack')
    store.require('generator', checkpoint, seed=seed, configuration=attack_cfg)
    expected = generator_artifact_provenance(
        manifest=source_manifest, source_state_sha256=source_state,
        source_checkpoint_sha256=source_sha, source_role=source_role,
        attack_config=attack_cfg, seed=seed, input_shape=source_shape,
        feature_names=dataset.feature_names, class_mapping=dataset.class_mapping,
        access_mode=mode)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    verify_generator_artifact_provenance(payload, expected)
    actual_ids = payload.get('training_sample_ids')
    if (not isinstance(actual_ids, list) or not actual_ids
            or len(actual_ids) != len(set(actual_ids))
            or not set(actual_ids).issubset(set(source_manifest['train_ids']))):
        raise ValueError('NATIVE_GENERATOR_TRAIN_MEMBERSHIP_HOLD')
    params = native_attack_parameters(attack_cfg)
    params['checkpoint'] = str(checkpoint)
    params['seed'] = seed
    params['device'] = 'cpu'
    if name == 'deepred':
        # Endpoint identity varies with the selected source. Never fit a fixed
        # attacker address into the authority for an entire CICIoMT cohort.
        params['attacker_ip'] = None
    elif name in ('mirage', 'tantra'):
        params['target_label'] = 0
    attack = _NATIVE[name][0](**params)
    attack.expected_provenance = expected
    attack._load(seed)
    evidence = dict(generator_sha256=_file_sha256(checkpoint),
                    source_role=source_role, training_count=len(actual_ids),
                    training_ids_sha256=hashlib.sha256('\n'.join(actual_ids).encode()).hexdigest())
    # The producer and the evaluator share this immutable registration, never
    # a feasibility decision returned by the generator.
    qualification = NativeGeneratorQualification(
        method=name, checkpoint=checkpoint,
        checkpoint_sha256=evidence['generator_sha256'],
        expected_provenance=expected,
        authorized_train_ids=frozenset(str(v) for v in source_manifest['train_ids']))
    return attack, evidence, qualification


def generate_native_artifacts(
    preflight: NativeCohortPreflight, attack, *, seed: int, scratch_dir: Path,
) -> tuple[NativeArtifact, ...]:
    """Realize native proposals, retaining an atomic failure ledger.

    A generator's intrinsic mask indicates only whether it supplied a proposal.
    The common evaluator must still reopen and independently admit its bytes.
    """
    if not preflight.ready or not scratch_dir.is_dir():
        raise ValueError('NATIVE_ATOMIC_PREFLIGHT_REQUIRED')
    name = preflight.method.policy.method
    artifacts = []
    for i, (selected, label) in enumerate(zip(preflight.sources, preflight.labels, strict=True)):
        try:
            clean = selected_capture(selected, scratch_dir=scratch_dir)
            endpoint = tuple(clean.ledger['flows'][0]['anchor'])
            native = prepare_clean_representation(clean, name, endpoint).native
            kwargs = {'seed': seed}
            if name == 'deepred':
                kwargs.update(attacker_ip=endpoint[0], checkpoint_seed=seed)
            result = attack.generate_raw([native], np.asarray([label], dtype=np.int64), **kwargs)
            proposals = result.raw_adversarial
            if not isinstance(proposals, (list, tuple, np.ndarray)) or len(proposals) != 1:
                raise ValueError('NATIVE_GENERATOR_OUTPUT_NOT_ONE_TO_ONE')
            if result.queries is not None and np.asarray(result.queries).shape != (1,):
                raise ValueError('NATIVE_GENERATOR_QUERY_SHAPE_INVALID')
            queries = None if result.queries is None else int(np.asarray(result.queries)[0])
            if queries is not None and queries < 0:
                raise ValueError('NATIVE_GENERATOR_QUERY_COUNT_INVALID')
            feasible = result.intrinsic_feasible_mask
            if feasible is not None and np.asarray(feasible).shape != (1,):
                raise ValueError('NATIVE_GENERATOR_FEASIBILITY_SHAPE_INVALID')
            if proposals[0] is native or (feasible is not None and not bool(np.asarray(feasible)[0])):
                artifacts.append(NativeArtifact(selected.sample_id, 'NATIVE_FAILED',
                                                generator_queries=queries))
                continue
            path = scratch_dir / f'native_{i:02d}_{selected.sample_id[:16]}.pcap'
            if path.exists():
                raise ValueError('NATIVE_CANDIDATE_FILENAME_COLLISION')
            if name in ('deepred', 'mirage'):
                if not isinstance(proposals[0], PcapFlow):
                    raise ValueError('NATIVE_PROPOSAL_NOT_PCAP')
                _write_pcap(path, proposals[0])
            else:
                realize_tantra_pcap(clean.observed, proposals[0], path)
            artifacts.append(NativeArtifact(selected.sample_id, 'READY', path,
                                            _file_sha256(path), queries))
        except (capture.Hold, ValueError, TypeError, RuntimeError, OSError) as error:
            # A producer exception invalidates the run atomically. Earlier
            # generated bytes remain available for audit but are not scored.
            artifacts.append(NativeArtifact(
                selected.sample_id, 'NATIVE_FAILED',
                reason=f'{type(error).__name__}:{error}'))
            artifacts.extend(NativeArtifact(
                source.sample_id, 'NOT_ATTEMPTED_INCOMPLETE_RUN')
                for source in preflight.sources[i + 1:])
            break
    return tuple(artifacts)


def _registered_native_protocol(*, config: Mapping, seed: int,
                                store: ExperimentStore, manifest: Mapping,
                                target_meta: Mapping, target_checkpoint: Path,
                                source_ids: tuple[str, ...], source_rows: tuple[int, ...],
                                detector_evidence: Mapping | None) -> dict:
    """Record the ordinary evaluation identities without claiming full-TEST coverage.

    All native candidates in this workflow are selected non-benign TEST sources.
    That is a valid fixed attack cohort, but it is not the complete registered
    TEST population expected by research-scale paired comparison reports.
    """
    test_ids = tuple(str(v) for v in manifest['test_ids'])
    if (len(source_rows) != len(source_ids) or not source_ids
            or len(set(source_ids)) != len(source_ids)
            or not set(source_ids).issubset(set(test_ids))):
        raise ValueError('NATIVE_PROTOCOL_SELECTED_IDS_NOT_REGISTERED_TEST')
    identity = manifest['identity']
    attack = config['attack']
    target = config['model']
    evaluation = config['evaluation']
    target_seed = role_seed(config, 'target', seed)
    attack_seed = role_seed(config, 'attack', seed)
    access = str(evaluation.get('attack_access', 'transfer')).lower()
    return {
        'source_revision_sha256': source_revision_sha256(),
        'experiment_id': store.read()['experiment_id'],
        'dataset_source_sha256': identity['source_sha256'],
        'manifest_sha256': manifest_hash(manifest),
        'selected_test_ids_sha256': _digest_strings(source_ids),
        'registered_full_test_ids_sha256': _digest_strings(test_ids),
        'registered_full_test_count': len(test_ids),
        'selected_test_count': len(source_ids),
        'selected_test_rows': list(source_rows),
        'evaluation_population': 'selected_registered_test_nonbenign',
        'evaluation_status': 'native_registered_bounded',
        'attack_name': str(attack['name']),
        'attack_access': access,
        'budget_profile': config.get('budget', {}).get('name', 'smoke'),
        'budget_mode_requested': attack.get('budget_mode', 'native'),
        'budget_mode_effective': 'native',
        'threat_model_id': 'ciciomt2024_first_sender_control_native_pcap_v1',
        'physical_transformation_sha256': hashlib.sha256(json.dumps(
            identity.get('transformation'), sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest(),
        'class_mapping_sha256': hashlib.sha256(json.dumps(
            target_meta['class_mapping'], sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest(),
        'target_architecture_params_sha256': hashlib.sha256(json.dumps(
            target_meta['model_params'], sort_keys=True, default=str).encode()).hexdigest(),
        'target_checkpoint_sha256': _file_sha256(target_checkpoint),
        'target_defense_mode': str(target.get('training', {}).get('defense_mode', 'none')),
        'detector_artifact': dict(detector_evidence or {}),
        'target_label': 0,
        'seed_roles': {'split': int(manifest['seed']), 'target_model': int(target_seed),
                       'attack': int(attack_seed), 'worker_replica': int(seed),
                       'surrogate': (role_seed(config, 'surrogate', seed)
                                     if access == 'transfer' else None),
                       'detector': (role_seed(config, 'detector', target_seed)
                                    if (config.get('detector') or {}).get('enabled') else None)},
        'sequence_policy': (identity.get('transformation') or {}).get('sequence_policy'),
        'split_policy_version': manifest.get('split_policy', {}).get('version'),
        'classification_metric_policy_version': CLASSIFICATION_METRIC_POLICY_VERSION,
        'final_budget_policy_version': 'native_packet_method_specific_v1',
        'padding_occupancy_policy_version': 'canonical_prefix_v1',
        'query_accounting_policy_version': 'observed_native_generator_queries_v1',
        'strict_constraints': True,
        'final_hard_budget': None,
        'comparable_budget_id': None,
        'population_note': ('Counts and metrics describe only predeclared selected '
                            'non-benign TEST sources, not the full registered TEST set.'),
    }


def _persist_native_result(root: Path, seed: int, result: NativeEvaluationResult,
                           provenance: dict, source_rows: tuple[int, ...],
                           group_ids: tuple[str, ...],
                           protocol: Mapping | None = None) -> None:
    """Use ordinary prediction/report paths and keep every selected-source outcome."""
    run = root / 'per_seed'
    run.mkdir(parents=True, exist_ok=True)
    receipt = result.to_dict()
    receipt.update(registered_test_rows=list(source_rows), generator=provenance,
                   scope=('NATIVE_DIAGNOSTIC_NO_ATTACK_ASR' if provenance['status'] != 'OPERATIONAL_REGISTERED'
                          else 'NATIVE_OPERATIONAL_REGISTERED'))
    (run / f'native_outcomes_seed{seed}.json').write_text(
        json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if protocol is not None:
        # The existing research reporter only admits completed *full* TEST
        # protocols. This per-seed record uses its familiar structure but
        # declares the actual selected native cohort explicitly.
        evaluation = dict(seed=int(seed), target_model=protocol.get('target_model'),
                          protocol=dict(protocol), metrics=receipt['metrics'],
                          native_outcome_status=result.status,
                          native_outcomes_file=f'native_outcomes_seed{seed}.json',
                          class_support_by_population={
                              'selected_registered_test_nonbenign': {
                                  str(label): sum(int(row['label']) == label for row in result.rows)
                                  for label in sorted(set(int(row['label']) for row in result.rows))}})
        (run / f'evaluate_seed_{seed}.json').write_text(
            json.dumps(evaluation, sort_keys=True, indent=2, allow_nan=False) + '\n',
            encoding='utf-8')
    if result.output is None:
        return
    truth = np.asarray([row['label'] for row in result.rows], dtype=np.int64)
    baseline = result.output.baseline_predictions
    changed = result.output.adversarial_predictions
    scored = result.output.scored_mask
    defended = baseline.copy()
    defended[scored] = changed[scored]
    np.savez_compressed(run / f'matched_outcomes_seed{seed}.npz',
                        sample_ids=np.asarray([row['source_id'] for row in result.rows], dtype=str),
                        group_ids=np.asarray(group_ids, dtype=str),
                        test_rows=np.asarray(source_rows, dtype=np.int64),
                        true_labels=truth, clean_predictions=baseline,
                        adversarial_predictions_scored_only=changed,
                        constraint_gated_defended_predictions=defended,
                        accepted_mask=result.output.accepted_mask,
                        scored_mask=scored,
                        attempted_mask=np.asarray([row['attempted'] for row in result.rows], dtype=bool),
                        method_supported_mask=np.asarray([row['preflight'] == 'SUPPORTED'
                                                          for row in result.rows], dtype=bool),
                        raw_changed_mask=np.asarray([row['changed_raw'] for row in result.rows], dtype=bool),
                        model_visible_changed_mask=np.asarray([row['changed_visible']
                                                              for row in result.rows], dtype=bool),
                        physical_noop_mask=result.output.physical_noop_mask,
                        source_sha256=np.asarray([row['source_sha256'] or '' for row in result.rows], dtype=str),
                        candidate_sha256=np.asarray([row['candidate_sha256'] or ''
                                                     for row in result.rows], dtype=str),
                        surrogate_inference_queries_per_sample=np.asarray([
                            -1 if row.get('generator_queries') is None
                            else row['generator_queries'] for row in result.rows], dtype=np.int64),
                        outcome=np.asarray([row['outcome'] for row in result.rows], dtype=str))
    reporter = ExperimentReporter(root, class_names=None)
    reporter.save_predictions(seed, truth[scored], baseline[scored], changed[scored])
    reporter.save_seed_report(seed, result.output.metrics, truth[scored], changed[scored])


def diagnostic_tantra_delay(clean, destination: Path) -> str:
    """One fixed, sender-only positive-tick retime past TANTRA's 50-packet history.

    This is a physical test stimulus, never the learned TANTRA generator.
    When real packet chronology leaves no permitted change, report HOLD.
    """
    endpoint = tuple(clean.ledger['flows'][0]['anchor'])
    proposed = prepare_clean_representation(clean, 'tantra', endpoint).native
    original = clean.observed
    # Delaying the last sender record avoids reversing cumulative delay for
    # any subsequent unmodified sender packet.
    for index in range(len(original.records) - 1, 49, -1):
        if proposed[index]['direction'] != 0:
            continue
        before = original.records[index]
        tick = before.ticks + 1
        if index + 1 < len(original.records) and tick > original.records[index + 1].ticks:
            continue
        seconds, fraction = divmod(tick, original.resolution)
        if seconds >= 2**32:
            continue
        candidate = [dict(packet) for packet in proposed]
        candidate[index]['timestamp'] = seconds + fraction / original.resolution
        try:
            return realize_tantra_pcap(original, candidate, destination)
        except capture.Hold as error:
            if destination.exists():
                raise
            if 'NO_CHANGE' not in str(error):
                raise
    raise capture.Hold('TANTRA_DIAGNOSTIC_NO_EDITABLE_POSITIVE_TICK')


def _native_execution_metrics(result: NativeEvaluationResult) -> dict[str, float]:
    """Project existing evaluator metrics only for a completed operational run.

    HOLD and diagnostic runs never acquire an effectiveness observation. NaN
    becomes JSON null in the ordinary summary serializer, not a fabricated zero.
    """
    measured = result.output.metrics if (result.status == 'COMPLETED'
                                         and result.output is not None) else None
    names = {
        'native_attack_eligible': 'attack_eligible_sample_count',
        'native_attack_feasible_eligible': 'feasible_eligible_sample_count',
        'native_attack_successful': 'successful_sample_count',
        'native_asr': 'asr',
        'native_asr_conditional_on_feasibility': 'asr_conditional_on_feasibility',
        'native_other_attack_misclassification_count': 'other_attack_misclassification_count',
    }
    metrics = {name: float(measured.get(source, float('nan'))) if measured is not None
               else float('nan') for name, source in names.items()}
    metrics['native_operational_completed'] = float(measured is not None)
    return metrics


def evaluate_registered_native_seed(*, config: Mapping, seed: int, gpu: str = 'cpu') -> dict[str, float]:
    """Evaluate one declared registered native cohort through the ordinary path.

    The selected population is immutable for this run. Engineering smoke size
    and later experimental cohort size are controlled by configuration, not by
    replacing sources after learning their support or target predictions.
    """
    del gpu  # Current bounded native qualification uses the CPU target loader.
    cfg = dict(config)
    evaluation = dict(cfg.get('evaluation') or {})
    if evaluation.get('native_mode') not in (
        'registered_generator_diagnostic', 'registered_generator_operational',
        'udp_physical_diagnostic', 'tcp_physical_diagnostic'):
        raise ValueError('NATIVE_OPERATIONAL_ASR_NOT_AUTHORIZED')
    if (cfg.get('budget', {}).get('name', 'smoke') not in ('smoke', 'research')
            or not evaluation.get('strict_constraints', True)
            or evaluation.get('benign_label', 0) != 0
            or cfg['dataset']['name'] != 'ciciomt2024'
            or cfg['attack']['name'] not in _NATIVE):
        raise ValueError('NATIVE_REGISTERED_EVALUATION_CONTRACT_REQUIRED')
    mode = evaluation['native_mode']
    if mode == 'udp_physical_diagnostic' and cfg['attack']['name'] != 'deepred':
        raise ValueError('NATIVE_DIAGNOSTIC_UDP_ONLY')
    if mode == 'tcp_physical_diagnostic' and cfg['attack']['name'] != 'tantra':
        raise ValueError('NATIVE_DIAGNOSTIC_TCP_TANTRA_ONLY')
    diagnostic_only = mode != 'registered_generator_operational' 
    declared_rows = evaluation.get('native_test_rows')
    max_sources = evaluation.get('native_max_sources', 64)
    if (cfg.get('budget', {}).get('name', 'smoke') == 'research'
            and 'native_max_sources' not in evaluation):
        raise ValueError('NATIVE_RESEARCH_EXPLICIT_SOURCE_CAP_REQUIRED')
    # The upper guard prevents accidental unbounded capture materialization.
    # A caller requesting more than the default must declare its capacity.
    if type(max_sources) is not int or not 1 <= max_sources <= 8192:
        raise ValueError('NATIVE_EXPLICIT_SOURCE_CAP_INVALID')
    if (not isinstance(declared_rows, (list, tuple)) or not declared_rows
            or len(declared_rows) > max_sources
            or any(type(i) is not int for i in declared_rows)):
        raise ValueError('NATIVE_EXPLICIT_TEST_COHORT_REQUIRED')
    output = Path(cfg['output_dir']).expanduser().resolve()
    data_root = Path(cfg['dataset']['params']['collection_root']).expanduser().resolve()
    store = ExperimentStore(cfg.get('experiment_dir'), dataset='ciciomt2024')
    # Normal registered execution output is created by the orchestrator.
    # Its fresh configuration/log shell is allowed, but never checkpoint or
    # dataset storage, or a previous run with native results already present.
    registered_execution = output.is_relative_to(store.root / 'executions')
    if (output.is_relative_to(data_root)
            or (output.is_relative_to(store.root) and not registered_execution)):
        raise ValueError('NATIVE_OUTPUT_OVERLAPS_REGISTERED_STORAGE')
    if output.exists():
        shell_files = {'config.yaml', 'resolved_config.json', 'environment.json', 'logs'}
        if (not registered_execution or not output.is_dir()
                or any(child.name not in shell_files or child.is_symlink()
                       for child in output.iterdir())):
            raise ValueError('NATIVE_OUTPUT_EXISTS_NO_OVERWRITE')
    checkpoint = Path(str(cfg['model']['checkpoint']).format(seed=role_seed(cfg, 'target', seed))).resolve()
    meta = _load_checkpoint_metadata(checkpoint)
    split_seed = int(meta['seed_roles']['split'])
    shape = tuple(meta.get('input_shape', ()))
    if shape not in ((120,), (20, 6)):
        raise ValueError('NATIVE_FROZEN_TARGET_SHAPE_UNSUPPORTED')
    discover_modules(('data', 'models', 'attacks'))
    dataset = _dataset_for_target(data_root, split_seed, shape == (120,))
    try:
        target, gate, manifest = _qualified_target(dataset, store, checkpoint, meta)
        # An enabled registered detector must be used or reject the run before
        # generation; silently reporting an undefended score is not allowed.
        detector, detector_evidence = load_registered_detector(
            cfg=cfg, store=store, target_wrapper=target, target_ckpt=checkpoint,
            target_meta=meta, target_digest=meta['model_state_sha256'],
            target_seed=role_seed(cfg, 'target', seed),
            detector_seed=role_seed(cfg, 'detector', role_seed(cfg, 'target', seed)),
            seed=seed, target_norm=(
                _normalization_from_checkpoint(meta, tuple(dataset.feature_names),
                                               role='target model')
                if bool((cfg.get('detector') or {}).get('enabled', False)) else None),
            feature_names=tuple(dataset.feature_names))
        registered_rows, population = fixed_nonbenign_test_rows(
            dataset._labels, dataset.partition_indices['test'], declared_rows,
            limit=max_sources)
        indices = np.asarray(registered_rows, dtype=np.int64)
        sources = tuple(dataset.raw_traffic.select(registered_rows).bind_reference(
            dataset._canonical[indices].reshape((len(indices), 120) if dataset.flatten
                                                else (len(indices), 20, 6)),
            dataset.valid_mask[indices], [dataset.sample_ids[i] for i in registered_rows]))
        spec = native_method_spec(cfg['attack']['name'], native_attack_parameters(cfg['attack']))
        if not output.exists():
            output.mkdir(parents=True, exist_ok=False)
        scratch = output / 'native_scratch'
        scratch.mkdir()
        plan = preflight_native_cohort(sources, spec, scratch_dir=scratch)
        provenance = {'status': 'NOT_USED' if mode.endswith('physical_diagnostic') else 'HOLD'}
        qualification = None
        artifacts: tuple[NativeArtifact, ...] = ()
        if plan.ready:
            if mode.endswith('physical_diagnostic'):
                if len(sources) != 1:
                    raise ValueError('NATIVE_DIAGNOSTIC_REQUIRES_ONE_SOURCE')
                clean = selected_capture(sources[0], scratch_dir=scratch)
                path = scratch / 'physical_diagnostic.pcap'
                if mode == 'udp_physical_diagnostic':
                    digest, _ = diagnostic_udp_append(clean, path)
                else:
                    digest = diagnostic_tantra_delay(clean, path)
                artifacts = (NativeArtifact(sources[0].sample_id, 'READY', path, digest),)
            else:
                binding = dict(cfg)
                binding['_native_target_state'] = meta['model_state_sha256']
                binding['_native_target_shape'] = shape
                try:
                    attack, qualified, qualification = _registered_generator(
                        dataset, store, binding, manifest, role_seed(cfg, 'attack', seed))
                except (ValueError, KeyError, OSError, RuntimeError) as error:
                    provenance = {'status': 'HOLD', 'reason': str(error)}
                else:
                    provenance = {'status': ('REGISTERED_VERIFIED' if diagnostic_only
                                             else 'OPERATIONAL_REGISTERED'), **qualified}
                    artifacts = generate_native_artifacts(plan, attack,
                                                           seed=role_seed(cfg, 'attack', seed),
                                                           scratch_dir=scratch)
        if plan.ready and provenance['status'] == 'HOLD':
            # Missing registered fitting artifacts stop before generation;
            # they are not a crashed or partially attempted cohort.
            artifacts = tuple(NativeArtifact(source.sample_id,
                              'NOT_ATTEMPTED_GENERATOR_HOLD',
                              reason=provenance.get('reason', 'REGISTERED_GENERATOR_UNAVAILABLE'))
                              for source in sources)
        result = EvaluationEngine.run_registered_native(
            target_model=target, gatekeeper=gate, preflight=plan,
            artifacts=artifacts, scratch_dir=scratch, diagnostic_only=(
                diagnostic_only or qualification is None),
            generator_qualification=qualification,
            detector=detector,
            class_labels=tuple(range(len(dataset.class_mapping))),
            class_names=tuple(str(v) for v in dataset.classes))
        stats = dataset.registered_normalization()
        provenance['detector'] = detector_evidence
        provenance['registered_target_checkpoint_sha256'] = _file_sha256(checkpoint)
        provenance['registered_target_state_sha256'] = meta['model_state_sha256']
        provenance['normalization_mean_std_sha256'] = hashlib.sha256(
            stats.mean.tobytes() + stats.std.tobytes()).hexdigest()
        protocol = _registered_native_protocol(
            config=cfg, seed=seed, store=store, manifest=manifest,
            target_meta=meta, target_checkpoint=checkpoint,
            source_ids=tuple(source.sample_id for source in sources),
            source_rows=registered_rows, detector_evidence=detector_evidence)
        protocol['target_model'] = str(cfg['model']['name'])
        protocol['normalization_mean_std_sha256'] = provenance['normalization_mean_std_sha256']
        protocol['generator_registration_status'] = provenance['status']
        protocol['generator_checkpoint_sha256'] = provenance.get('generator_sha256')
        protocol['native_execution_status'] = result.status
        protocol['evaluation_status'] = ('native_registered_operational_bounded'
                                         if result.status == 'COMPLETED'
                                         else 'native_registered_diagnostic_or_hold')
        _persist_native_result(output, seed, result, provenance, registered_rows,
                               tuple(source.group_id for source in sources),
                               protocol=protocol)
        return dict(native_selected=float(len(registered_rows)),
                    native_nonbenign_test_population=float(population),
                    native_preflight_supported=float(sum(reason is None for reason in plan.reasons)),
                    native_attempted=float(sum(row['attempted'] for row in result.rows)),
                    native_accepted=float(sum(row['accepted'] for row in result.rows)),
                    native_scored=float(sum(row['scored'] for row in result.rows)),
                    **_native_execution_metrics(result))
    finally:
        dataset.close()


def inventory_native_support(*, dataset_root: str | Path, experiment_dir: str | Path,
                             checkpoint: str | Path, method: str | Sequence[str],
                             test_rows: Sequence[int], scratch_dir: str | Path) -> dict:
    """Survey fixed registered TEST rows for one or more native methods.

    Sharing the registered loader across methods avoids redundant physical
    source reads. No generator, surrogate or target inference is performed.
    """
    if not 1 <= len(test_rows) <= 32 or any(type(i) is not int for i in test_rows):
        raise ValueError('NATIVE_SUPPORT_INVENTORY_MAX32_EXPLICIT_ROWS')
    methods = (method,) if isinstance(method, str) else tuple(method)
    if not methods or len(set(methods)) != len(methods):
        raise ValueError('NATIVE_INVENTORY_METHODS_INVALID')
    specs = {name: native_method_spec(name, {}) for name in methods}
    root = Path(dataset_root).resolve()
    scratch = Path(scratch_dir).resolve()
    if not scratch.is_dir() or scratch.is_relative_to(root):
        raise ValueError('NATIVE_INVENTORY_SCRATCH_OUTSIDE_DATA_REQUIRED')
    store = ExperimentStore(experiment_dir, dataset='ciciomt2024')
    checkpoint = Path(checkpoint).resolve()
    metadata = _load_checkpoint_metadata(checkpoint)
    shape = tuple(metadata.get('input_shape', ()))
    if shape not in ((120,), (20, 6)):
        raise ValueError('NATIVE_INVENTORY_TARGET_SHAPE_UNSUPPORTED')
    discover_modules(('data', 'models', 'attacks'))
    dataset = _dataset_for_target(root, int(metadata['seed_roles']['split']), shape == (120,))
    try:
        # The target registration binds the split, but no target prediction is
        # requested by this source-only eligibility inventory.
        _qualified_target(dataset, store, checkpoint, metadata)
        rows, population = fixed_nonbenign_test_rows(
            dataset._labels, dataset.partition_indices['test'], test_rows, limit=32)
        positions = np.asarray(rows, dtype=np.int64)
        sources = tuple(dataset.raw_traffic.select(rows).bind_reference(
            dataset._canonical[positions].reshape((len(rows), 120) if dataset.flatten
                                                  else (len(rows), 20, 6)),
            dataset.valid_mask[positions], [dataset.sample_ids[i] for i in rows]))
        results = {}
        for name, spec in specs.items():
            records = []
            for selected in sources:
                plan = preflight_native_cohort((selected,), spec, scratch_dir=scratch)
                _, metadata_row = selected._metadata()
                count = int(metadata_row['observed_count'])
                detail = None
                if name == 'mirage' and not plan.ready:
                    try:
                        clean = selected_capture(selected, scratch_dir=scratch)
                        detail = mirage_clean_profile_diagnostics(clean.observed)
                    except (capture.Hold, ValueError) as error:
                        detail = {'inspection_hold': str(error)}
                records.append(dict(row=selected.row, source_id=selected.sample_id,
                                    label=int(dataset._labels[selected.row]),
                                    source_packet_count=count,
                                    preflight='SUPPORTED' if plan.ready else 'HOLD',
                                    reason=plan.reasons[0],
                                    source_profile_diagnostics=detail,
                                    first20_visible_potential=(
                                        count < 20 if name == 'deepred'
                                        else False if name == 'tantra' else None),
                                    attempted=False, scored=False))
            results[name] = dict(schema='ciciomt2024-native-source-survey-v1',
                                 method=name, policy='RUN_ATOMIC_FAIL_CLOSED',
                                 status='SOURCE_ONLY_SURVEY_COMPLETED',
                                 registered_nonbenign_test_population=population,
                                 selected_count=len(records),
                                 supported_count=sum(r['preflight'] == 'SUPPORTED' for r in records),
                                 attempted=0, scored=0, attack_asr=None,
                                 rows=records)
        return results[methods[0]] if len(methods) == 1 else dict(
            schema='ciciomt2024-native-multi-source-survey-v1',
            methods=results, selected_rows=list(rows),
            policy='RUN_ATOMIC_FAIL_CLOSED', attack_asr=None)
    finally:
        dataset.close()
