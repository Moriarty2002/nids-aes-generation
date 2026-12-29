"""Read-only multi-seed artifact preparation using the existing ExperimentStore.

Planning is not training. The emitted stage configurations can be given to the
existing main.py actions only after explicit owner authorization. No artifact
is substituted, registered, overwritten or inferred from another seed.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from core.exceptions import ConfigurationError
from core.seed_roles import role_seed, validated_worker_seeds
from attacks.budget_mode import training_configuration, validate_configuration
from runtime.experiment import ExperimentStore

_GENERATORS = frozenset({
    'amd_gan', 'transformer_gan', 'nids_gan', 'tdtce', 'a2pm',
    'benign_centroid_drift', 'mirage', 'deepred', 'tantra',
})
_DEFERRED_GENERATORS = frozenset({'mirage', 'deepred', 'tantra'})
from defenses.lee_contract import CALIBRATED_DETECTORS, RF_LEE
from workflow.lee_registration import load_registered_lee_detector


def _sha_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def _check_artifact(store: ExperimentStore, kind: str, path: Path, seed: int,
                    *, template: str | None = None, check_template: bool = True,
                    configuration: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Use only the registry to distinguish a missing from an invalid checkpoint."""
    record: dict[str, Any] = {
        'kind': kind, 'seed': seed, 'path': str(path), 'status': 'MISSING',
        'registered_sha256': None, 'model_state_sha256': None,
        'split_seed': None, 'split_membership_sha256': None,
    }
    try:
        if check_template:
            store.validate_template(template, path, seed, role=kind)
        manifest = store.read()
        registered = store.record_key(kind, path) in manifest['artifacts']
        if kind == 'generator' and path.with_suffix(path.suffix + '.claim').exists():
            raise ConfigurationError('Generator checkpoint has an active/incomplete writer claim')
        if registered or path.exists():
            entry = store.require(kind, path, seed=seed, configuration=configuration)
            record.update(status='EXISTS_VERIFIED', registered_sha256=entry['sha256'],
                          model_state_sha256=entry.get('model_state_sha256'),
                          split_seed=entry.get('split_seed'),
                          split_membership_sha256=entry.get('split_membership_sha256'))
    except (ConfigurationError, ValueError, OSError, KeyError) as exc:
        record.update(status='INCOMPATIBLE', reason=str(exc))
    return record


def plan_seed_artifacts(store: ExperimentStore, config: Mapping[str, Any],
                        seeds: list[int], *,
                        surrogate_training_model: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Inventory all role-specific artifacts and emit exact, deduplicated stages.

    This is a conservative plan: registry verification cannot substitute for the
    worker's full dataset/source/normalization and candidate-validation preflight.
    """
    seeds = validated_worker_seeds(seeds)
    cfg = deepcopy(dict(config))
    dataset = cfg['dataset']['name']
    if store.read(dataset=str(dataset))['dataset'] != str(dataset):
        raise ConfigurationError('Planned dataset differs from experiment dataset')
    if Path(str(cfg.get('experiment_dir', ''))).expanduser().resolve() != store.root:
        raise ConfigurationError('Plan experiment_dir must select exactly the registered experiment')

    model = cfg['model']
    surrogate = cfg.get('surrogate_model') or {}
    attack = cfg['attack']
    detector = cfg.get('detector') or {}
    access = str((cfg.get('evaluation') or {}).get('attack_access', 'transfer'))
    need_surrogate = access == 'transfer'
    generator_needed = str(attack['name']) in _GENERATORS
    centroid = str(attack['name']) == 'benign_centroid_drift'
    validate_configuration(attack, action='evaluate_attack')
    detector_enabled = bool(detector.get('enabled', False))
    lee = detector_enabled and detector.get('name') in CALIBRATED_DETECTORS
    issues: list[str] = []
    if need_surrogate and (not surrogate or not surrogate.get('enabled', True)):
        issues.append('Transfer access requires an enabled independent surrogate')
    if need_surrogate and surrogate_training_model is None:
        issues.append('Surrogate training model configuration is required for exact training commands')
    if surrogate_training_model is not None and need_surrogate:
        training_model = dict(surrogate_training_model)
        for field in ('name', 'params', 'requires_flatten'):
            if field in surrogate and surrogate.get(field) != training_model.get(field):
                issues.append(f'Surrogate training model {field} differs from evaluation surrogate')
        if (training_model.get('training') or {}).get('defense_mode') != 'none':
            issues.append('Independent surrogate training must use defense_mode=none')
        if training_model.get('checkpoint') != surrogate.get('checkpoint'):
            issues.append('Surrogate training and evaluation checkpoint templates differ')
    if generator_needed and not need_surrogate and str(attack['name']) not in {'tantra', 'benign_centroid_drift'}:
        issues.append('Offline generator training requires transfer access and an independent surrogate')
    if access == 'model_independent' and surrogate and surrogate.get('enabled', True):
        issues.append('model_independent access cannot keep an enabled surrogate; disable it explicitly')
    if access == 'model_independent' and str(attack['name']) not in {'benign_centroid_drift', 'tantra'}:
        issues.append('This attack requires authorized surrogate access; model_independent evaluation is unsupported')
    if str(attack['name']) == 'tantra' and need_surrogate:
        issues.append('TANTRA is model-independent and must not use a surrogate')
    if centroid and need_surrogate:
        issues.append('Centroid drift is model-independent and must not use a surrogate')
    if access not in {'transfer', 'model_independent'}:
        issues.append(f'Artifact planner does not support attack_access={access!r}')
    role_map: list[dict[str, int]] = []
    artifacts: dict[str, dict[str, Any]] = {}
    keys_by_role: dict[str, set[str]] = {'target': set(), 'surrogate': set(),
                                        'generator': set(), 'detector': set()}

    def add(role: str, record: dict[str, Any]) -> None:
        key = f"{record['kind']}:{record['path']}"
        artifacts[key] = record
        keys_by_role[role].add(key)

    for worker in seeds:
        target_seed = role_seed(cfg, 'target', worker)
        surrogate_seed = role_seed(cfg, 'surrogate', worker)
        attack_seed = role_seed(cfg, 'attack', worker)
        detector_seed = role_seed(cfg, 'detector', target_seed)
        target_split = role_seed(cfg, 'split', target_seed)
        surrogate_split = role_seed(cfg, 'split', surrogate_seed)
        role_map.append({'worker': worker, 'worker_split': role_seed(cfg, 'split', worker),
                         'target': target_seed,
                         'surrogate': surrogate_seed if need_surrogate else -1,
                         'attack': attack_seed, 'detector': detector_seed if detector_enabled else -1,
                         'target_split': target_split,
                         'surrogate_split': surrogate_split if need_surrogate else -1})
        if role_seed(cfg, 'split', worker) != target_split:
            issues.append(f'Worker {worker}: dataset split does not match target split {target_split}')
        if need_surrogate and target_split != surrogate_split:
            issues.append(f'Worker {worker}: target split {target_split} and independent '
                          f'surrogate split {surrogate_split} differ; set seed_roles.split explicitly')
        if generator_needed and need_surrogate and role_seed(cfg, 'surrogate', attack_seed) != surrogate_seed:
            issues.append(f'Worker {worker}: generator seed {attack_seed} would train against a different surrogate seed')
        if centroid and role_seed(cfg, 'split', attack_seed) != role_seed(cfg, 'split', worker):
            issues.append(f'Worker {worker}: centroid generator TRAIN split differs from evaluation split')
        if detector_enabled and detector_seed != target_seed:
            issues.append(f'Worker {worker}: detector seed must equal frozen target seed')

        target_path = store.model_path(model['name'],
            (model.get('training') or {}).get('defense_mode', 'none'), target_seed,
            role=model.get('artifact_role'))
        add('target', _check_artifact(store, 'model', target_path, target_seed,
                                    template=model.get('checkpoint')))
        if need_surrogate and surrogate and surrogate.get('enabled', True):
            src_path = store.model_path(surrogate['name'], 'none', surrogate_seed,
                                        role='surrogates')
            add('surrogate', _check_artifact(store, 'model', src_path, surrogate_seed,
                                            template=surrogate.get('checkpoint')))
        if generator_needed:
            generator = store.generator_path(attack['name'], attack.get('variant', 'default'), attack_seed)
            template = attack.get('checkpoint', (attack.get('params') or {}).get('checkpoint'))
            add('generator', _check_artifact(store, 'generator', generator, attack_seed,
                                            template=template, configuration=attack))
        if detector_enabled:
            add('detector', _check_artifact(store, 'detector', store.detector_path(target_path),
                                            detector_seed, check_template=False))

    def records(role: str) -> list[dict[str, Any]]:
        return [artifacts[key] for key in sorted(keys_by_role[role])]

    # Verify a shared, actually registered TRAIN/VAL/TEST partition and independent
    # model states, before recommending evaluation of a complete pair.
    for mapping in role_map:
        target = next((r for r in records('target') if r['seed'] == mapping['target']), None)
        source = next((r for r in records('surrogate') if r['seed'] == mapping['surrogate']), None)
        if target and source and target['path'] == source['path']:
            issues.append(f"Worker {mapping['worker']}: target and surrogate share the same artifact path")
        if target and target['status'] == 'EXISTS_VERIFIED':
            if int(target['split_seed']) != mapping['target_split']:
                issues.append(f"Target seed {mapping['target']} has a different registered split seed")
        if source and source['status'] == 'EXISTS_VERIFIED':
            if int(source['split_seed']) != mapping['surrogate_split']:
                issues.append(f"Surrogate seed {mapping['surrogate']} has a different registered split seed")
        if (target and source and target['status'] == 'EXISTS_VERIFIED'
                and source['status'] == 'EXISTS_VERIFIED'):
            if target['split_membership_sha256'] != source['split_membership_sha256']:
                issues.append(f"Worker {mapping['worker']}: target/surrogate TRAIN/VAL/TEST membership differs")
            if (not target['model_state_sha256'] or not source['model_state_sha256']
                    or target['model_state_sha256'] == source['model_state_sha256']):
                issues.append(f"Worker {mapping['worker']}: surrogate state is missing or not independent")

    # A registered detector is usable only with the exact target state and its
    # declared training-time fit parameters, not merely a matching seed number.
    for detector_record in records('detector'):
        if detector_record['status'] != 'EXISTS_VERIFIED':
            continue
        matching = next((r for r in records('target') if
                         str(store.detector_path(Path(r['path']))) == detector_record['path']), None)
        if matching is None or matching['status'] != 'EXISTS_VERIFIED':
            issues.append(f"Detector seed {detector_record['seed']}: target is not verified")
            continue
        entry = store.require('detector', Path(detector_record['path']), seed=detector_record['seed'])
        if entry.get('target_model_state_sha256') != matching['model_state_sha256']:
            issues.append(f"Detector seed {detector_record['seed']}: target state binding differs")
        if detector.get('name') == RF_LEE:
            try:
                worker = next(row['worker'] for row in role_map
                              if row['target'] == matching['seed'])
                load_registered_lee_detector(store, Path(matching['path']), cfg, worker)
            except (ConfigurationError, ValueError, TypeError, OSError, KeyError) as exc:
                issues.append(f"RF detector registration differs: {exc}")
            continue
        provenance = json.loads((Path(matching['path']).parent / 'training_provenance.json').read_text())
        fitted = provenance.get('detector') or {}
        if fitted.get('name') != detector.get('name'):
            issues.append(f"Detector seed {detector_record['seed']}: fitted detector name differs")
        if (detector.get('name') == 'mahalanobis' and
                (fitted.get('params') or {}).get('covariance_ridge') !=
                (detector.get('params') or {}).get('covariance_ridge')):
            issues.append(f"Detector seed {detector_record['seed']}: fitted covariance ridge differs")

    for role in keys_by_role:
        for row in records(role):
            if row['status'] == 'INCOMPATIBLE':
                issues.append(f"{role} seed {row['seed']}: {row['reason']}")

    stages: list[dict[str, Any]] = []
    def add_stage(action: str, role: str, missing: list[dict[str, Any]],
                  *, training_model: Mapping[str, Any] | None = None,
                  training_attack: Mapping[str, Any] | None = None,
                  fit_detector: bool = False) -> None:
        if not missing:
            return
        stage_cfg = deepcopy(cfg)
        stage_cfg['action'] = action
        stage_cfg['seeds'] = sorted({row['seed'] for row in missing})
        stage_cfg['parallel_workers'] = 1  # bounded sequential publication
        if training_model is not None:
            stage_cfg['model'] = deepcopy(dict(training_model))
        if training_attack is not None:
            stage_cfg['attack'] = deepcopy(dict(training_attack))
        if role == 'surrogate':
            stage_cfg['detector'] = {'enabled': False, 'name': 'mahalanobis', 'checkpoint': None}
        if role == 'target' and not fit_detector:
            stage_cfg['detector'] = {'enabled': False, 'name': 'mahalanobis', 'checkpoint': None}
        stage_cfg['output_dir'] = None
        produces = [row['path'] for row in missing]
        if role == 'target' and fit_detector:
            produces.extend(str(store.detector_path(Path(row['path']))) for row in missing)
        stages.append({'stage': len(stages) + 1, 'action': action, 'role': role,
                       'seeds': stage_cfg['seeds'],
                       'produces': produces,
                       'configuration_sha256': _sha_json(stage_cfg),
                       'config': stage_cfg})

    if not issues:
        missing_target = [r for r in records('target') if r['status'] == 'MISSING']
        missing_surrogate = [r for r in records('surrogate') if r['status'] == 'MISSING']
        missing_generator = [r for r in records('generator') if r['status'] == 'MISSING']
        missing_detector = [r for r in records('detector') if r['status'] == 'MISSING']
        # Only a *new* transfer generator fit inherits the attack worker's split
        # role. Already verified generators retain their registered provenance.
        if missing_generator and need_surrogate:
            missing_seeds = {row['seed'] for row in missing_generator}
            for mapping in role_map:
                if mapping['attack'] in missing_seeds:
                    fit_split = role_seed(cfg, 'split', mapping['attack'])
                    if fit_split != mapping['surrogate_split']:
                        issues.append(f"Worker {mapping['worker']}: generator TRAIN split "
                                      f"{fit_split} differs from surrogate TRAIN split "
                                      f"{mapping['surrogate_split']}; set seed_roles.split explicitly")

        # Unbounded is evaluation-only. Only a native fit with the *same* existing
        # registry training identity may prepare a missing unbounded generator.
        training_attack = None
        if missing_generator and attack.get('budget_mode', 'native') == 'unbounded':
            native_attack = {**attack, 'budget_mode': 'native'}
            try:
                validate_configuration(native_attack, action='train_attack')
            except ValueError as exc:
                issues.append(f'Native generator fitting is unsupported: {exc}')
            else:
                if training_configuration(native_attack) != training_configuration(attack):
                    issues.append('Unbounded evaluation has no reusable native generator training '
                                  'identity; no train_attack stage can be emitted')
                else:
                    training_attack = native_attack
        if lee and missing_detector:
            issues.append('Calibrated detector requires explicit calibration: missing registered detector blocks the plan')
        if missing_detector and not missing_target:
            issues.append('Detector missing on an existing target; cannot refit it without '
                          'retraining the target in a fresh experiment version')
        if missing_detector and missing_target:
            allowed_paths = {str(store.detector_path(Path(row['path']))) for row in missing_target}
            if any(row['path'] not in allowed_paths for row in missing_detector):
                issues.append('Detector missing for an already trained target')
        if missing_generator and str(attack['name']) in _DEFERRED_GENERATORS:
            issues.append('Configured native generator belongs to a postponed workstream; '
                          'no automatic training command will be produced')
        if not issues:
            add_stage('train_nids', 'target', missing_target,
                      fit_detector=detector_enabled and not lee)
            add_stage('train_nids', 'surrogate', missing_surrogate,
                      training_model=surrogate_training_model)
            add_stage('train_attack', 'generator', missing_generator,
                      training_attack=training_attack)

    if issues:
        for artifact in artifacts.values():
            if artifact['status'] == 'MISSING':
                artifact['status'] = 'BLOCKED'
    return {
        'status': 'HOLD' if issues else ('REGISTERED_PREREQUISITES_VERIFIED' if not stages else 'PREPARATION_REQUIRED'),
        'experiment_dir': str(store.root), 'experiment_id': store.read()['experiment_id'],
        'dataset': str(dataset), 'evaluation_worker_seeds': seeds,
        'seed_roles': role_map, 'artifacts': list(artifacts.values()),
        'blockers': list(dict.fromkeys(issues)), 'stages': stages,
        'checks_scope': 'ExperimentStore registered bytes/split; worker preflight still authoritative',
        'evaluation_was_run': False, 'training_was_run': False,
    }
