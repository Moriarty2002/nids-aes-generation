"""Check action and seed artifact bindings before dispatching workers."""

from __future__ import annotations

from typing import Any, Mapping

from ciciomt_evidence.barrier import (require_action_release, require_problem_space_review,
                                     is_registered_native_evaluation)
from attacks.budget_mode import validate_configuration
from core.exceptions import ConfigurationError
from core.seed_roles import role_seed
from defenses.lee_contract import CALIBRATED_DETECTORS, RF_LEE, validate_config
from runtime.experiment import ExperimentStore

from .lee_registration import _registered_lee_context, load_registered_lee_detector


def preflight_action(store: ExperimentStore, config: Mapping[str, Any],
                     action: str, seeds: list[int]) -> None:
    """Validate all seed-to-artifact mappings before costly worker dispatch.

    This is an early failure check, not a replacement for the worker's full
    split, physical-source, model-state and generator-provenance validation.
    """
    dataset = config.get('dataset') or {}
    attack = config.get('attack') or {}
    registered_native = is_registered_native_evaluation(config, action)
    if not registered_native:
        require_action_release(dataset.get('name'), action,
                               (dataset.get('params') or {}).get('fields') or (),
                               attack_name=attack.get('name'))
    if action in {'evaluate_attack', 'train_attack', 'evaluate_distribution_stress'}:
        capability = validate_configuration(attack, action=action)
        if action == 'evaluate_attack' and not registered_native:
            require_problem_space_review(capability['budget_mode_effective'] ==
                                         'unsupported_problem_space_pending_authorization')
    model = config['model']
    surrogate = config.get('surrogate_model') or {}
    enabled_detector = bool((config.get('detector') or {}).get('enabled', False))
    lee = enabled_detector and config['detector'].get('name') in CALIBRATED_DETECTORS
    if lee:
        validate_config(config['detector'])
        if config['detector']['name'] == RF_LEE and model.get('name') != 'random_forest':
            raise ConfigurationError('RF tree detector requires the random_forest target')
    centroid = str(attack.get('name')) == 'benign_centroid_drift'
    access = str((config.get('evaluation') or {}).get('attack_access', 'transfer'))
    if action in {'train_attack', 'evaluate_attack'} and centroid:
        if access != 'model_independent' or (surrogate and surrogate.get('enabled', True)):
            raise ConfigurationError('Centroid drift requires model_independent access without a surrogate')
    for seed in seeds:
        if action == 'train_nids':
            path = store.model_path(model['name'],
                                    model.get('training', {}).get('defense_mode', 'none'), seed,
                                    role=model.get('artifact_role'))
            store.validate_template(model.get('checkpoint'), path, seed, role='model')
            store.preflight_new('model', path)
        elif action == 'evaluate_attack':
            target_seed = role_seed(config, 'target', seed)
            path = store.model_path(model['name'],
                                    model.get('training', {}).get('defense_mode', 'none'),
                                    target_seed, role=model.get('artifact_role'))
            store.validate_template(model.get('checkpoint'), path, target_seed, role='model')
            store.require('model', path, seed=target_seed)
            if enabled_detector:
                detector_seed = role_seed(config, 'detector', target_seed)
                if detector_seed != target_seed:
                    raise ConfigurationError('Detector seed must identify this frozen target')
                store.require('detector', store.detector_path(path), seed=target_seed)
                if lee:
                    load_registered_lee_detector(store, path, config, seed)
            # Registered native workers report missing generators as an atomic
            # HOLD, including diagnostic modes with no surrogate by design.
            if (not registered_native and
                    str((config.get('evaluation') or {}).get('attack_access', 'transfer')) == 'transfer'):
                if not surrogate or not surrogate.get('enabled', True):
                    raise ConfigurationError('Transfer evaluation requires an authorized independent surrogate')
                source_seed = role_seed(config, 'surrogate', seed)
                src_path = store.model_path(surrogate['name'], 'none', source_seed, role='surrogates')
                store.validate_template(surrogate.get('checkpoint'), src_path,
                                        source_seed, role='surrogate_model')
                store.require('model', src_path, seed=source_seed)
            if (not registered_native and str(attack.get('name')) in
                    {'amd_gan', 'transformer_gan', 'nids_gan', 'tdtce', 'a2pm',
                     'benign_centroid_drift', 'mirage', 'deepred'}):
                attack_seed = role_seed(config, 'attack', seed)
                generator = store.generator_path(attack['name'], attack.get('variant', 'default'), attack_seed)
                configured = attack.get('checkpoint', (attack.get('params') or {}).get('checkpoint'))
                store.validate_template(configured, generator, attack_seed, role='attack')
                store.require('generator', generator, seed=attack_seed, configuration=attack)
        elif action == 'evaluate_distribution_stress':
            if str(attack.get('name')) != 'amd_gan':
                raise ConfigurationError('AMD distribution stress cannot use a per-record attack profile')
            target_seed = role_seed(config, 'target', seed)
            path = store.model_path(model['name'], model.get('training', {}).get('defense_mode', 'none'), target_seed)
            store.validate_template(model.get('checkpoint'), path, target_seed, role='model')
            store.require('model', path, seed=target_seed)
            source_seed = role_seed(config, 'surrogate', seed)
            if not surrogate or not surrogate.get('enabled', True):
                raise ConfigurationError('Registered AMD study requires an independently trained surrogate')
            source_path = store.model_path(surrogate['name'], 'none', source_seed, role='surrogates')
            store.validate_template(surrogate.get('checkpoint'), source_path, source_seed, role='surrogate_model')
            store.require('model', source_path, seed=source_seed)
            attack_seed = role_seed(config, 'attack', seed)
            generator = store.generator_path('amd_gan', attack.get('variant', 'default'), attack_seed)
            store.validate_template(attack.get('checkpoint'), generator, attack_seed, role='attack')
            store.require('generator', generator, seed=attack_seed, configuration=attack)
        elif action == 'calibrate_detector':
            if not enabled_detector or (config['detector'].get('name') not in CALIBRATED_DETECTORS):
                raise ConfigurationError('Detector calibration requires the selected Lee multilayer profile')
            target_seed = role_seed(config, 'target', seed)
            if role_seed(config, 'detector', target_seed) != target_seed:
                raise ConfigurationError('Detector must use this exact frozen target seed')
            path = store.model_path(model['name'], model.get('training', {}).get('defense_mode', 'none'), target_seed)
            store.validate_template(model.get('checkpoint'), path, target_seed, role='model')
            store.require('model', path, seed=target_seed)
            source_seed = role_seed(config, 'surrogate', seed)
            if not surrogate or not surrogate.get('enabled', True):
                raise ConfigurationError('Lee validation attack requires independent registered surrogate')
            source_path = store.model_path(surrogate['name'], 'none', source_seed, role='surrogates')
            store.validate_template(surrogate.get('checkpoint'), source_path, source_seed, role='surrogate_model')
            store.require('model', source_path, seed=source_seed)
            if path == source_path:
                raise ConfigurationError('Lee calibration source cannot be its target checkpoint')
            _registered_lee_context(store, path, config, seed)
            store.preflight_new('detector', store.detector_path(path))
        elif action == 'train_attack':
            is_tantra = (str(dataset.get('name')) == 'ciciomt2024'
                         and str(attack.get('name')) == 'tantra')
            if centroid:
                store.require_prepared_split(role_seed(config, 'split', seed))
            elif is_tantra:
                if access != 'model_independent' or (surrogate and surrogate.get('enabled', True)):
                    raise ConfigurationError('TANTRA registered TRAIN requires model-independent access')
                source_seed = role_seed(config, 'target', seed)
                defense = model.get('training', {}).get('defense_mode', 'none')
                src_path = store.model_path(model['name'], defense, source_seed)
                store.validate_template(model.get('checkpoint'), src_path, source_seed, role='model')
            else:
                if not surrogate or not surrogate.get('enabled', True):
                    raise ConfigurationError('Offline training requires an independent authorized surrogate')
                if access != 'transfer':
                    raise ConfigurationError('Independent-surrogate generator requires transfer access')
                source_seed = role_seed(config, 'surrogate', seed)
                src_path = store.model_path(surrogate['name'], 'none', source_seed, role='surrogates')
                store.validate_template(surrogate.get('checkpoint'), src_path,
                                        source_seed, role='surrogate_model')
            if not centroid:
                store.require('model', src_path, seed=source_seed)
            generator = store.generator_path(attack['name'], attack.get('variant', 'default'), seed)
            configured = attack.get('checkpoint', (attack.get('params') or {}).get('checkpoint'))
            store.validate_template(configured, generator, seed, role='attack')
            store.preflight_new('generator', generator)
