from __future__ import annotations

import gc
import hashlib
import json
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from ciciomt_evidence.barrier import require_action_release, require_problem_space_review
from attacks.base import BaseAttack, FeatureSpaceAttack, ProblemSpaceAttack
from attacks.budget_mode import attack_receipt, validate_configuration
from attacks.provenance import generator_artifact_provenance
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.exceptions import ConfigurationError
from core.progress import ProgressCallback
from core.provenance import (
    _digest_strings,
    _file_sha256,
    frozen_model_state_sha256,
    load_split_manifest,
    manifest_hash,
    source_revision_sha256,
    split_indices,
    validate_split_options,
)
from core.registry import ATTACKS, DETECTORS
from core.seed_roles import role_seed
from defenses.lee_contract import CALIBRATED_DETECTORS, validate_config
from defenses.rf_variants import RF_EMPIRICAL_GENERATORS
from evaluator.engine import EvaluationEngine, completed_feature_outcome_columns
from evaluator.pointwise_seed_cache import load_seed_cache, save_seed_index
from evaluator.logger import ExperimentReporter
from evaluator.metrics import (classification_metrics, classification_support,
                               normalized_perturbations, CLASSIFICATION_METRIC_POLICY_VERSION)
from models.base import ModelWrapper
from models.wrapper import PyTorchModelWrapper
from orchestrator.device import configure_process_device
from orchestrator.runner import seed_everything
from runtime.checkpoints import _load_checkpoint, _load_checkpoint_metadata, _normalization_from_checkpoint, _save_json
from runtime.experiment import ExperimentStore
from runtime.factory import _build_model, _cfg, _inject_dynamic_dataset_shape, _instantiate_attack, _instantiate_dataset

from .calibrate_detector import _editable_mask
from .detector_loading import load_registered_detector

def _bind_ciciomt_source_selection(dataset, indices, clean_physical, logger):
    """Bind the original selected rows before any model can be constructed."""
    if dataset.raw_traffic is None:
        reason = 'EVIDENCE_HOLD: registered source view unavailable'
        if logger is not None:
            logger.error('%s', reason)
        raise ConfigurationError(reason)
    try:
        return dataset.raw_traffic.select(indices).bind_reference(
            clean_physical, np.asarray(dataset.valid_mask)[indices],
            [dataset.sample_ids[int(i)] for i in indices],
        )
    except ValueError as exc:
        reason = f'EVIDENCE_HOLD: registered source binding failed: {exc}'
        if logger is not None:
            logger.error('%s', reason)
        raise ConfigurationError(reason) from exc


def evaluate_attack_seed(*, config: Mapping[str, Any], seed: int, gpu: str,
                         logger: logging.Logger | None = None,
                         progress: ProgressCallback | None = None) -> Mapping[str, float]:
    """Evaluate one attack seed against a frozen target-model checkpoint.

    The optional surrogate is used only to generate adversarial inputs; target
    inference, constraint checks, and reporting remain owned by the target
    evaluation path.
    """
    cfg = _cfg(config)
    # Native PCAP runs use the same registered target/evaluator machinery, but
    # enter through a source-bound route rather than the aligned feature editor.
    # The unrestricted legacy problem-space path remains blocked.
    if (str(cfg.get('dataset', {}).get('name')) == 'ciciomt2024'
            and cfg.get('evaluation', {}).get('native_mode') is not None):
        from .native_execution import evaluate_registered_native_seed
        return evaluate_registered_native_seed(config=cfg, seed=seed, gpu=gpu)
    require_action_release(cfg['dataset']['name'], 'evaluate_attack',
                           (cfg['dataset'].get('params') or {}).get('fields') or (),
                           attack_name=cfg['attack']['name'])
    validate_configuration(cfg.get('attack', {}), action='evaluate_attack')
    require_problem_space_review(issubclass(ATTACKS.get(cfg["attack"]["name"]), ProblemSpaceAttack))
    # Source revision remains recorded in evaluation provenance, but frozen
    # classifier reuse is checked by model/split/schema identities, not a
    # blanket equality test against the currently edited source tree.
    if (cfg.get('detector') or {}).get('name') in CALIBRATED_DETECTORS:
        validate_config(cfg['detector'])
    device_info = configure_process_device(gpu)
    attack_seed = role_seed(cfg, 'attack', seed)
    target_seed = role_seed(cfg, 'target', seed)
    surrogate_seed = role_seed(cfg, 'surrogate', seed)
    detector_seed = role_seed(cfg, 'detector', target_seed)
    seed_everything(attack_seed)
    _inject_dynamic_dataset_shape(cfg)
    if progress is not None:
        progress('load_dataset')
    dataset = _instantiate_dataset(cfg, seed)
    x_raw, y_np = dataset.raw_arrays()
    y_np = np.asarray(y_np, dtype=np.int64)
    # CICIoMT2024 fixes benign=0 in the encoded class mapping. A nonzero
    # override must fail before even clean frozen-target inference, rather
    # than silently change which class counts as benign evasion.
    evaluation_cfg = dict(cfg.get('evaluation', {}))
    if str(cfg['dataset']['name']) == 'ciciomt2024':
        mapping = dict(getattr(dataset, 'class_mapping', {}) or {})
        mapped_benign = mapping.get(getattr(dataset, 'benign_string', 'Benign'),
                                    mapping.get('0', 0))
        if int(mapped_benign) != 0 or int(evaluation_cfg.get('benign_label', 0)) != 0:
            raise ConfigurationError(
                'CICIoMT2024 benign class is encoded as label 0; '
                'evaluation.benign_label must be 0 before target scoring'
            )
    if progress is not None:
        progress('validate_split_checkpoint')
    # Every reported attack uses target-checkpoint test membership, never the
    # entire training corpus or a newly sampled subset of it.
    store = ExperimentStore(cfg.get('experiment_dir'), dataset=cfg['dataset']['name'])
    target_cfg = dict(cfg["model"])
    target_ckpt = store.model_path(
        target_cfg['name'], target_cfg.get('training', {}).get('defense_mode', 'none'), target_seed,
        role=target_cfg.get('artifact_role'),
    )
    store.validate_template(target_cfg.get('checkpoint'), target_ckpt, target_seed, role='model')
    store.require('model', target_ckpt, seed=target_seed)
    target_meta = _load_checkpoint_metadata(target_ckpt)
    configured_defense = str(target_cfg.get('training', {}).get('defense_mode', 'none'))
    recorded_defense = str(target_meta.get('defense_mode', 'none'))
    if (configured_defense in RF_EMPIRICAL_GENERATORS
            or recorded_defense in RF_EMPIRICAL_GENERATORS) and configured_defense != recorded_defense:
        raise ConfigurationError('RF empirical checkpoint and requested variant disagree')
    if target_meta.get('experiment_id') != store.read()['experiment_id']:
        raise ConfigurationError('Target checkpoint belongs to another experiment version')
    target_split_seed = int((target_meta.get('seed_roles') or {}).get('split', target_seed))
    # With a fixed target checkpoint, the split is defined by that checkpoint,
    # not regenerated from the attack replicate's RNG.
    if cfg.get('seed_roles', {}).get('split') is not None and (
            role_seed(cfg, 'split', seed) != target_split_seed):
        raise ConfigurationError('Configured split seed disagrees with frozen target manifest')
    manifest = load_split_manifest(
        target_ckpt.parent / "split_manifest.json", dataset, y_np, target_split_seed,
        expected_hash=target_meta.get("split_manifest_sha256"),
    )
    if target_meta.get("split_manifest_sha256") is None:
        raise ConfigurationError("Target checkpoint lacks mandatory split provenance; retrain")
    if target_meta.get("class_mapping", {}) != getattr(dataset, "class_mapping", {}):
        raise ConfigurationError("Target class-ID semantics differ from dataset; retrain checkpoint")
    if tuple(target_meta.get("input_shape", ())) != tuple(x_raw.shape[1:]):
        raise ConfigurationError("Target checkpoint topology differs from fixed dataset transform; retrain")
    if target_meta.get("dataset_identity") != manifest["identity"]:
        raise ConfigurationError("Target checkpoint lacks matching transformation identity; retrain")
    # A checkpoint-defined manifest is authoritative. Detect a configuration
    # that *claims* another split fraction instead of silently ignoring it.
    validate_split_options(manifest, cfg.get('data_split'))
    budget_profile = str(cfg.get('budget', {}).get('name', 'smoke'))
    if budget_profile not in {'smoke', 'research'}:
        raise ConfigurationError('Evaluation budget must be research or smoke')
    max_samples = evaluation_cfg.get("max_samples")
    if budget_profile == 'research':
        if max_samples is not None:
            raise ConfigurationError('Research evaluation must use the full held-out test partition: max_samples=null')
        if target_meta.get('training_budget_profile') != 'research':
            raise ConfigurationError('Research evaluation requires a research-trained target checkpoint; retrain')
    sample_indices = split_indices(manifest, dataset, "test")
    if max_samples is not None:
        max_samples = int(max_samples)
        if max_samples < 1:
            raise ConfigurationError("evaluation.max_samples must be >= 1 or null")
        if len(sample_indices) > max_samples:
            sample_indices = np.sort(np.random.default_rng(
                int(evaluation_cfg.get('sample_selection_seed', target_split_seed))
            ).choice(
                sample_indices, size=max_samples, replace=False
            ))
    # A single sample selection is shared by physical, normalized, label,
    # occupancy, and raw-traffic views; avoid normalizing discarded records.
    x_raw = x_raw[sample_indices]
    y_np = y_np[sample_indices]
    feature_names = tuple(dataset.feature_names)
    selected_source_view = None
    if str(cfg['dataset']['name']) == 'ciciomt2024':
        selected_source_view = _bind_ciciomt_source_selection(
            dataset, sample_indices, x_raw, logger)
    if logger:
        logger.info(
            "evaluate.start seed=%d device=%s dataset=%s samples=%d features=%d attack=%s "
            "target=%s max_samples=%s",
            seed, device_info.torch_device, cfg["dataset"]["name"], len(y_np),
            len(feature_names), cfg["attack"]["name"], cfg["model"]["name"], max_samples or "all",
        )
    
    # keep x_raw for floating drift checks, but the target model will receive a normalized copy
    clean_physical = x_raw
    # -------------------- target model --------------------
    if progress is not None:
        progress('load_target_checkpoint')
    strict_projection_stats = cfg['attack']['name'] == 'fgsm'
    if getattr(dataset, 'registration', None) is not None:
        dataset.registration.verify_checkpoint_binding(target_meta, 'flat' if dataset.flatten else 'sequence')
    target_norm = _normalization_from_checkpoint(target_meta, feature_names, role="target model",
        require_unfloored_positive_std=strict_projection_stats)
    x_target = target_norm.normalize(x_raw)
    # The target-normalized copy is now the evaluation input.
    # Drop the dataset plugin's canonical/raw cache before loading
    # the surrogate or starting the attack. Sequence datasets implement this
    # release hook; other dataset plugins may simply be garbage-collected here.
    release_raw_features = getattr(dataset, "release_raw_features", None)
    if callable(release_raw_features):
        release_raw_features()
    gc.collect()
    target_num_classes = int(target_meta["num_classes"])
    target_wrapper = _build_model(
        target_cfg,
        tuple(x_target.shape),
        device=device_info.torch_device,
        num_classes=target_num_classes,
        seed=target_seed,
    )
    _load_checkpoint(target_wrapper, target_ckpt, checkpoint_data=target_meta)
    target_digest = target_meta.get("model_state_sha256")
    if not isinstance(target_digest, str) or frozen_model_state_sha256(target_wrapper) != target_digest:
        raise ConfigurationError("Frozen target checkpoint lacks matching final-state fingerprint; retrain target")
    if logger:
        logger.info(
            "evaluate.target_loaded seed=%d model=%s family=%s checkpoint=%s input_shape=%s",
            seed, target_cfg["name"], type(target_wrapper).__name__, target_ckpt, tuple(x_target.shape[1:]),
        )

    # All evaluators use the same registered detector fit and target binding.
    detector, detector_artifact = load_registered_detector(
        cfg=cfg, store=store, target_wrapper=target_wrapper, target_ckpt=target_ckpt,
        target_meta=target_meta, target_digest=target_digest,
        target_seed=target_seed, detector_seed=detector_seed, seed=seed,
        target_norm=target_norm, feature_names=feature_names, logger=logger,
    )

    # -------------------- optional surrogate --------------------
    if progress is not None:
        progress('load_surrogate_and_attack')
    surrogate_wrapper: ModelWrapper | None = None
    attack_input: Any = x_target
    attack_norm = target_norm
    surrogate_meta: dict[str, Any] | None = None
    attack_input_is_target_normalized = False
    surrogate_cfg_raw = cfg.get("surrogate_model")
    surrogate_cfg = dict(surrogate_cfg_raw) if surrogate_cfg_raw else None
    surrogate_enabled = bool(surrogate_cfg.get("enabled", True)) if surrogate_cfg is not None else False
    if surrogate_cfg is not None and surrogate_enabled:
        surrogate_ckpt = store.model_path(surrogate_cfg['name'], 'none', surrogate_seed, role='surrogates')
        store.validate_template(surrogate_cfg.get('checkpoint'), surrogate_ckpt, surrogate_seed, role='surrogate_model')
        store.require('model', surrogate_ckpt, seed=surrogate_seed)
        if surrogate_ckpt.resolve() == target_ckpt.resolve():
            raise ConfigurationError('Surrogate and evaluation target resolve to the same checkpoint path')
        surrogate_meta = _load_checkpoint_metadata(surrogate_ckpt)
        if surrogate_meta.get('experiment_id') != store.read()['experiment_id']:
            raise ConfigurationError('Surrogate checkpoint belongs to another experiment version')
        if budget_profile == 'research' and surrogate_meta.get('training_budget_profile') != 'research':
            raise ConfigurationError('Research transfer evaluation requires a research-trained surrogate checkpoint')
        if (surrogate_meta.get('model_state_sha256') is None or
                surrogate_meta.get('model_state_sha256') == target_meta.get('model_state_sha256')):
            raise ConfigurationError('Authorized surrogate must be independently trained, not an exact copy of the target')
        if surrogate_meta.get("class_mapping", {}) != target_meta.get("class_mapping", {}):
            raise ConfigurationError("Transfer surrogate class-ID mapping differs from target")
        if int(surrogate_meta.get("num_classes", -1)) != int(target_meta["num_classes"]):
            raise ConfigurationError("Transfer surrogate class count differs from target")
        # Check the *same* held-out membership, not just matching seed integers.
        # A flattened surrogate has a different layout identity/hash but must
        # otherwise match source, physical policy, labels, and split IDs.
        surrogate_manifest_path = surrogate_ckpt.parent / "split_manifest.json"
        if not surrogate_manifest_path.is_file():
            raise ConfigurationError("Surrogate split manifest missing; retrain surrogate")
        surrogate_manifest = json.loads(surrogate_manifest_path.read_text(encoding="utf-8"))
        if manifest_hash(surrogate_manifest) != surrogate_meta.get("split_manifest_sha256"):
            raise ConfigurationError("Surrogate checkpoint/split provenance mismatch")
        for partition in ("train_ids", "validation_ids", "test_ids"):
            if surrogate_manifest.get(partition) != manifest.get(partition):
                raise ConfigurationError("Transfer surrogate training/test membership differs from target")
        # Compare a shallowly different tensor *layout* without mutating
        # the loaded signed manifest's nested transformation dictionaries.
        a = dict(surrogate_manifest.get("identity", {}))
        b = dict(manifest["identity"])
        for identity in (a, b):
            transform = identity.get("transformation")
            if isinstance(transform, dict):
                identity["transformation"] = {k: v for k, v in transform.items() if k != "flatten"}
        if a != b or surrogate_meta.get("dataset_identity") != surrogate_manifest.get("identity"):
            raise ConfigurationError("Transfer surrogate physical transformation/source differs from target")
        if getattr(dataset, 'registration', None) is not None:
            layout = 'flat' if surrogate_manifest['identity']['transformation']['flatten'] else 'sequence'
            dataset.registration.verify_checkpoint_binding(surrogate_meta, layout)
        surrogate_norm = _normalization_from_checkpoint(
            surrogate_meta,
            feature_names,
            role="surrogate model",
            require_unfloored_positive_std=strict_projection_stats,
        )
        # Surrogates may use an equivalent (T,F) layout for a flattened
        # target. A validated shape-only adapter runs in bounded batches.
        surrogate_input_shape = tuple(int(i) for i in surrogate_meta['input_shape'])
        if int(np.prod(surrogate_input_shape)) != int(np.prod(x_target.shape[1:])):
            raise ConfigurationError('Target/surrogate coordinate widths differ')
        # Convert target-normalized feature batches to surrogate normalization
        # inside EvaluationEngine rather than allocating x_surrogate for all N.
        surrogate_wrapper = _build_model(
            surrogate_cfg,
            (len(x_target), *surrogate_input_shape),
            device=device_info.torch_device,
            num_classes=int(surrogate_meta["num_classes"]),
            seed=seed,
        )
        _load_checkpoint(surrogate_wrapper, surrogate_ckpt, checkpoint_data=surrogate_meta)
        surrogate_digest = surrogate_meta.get("model_state_sha256")
        if not isinstance(surrogate_digest, str) or frozen_model_state_sha256(surrogate_wrapper) != surrogate_digest:
            raise ConfigurationError("Authorized surrogate checkpoint fingerprint mismatch; retrain surrogate")
        attack_input = x_target
        attack_norm = surrogate_norm
        attack_input_is_target_normalized = True
        if logger:
            logger.info(
                "evaluate.surrogate_loaded seed=%d model=%s checkpoint=%s normalization=on_demand",
                seed, surrogate_cfg["name"], surrogate_ckpt,
            )

    benign_label = int(evaluation_cfg.get("benign_label", 0))

    # The attack receives only the surrogate (if present), never the target model.
    # Every evaluation attack is explicitly directed toward the benign class.
    attack_cls, attack_params = _instantiate_attack(
        cfg,
        feature_names,
        target_label=benign_label,
    )
    attack: BaseAttack = attack_cls(**attack_params)
    access_mode = str(evaluation_cfg.get('attack_access', 'transfer')).lower()
    if access_mode not in {'transfer', 'model_independent'}:
        raise ConfigurationError(
            'Only transfer and model_independent generation are allowed by '
            'the target-isolation contract; target-model white-box access is prohibited'
        )
    if cfg['attack']['name'] == 'benign_centroid_drift' and access_mode != 'model_independent':
        raise ConfigurationError('Centroid drift requires model_independent access without a surrogate')
    if access_mode == 'transfer':
        if surrogate_wrapper is None:
            raise ConfigurationError('Transfer attack requires an explicitly configured surrogate_model')
        attack_model = surrogate_wrapper
    else:
        if surrogate_wrapper is not None:
            raise ConfigurationError('Model-independent attack must not bind a surrogate')
        if getattr(attack_cls, 'requires_gradients', False) or (issubclass(attack_cls, FeatureSpaceAttack) and getattr(attack_cls, 'query_based', False)):
            raise ConfigurationError('Query- and gradient-based attacks require an independently trained surrogate')
        attack_model = None
    # Offline generators must verify exact permitted training membership,
    # physical/source topology, classifier class schema (where applicable),
    # algorithm configuration and original training seed BEFORE generating.
    # Never pass the frozen target's model state to an attack. The surrogate's
    # checkpoint is already verified independently above.
    if str(cfg['attack']['name']) in {'amd_gan', 'transformer_gan', 'nids_gan', 'tdtce', 'a2pm', 'benign_centroid_drift', 'mirage', 'deepred'}:
        source_role = ('dataset' if cfg['attack']['name'] == 'benign_centroid_drift'
                       else 'surrogate_model' if surrogate_meta is not None else 'model')
        source_manifest = surrogate_manifest if surrogate_meta is not None else manifest
        source_digest = surrogate_digest if surrogate_meta is not None else ''
        source_checkpoint_digest = _file_sha256(surrogate_ckpt) if surrogate_meta is not None else None
        source_shape = tuple(
            int(x) for x in (
                surrogate_meta['input_shape'] if surrogate_meta is not None
                else target_meta['input_shape']
            )
        )
        expected_provenance = generator_artifact_provenance(
            manifest=source_manifest,
            source_state_sha256=source_digest,
            source_checkpoint_sha256=source_checkpoint_digest,
            source_role=source_role,
            attack_config=cfg['attack'],
            seed=attack_seed,
            input_shape=source_shape,
            feature_names=feature_names,
            class_mapping=target_meta['class_mapping'],
            access_mode=access_mode,
        )
        setattr(attack, 'expected_provenance', expected_provenance)
        generator_path = store.generator_path(str(cfg['attack']['name']), str(cfg['attack'].get('variant', 'default')), attack_seed)
        configured_generator = cfg['attack'].get('checkpoint', cfg['attack'].get('params', {}).get('checkpoint'))
        store.validate_template(configured_generator, generator_path, attack_seed, role='attack')
        store.require('generator', generator_path, seed=attack_seed, configuration=cfg['attack'])
    if getattr(attack_cls, "requires_gradients", False) and (
        attack_model is None or not attack_model.capabilities.differentiable
    ):
        raise ConfigurationError(
            f"Attack {attack_cls.__name__} requires input gradients, but the selected attack model "
            f"is {attack_model.capabilities.model_family!r}. Configure a differentiable PyTorch "
            "surrogate_model for attacks against a Random Forest target."
        )
    if surrogate_wrapper is not None and getattr(attack_cls, "requires_gradients", False) and not isinstance(surrogate_wrapper, PyTorchModelWrapper):
        raise ConfigurationError(
            "Gradient-based attacks require a PyTorch surrogate_model; the configured surrogate is not differentiable."
        )
    if logger:
        logger.info(
            "evaluate.attack_ready seed=%d attack=%s params=%s model=%s problem_space=%s",
            seed, attack_cls.__name__, {key: value for key, value in attack_params.items() if key != "feature_names"},
            type(attack_model).__name__, issubclass(attack_cls, ProblemSpaceAttack),
        )

    strict_constraints = bool(evaluation_cfg.get("strict_constraints", True))
    if not strict_constraints and logger is not None:
        logger.warning(
            "NON-STRICT DIAGNOSTIC: physically rejected adversarial candidates "
            "may be scored; this execution cannot certify SOTA feasibility."
        )
    strict_multiclass = bool(evaluation_cfg.get("strict_multiclass", True))
    class_names = tuple(
        str(name) for name in getattr(
            dataset, "classes", tuple(f"Class_{i}" for i in range(target_num_classes))
        )
    )
    gatekeeper = UniversalConstraintGatekeeper(
        strict=strict_constraints,
        normalization_mean=target_norm.mean,
        normalization_std=target_norm.std,
        padding_values={**getattr(dataset, "pad_values", {}), **(
            {str(getattr(dataset, "padding_indicator_name")): 1.0}
            if getattr(dataset, "include_padding_indicator", False) else {}
        )} if hasattr(dataset, "pad_values") else None,
        padding_indicator_name=(str(dataset.padding_indicator_name)
                                if getattr(dataset, "include_padding_indicator", False) else None),
    )
    engine = EvaluationEngine(
        target_wrapper,
        attack,
        gatekeeper,
        attack_model=attack_model,
        surrogate_input_shape=tuple(surrogate_meta["input_shape"]) if access_mode == "transfer" else None,
        attack_normalization=attack_norm,
        target_normalization=target_norm,
        class_labels=list(range(target_num_classes)),
        class_names=class_names,
        benign_label=benign_label,
        target_label=attack_params.get("target_label"),
        c_fp=float(evaluation_cfg.get("c_fp", 1.0)),
        c_fn=float(evaluation_cfg.get("c_fn", 1.0)),
        strict_constraints=strict_constraints,
        strict_multiclass=strict_multiclass,
        detector=detector,
        batch_size=int(evaluation_cfg.get("batch_size", 256)),
        max_samples=max_samples,
        logger=logger,
        preflight_receipt_path=(
            Path(cfg.get('output_dir', '../runs')) / 'per_seed' /
            f'feature_preflight_seed{seed}.json'
            if selected_source_view is not None else None
        ),
        preflight_context=(
            {'experiment_id': store.read()['experiment_id'],
             'execution_seed': int(seed), 'split_seed': int(target_split_seed)}
            if selected_source_view is not None else None
        ),
    )

    valid_mask = getattr(dataset, "valid_mask", None)
    if sample_indices is not None:
        if valid_mask is not None:
            valid_mask = np.asarray(valid_mask)[sample_indices]
    # Keep features and labels as NumPy arrays on the CPU.
    # EvaluationEngine will slice them, and the individual Attack strategies will move the slices to the GPU dynamically per-batch.
    y_attack = y_np
    declared_budget = (
        attack.final_budget_contract() if isinstance(attack, FeatureSpaceAttack) else None
    )
    # Optional same-session seed handoff: the provider keeps its own TRAIN
    # checkpoint and evaluation. Pointwise later consumes only its final physical
    # candidates and independent gate flags, never the provider's RF outcomes.
    export_seeds = bool(evaluation_cfg.get('export_pointwise_seeds', False))
    import_path = evaluation_cfg.get('pointwise_seed_cache')
    if export_seeds and import_path:
        raise ConfigurationError('A run cannot export and consume Pointwise seeds simultaneously')
    if (export_seeds and cfg['attack']['name'] not in {'a2pm', 'nids_gan'}
            or import_path and cfg['attack']['name'] != 'nids_constrained_pointwise'):
        raise ConfigurationError('Seed export needs A2PM/NIDS-GAN; seed import needs Pointwise')
    if (export_seeds or import_path) and (not strict_constraints or selected_source_view is None):
        raise ConfigurationError('Saved Pointwise seeds require strict registered CICIoMT admission')
    seed_identity = dict(
        experiment_id=store.read()['experiment_id'],
        split_sha256=manifest_hash(manifest),
        target_state_sha256=target_digest,
        surrogate_state_sha256=surrogate_digest,
        normalization_sha256=hashlib.sha256(
            np.ascontiguousarray(attack_norm.mean, dtype=np.float32).tobytes()
            + np.ascontiguousarray(attack_norm.std, dtype=np.float32).tobytes()
        ).hexdigest(),
    )
    selected_ids = [str(dataset.sample_ids[i]) for i in sample_indices]
    attack_kwargs = {'seed': int(attack_seed)}
    seed_cache = None
    if import_path:
        seed_cache = load_seed_cache(Path(import_path), clean=clean_physical,
            source_ids=selected_ids, labels=y_np, identity=seed_identity)
        candidates, seed_admitted, seed_queries, provider = seed_cache
        attack_kwargs.update(_pointwise_starting_candidates=candidates,
            _pointwise_seed_admitted=seed_admitted, _pointwise_seed_queries=seed_queries,
            _pointwise_seed_provider=provider)
    output_run = Path(cfg.get('output_dir', '../runs')) / 'per_seed'
    physical_staging = None
    physical_sink = None
    if export_seeds or import_path:
        output_run.mkdir(parents=True, exist_ok=True)
        physical_staging = Path(tempfile.mkdtemp(prefix='.pointwise_seed_stage_', dir=output_run))
        physical_sink = np.lib.format.open_memmap(
            physical_staging / 'candidates.npy', mode='w+', dtype=np.float64,
            shape=clean_physical.shape)
    if progress is not None:
        progress('evaluate_clean_and_attacked')
    output = engine.run(
        x_target,
        y_attack,
        feature_names=feature_names,
        attack_input=attack_input,
        attack_input_is_target_normalized=attack_input_is_target_normalized,
        clean_physical=clean_physical,
        authoritative_physical_output=physical_sink,
        valid_mask=valid_mask,
        source_view=selected_source_view,
        attack_kwargs=attack_kwargs,
        progress=progress,
    )

    if progress is not None:
        progress('serialize_evaluation_results')
    clean_metrics = classification_metrics(
        y_np,
        output.baseline_predictions,
        labels=np.arange(target_num_classes, dtype=np.int64),
    ).as_dict()
    metrics = dict(output.metrics)
    output_run = Path(cfg.get("output_dir", "../runs")) / "per_seed"
    output_run.mkdir(parents=True, exist_ok=True)
    # These fields are published only after the entire evaluator returned.
    # A held preflight never enters this report or acquires synthetic attempts.
    observed_outcomes = {}
    if selected_source_view is not None:
        if engine.last_preflight_ledger is None or output.physical_noop_mask is None:
            raise RuntimeError('Registered per-flow result lacks completed execution evidence')
        observed_outcomes = completed_feature_outcome_columns(
            engine.last_preflight_ledger,
            source_ids=tuple(str(dataset.sample_ids[i]) for i in sample_indices),
            accepted=output.accepted_mask,
            scored=output.scored_mask,
            physical_noop=output.physical_noop_mask,
            inference_queries=(np.asarray(output.attack_result.queries)
                               if output.attack_result.queries is not None else None),
            strict_constraints=strict_constraints,
        )
    np.savez_compressed(
        output_run / f"matched_outcomes_seed{seed}.npz",
        sample_ids=np.asarray(dataset.sample_ids, dtype=str)[sample_indices],
        true_labels=y_np,
        clean_predictions=output.baseline_predictions,
        adversarial_predictions_scored_only=output.adversarial_predictions,
        constraint_gated_defended_predictions=output.defended_predictions,
        accepted_mask=output.accepted_mask,
        scored_mask=output.scored_mask,
        group_ids=(np.asarray(dataset.group_ids, dtype=str)[sample_indices]
                   if getattr(dataset, "group_ids", None) is not None else np.asarray([], dtype=str)),
        # Per-record counts are a plugin-attributed subset of the independent
        # query ledger. -1 means no reliable per-record attribution exists.
        surrogate_inference_queries_per_sample=(
            np.asarray(output.attack_result.queries, dtype=np.int64)
            if output.attack_result.queries is not None else
            np.full(len(y_np), -1, dtype=np.int64)
        ),
        **({'seed_generation_queries_per_sample': seed_cache[2],
            'composite_inference_queries_per_sample': seed_cache[2] + np.asarray(
                output.attack_result.queries, dtype=np.int64)}
           if seed_cache is not None else {}),
        **{key: value for key, value in observed_outcomes.items()
           if key not in ('surrogate_inference_queries_per_sample',)},
        **({f'normalized_perturbation_{key}': value
            for key, value in output.normalized_perturbations.items()}
           if output.normalized_perturbations is not None else {}),
    )
    selected_ids = [str(dataset.sample_ids[i]) for i in sample_indices]
    # A SHA256 of the exact held-out ordered IDs is required for pairing.
    # Individual IDs are retained in the NPZ for per-record paired analyses.
    selected_test_ids_digest = _digest_strings(selected_ids)
    for key, value in clean_metrics.items():
        metrics[f"baseline_{key}"] = float(value)
    # A structured support record covers every population, including the
    # accepted subset when no candidate survived strict physical admission.
    # The metrics dictionary retains flat numeric support fields for aggregators.
    class_labels = tuple(range(target_num_classes))
    class_support = {
        'full_test_clean': classification_support(y_np, output.baseline_predictions, class_labels),
        'full_test_constraint_gated_defended': classification_support(
            y_np, output.defended_predictions, class_labels,
        ),
        'accepted_subset_clean': classification_support(
            y_np[output.accepted_mask], output.baseline_predictions[output.accepted_mask], class_labels,
        ),
        'accepted_subset_adversarial': classification_support(
            y_np[output.accepted_mask], output.adversarial_predictions[output.accepted_mask], class_labels,
        ),
    }
    metrics["attack_generated_sample_count"] = float(len(y_np))
    metrics["surrogate_used"] = float(surrogate_wrapper is not None)
    metrics["benchmark_protocol_version"] = 2.0
    metrics["test_partition_samples"] = float(len(manifest["test_ids"]))
    metrics["dataset_truncated_flows_total"] = float(getattr(dataset, "truncated_flow_count", 0))
    metrics["dataset_discarded_packet_positions_total"] = float(getattr(dataset, "discarded_packet_positions", 0))
    metrics["dataset_truncated_flows_rate"] = (
        metrics["dataset_truncated_flows_total"] / len(dataset) if len(dataset) else float("nan")
    )
    if output.detector_clean_scores is not None and output.detector_adversarial_scores is not None:
        detector_scores_dir = Path(cfg.get("output_dir", "../runs")) / "per_seed" / "detector_scores"
        detector_scores_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            detector_scores_dir / f"detector_scores_seed{seed}.npz",
            clean_scores=output.detector_clean_scores,
            adversarial_scores=output.detector_adversarial_scores,
            accepted_mask=output.accepted_mask,
            labels=y_np,
        )
    if surrogate_meta is not None:
        metrics["surrogate_num_classes"] = float(surrogate_meta["num_classes"])

    if ExperimentReporter is not None:
        reporter = ExperimentReporter(
            run_dir=Path(cfg.get("output_dir", "../runs")),
            class_names=class_names,
        )
        y_true_scored = y_np[output.scored_mask]
        y_pred_scored = output.adversarial_predictions[output.scored_mask]
        reporter.save_predictions(
            seed, y_true_scored, output.baseline_predictions[output.scored_mask], y_pred_scored
        )
        reporter.save_seed_report(seed, metrics, y_true_scored, y_pred_scored)
        reporter.generate_confusion_matrix(seed, y_true_scored, y_pred_scored)

    if logger:
        logger.info(
            "evaluate.report_saved seed=%d asr=%.2f%% realizability=%.2f%% "
            "scored=%d rejected=%d",
            seed, 100.0 * metrics.get("asr", 0.0),
            100.0 * metrics.get("realizability_rate", 0.0),
            int(metrics.get("scored_sample_count", 0.0)),
            int(metrics.get("rejected_sample_count", 0.0)),
        )

    result_dir = Path(cfg.get("output_dir", "../runs")) / "per_seed"
    _save_json(
        result_dir / f"evaluate_seed_{seed}.json",
        {
            "seed": int(seed),
            "target_model": target_cfg.get("name"),
            "surrogate_model": None if surrogate_cfg is None else surrogate_cfg.get("name"),
            "protocol": {
                "source_revision_sha256": source_revision_sha256(),
                "experiment_id": store.read()['experiment_id'],
                "attack_name": str(cfg['attack']['name']),
                "budget_contract": (attack_receipt(
                    attack, seed_provider=seed_cache[3] if seed_cache is not None else None)
                    if isinstance(attack, FeatureSpaceAttack)
                    else validate_configuration(cfg['attack'])),
                "budget_mode_requested": cfg['attack'].get('budget_mode', 'native'),
                "budget_mode_effective": validate_configuration(cfg['attack'])['budget_mode_effective'],
                "target_defense_mode": str(target_cfg.get('training', {}).get('defense_mode', 'none')),
                "target_architecture_params_sha256": hashlib.sha256(
                    json.dumps(target_meta['model_params'], sort_keys=True, default=str).encode('utf-8')
                ).hexdigest(),
                "seed_roles": {"split": int(manifest["seed"]), "target_model": int(target_seed), "surrogate": int(surrogate_seed) if surrogate_meta else None, "attack": int(attack_seed), "detector": int(detector_seed) if detector else None, "worker_replica": int(seed)},
                "budget_profile": budget_profile,
                "classification_metric_policy_version": CLASSIFICATION_METRIC_POLICY_VERSION,
                "split_policy_version": manifest.get('split_policy', {}).get('version'),
                "comparable_budget_id": evaluation_cfg.get("comparable_budget_id"),
                "threat_model_id": "mapping_v1_problem_space" if issubclass(attack_cls, ProblemSpaceAttack) else "feature_space",
                "class_mapping_sha256": hashlib.sha256(json.dumps(target_meta["class_mapping"],sort_keys=True).encode()).hexdigest(),
                "physical_transformation_sha256": hashlib.sha256(json.dumps(manifest["identity"].get("transformation"),sort_keys=True).encode()).hexdigest(),
                "target_checkpoint_sha256": _file_sha256(target_ckpt),
                "detector_artifact": detector_artifact,
                "surrogate_checkpoint_sha256": (
                    _file_sha256(surrogate_ckpt) if surrogate_meta is not None else None
                ),
                "manifest_sha256": manifest_hash(manifest),
                "selected_test_ids_sha256": selected_test_ids_digest,
                "attack_access": access_mode,
                "final_hard_budget": (
                    {"norm": declared_budget.norm,
                     "epsilon": declared_budget.epsilon,
                     "domain": declared_budget.domain,
                     "normalization_role": "authorized_surrogate_or_attack",
                     "normalization_sha256": hashlib.sha256(
                         np.ascontiguousarray(attack_norm.mean, dtype=np.float32).tobytes()
                         + np.ascontiguousarray(attack_norm.std, dtype=np.float32).tobytes()
                     ).hexdigest()}
                    if declared_budget is not None else None
                ),
                "final_budget_policy_version": "post_projection_hard_budget_v1",
                "padding_occupancy_policy_version": "canonical_prefix_v1",
                "query_accounting_policy_version": "observed_oracle_operations_v1",
                "strict_constraints": strict_constraints,
                "evaluation_status": (
                    "strict_feasible_benchmark" if strict_constraints
                    else "non_strict_diagnostic_not_sota_certified"
                ),
                "dataset_source_sha256": manifest["identity"]["source_sha256"],
                "target_label": int(benign_label),
                "sequence_policy": manifest["identity"].get("transformation", {}).get("sequence_policy") if manifest["identity"].get("transformation") else None,
            },
            "metrics": metrics,
            "class_support_by_population": class_support,
            "physical_finalizer": output.attack_result.metadata.get('physical_finalizer'),
            "budget_stage_diagnostics": output.attack_result.metadata.get('budget_stage_diagnostics'),
            **({'method_diagnostics': output.attack_result.metadata['method_diagnostics']}
               if 'method_diagnostics' in output.attack_result.metadata else {}),
            **({'normalized_perturbation_summary': output.attack_result.metadata['normalized_perturbation_summary']}
               if 'normalized_perturbation_summary' in output.attack_result.metadata else {}),
            **({'physical_projection': output.attack_result.metadata['physical_projection']}
               if 'physical_projection' in output.attack_result.metadata else {}),
        },
    )
    if physical_sink is not None:
        physical_sink.flush()
        del physical_sink
    if export_seeds:
        if output.attack_result.queries is None:
            raise ConfigurationError('Seed provider must attribute all generation inference records')
        destination = output_run / f'pointwise_seeds_{cfg["attack"]["name"]}_seed{seed}'
        if destination.exists():
            raise FileExistsError(f'Refusing to overwrite an existing Pointwise seed cache: {destination}')
        final_physical = np.load(physical_staging / 'candidates.npy', mmap_mode='r')
        save_seed_index(physical_staging, candidates=final_physical, clean=clean_physical,
            source_ids=selected_ids, labels=y_np, admitted=output.accepted_mask,
            queries=np.asarray(output.attack_result.queries, dtype=np.int64),
            method=str(cfg['attack']['name']), identity=seed_identity)
        physical_staging.rename(destination)
        metrics['pointwise_seed_cache_exported_records'] = float(len(y_np))
        if logger:
            logger.info('pointwise.saved_seeds path=%s', destination)
    elif seed_cache is not None:
        candidates, seed_admitted, seed_queries, provider = seed_cache
        refined = np.load(physical_staging / 'candidates.npy', mmap_mode='r')
        seed_distances = normalized_perturbations(
            candidates, clean_physical, feature_names, attack_norm.mean, attack_norm.std)
        refined_distances = normalized_perturbations(
            refined, clean_physical, feature_names, attack_norm.mean, attack_norm.std)
        original = clean_physical.reshape(len(y_np), -1)
        seed_l0 = np.count_nonzero(candidates.reshape(len(y_np), -1).view('u8') !=
                                   original.view('u8'), axis=1)
        refined_l0 = np.count_nonzero(refined.reshape(len(y_np), -1).view('u8') !=
                                      original.view('u8'), axis=1)
        # Exclude clean fallbacks and unchanged seeds from refinement credit.
        # These are descriptive paired outcomes, never attack-side selection.
        refined_changed = refined_l0 > 0
        seed_qualified = seed_admitted & (seed_l0 > 0)
        changed_from_seed = np.any(
            refined.reshape(len(y_np), -1).view('u8') !=
            candidates.reshape(len(y_np), -1).view('u8'), axis=1)
        actual_refinement = (seed_qualified & refined_changed & changed_from_seed &
                             output.accepted_mask & output.scored_mask)
        paired = output_run / f'pointwise_paired_seed{seed}.npz'
        if paired.exists():
            raise FileExistsError(f'Refusing to overwrite paired Pointwise receipt: {paired}')
        np.savez_compressed(paired, source_ids=np.asarray(selected_ids),
            provider=np.asarray(provider), seed_admitted=seed_admitted,
            refined_admitted=output.accepted_mask,
            seed_generation_queries=seed_queries,
            pointwise_queries=np.asarray(output.attack_result.queries, dtype=np.int64),
            composite_queries=seed_queries + np.asarray(output.attack_result.queries, dtype=np.int64),
            seed_physical_l0=seed_l0, refined_physical_l0=refined_l0,
            seed_qualified_physical=seed_qualified,
            refined_nontrivial=refined_changed,
            refinement_pair_qualified=actual_refinement,
            seed_normalized_l1=seed_distances['l1'], refined_normalized_l1=refined_distances['l1'],
            seed_normalized_l2=seed_distances['l2'], refined_normalized_l2=refined_distances['l2'],
            seed_normalized_linf=seed_distances['linf'], refined_normalized_linf=refined_distances['linf'],
            clean_predictions=output.baseline_predictions,
            refined_rf_predictions_scored_only=output.adversarial_predictions,
            refined_scored=output.scored_mask)
        metrics['pointwise_saved_seed_total_inference_records'] = float(seed_queries.sum())
        metrics['pointwise_composite_total_inference_records'] = float(
            seed_queries.sum() + np.asarray(output.attack_result.queries).sum())
        metrics['pointwise_paired_seed_l0_reduced_count'] = float(np.count_nonzero(
            (refined_l0 < seed_l0) & actual_refinement))
        metrics['pointwise_paired_nontrivial_refined_count'] = float(actual_refinement.sum())
        metrics['pointwise_paired_clean_fallback_count'] = float(np.count_nonzero(
            seed_qualified & ~refined_changed))
        if logger:
            logger.info('pointwise.paired_receipt path=%s', paired)
        shutil.rmtree(physical_staging)
    if export_seeds or seed_cache is not None:
        _save_json(output_run / f'pointwise_seed_stage_metrics_seed{seed}.json', {
            'stage': 'seed_provider' if export_seeds else 'pointwise_refinement',
            'method': str(cfg['attack']['name']),
            'source_ids_sha256': _digest_strings(selected_ids),
            'experiment_id': seed_identity['experiment_id'],
            'split_sha256': seed_identity['split_sha256'],
            'seed_generation_inference_records': (
                int(np.asarray(output.attack_result.queries).sum()) if export_seeds
                else int(seed_cache[2].sum())),
            'pointwise_generation_inference_records': (
                0 if export_seeds else int(np.asarray(output.attack_result.queries).sum())),
            'seed_admitted': int(output.accepted_mask.sum()) if export_seeds
                else int(seed_cache[1].sum()),
            'method_diagnostics': output.attack_result.metadata.get('method_diagnostics', {}),
            'metrics': {key: value for key, value in metrics.items()
                        if key.startswith('pointwise_')},
        })
    return metrics
