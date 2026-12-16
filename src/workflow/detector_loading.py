"""Load a detector registered to the exact frozen target and TRAIN split.

Feature-space and independently verified native PCAP evaluation use the same
loader. An enabled detector may never silently disappear from native scoring.
"""

import logging
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from core.exceptions import ConfigurationError
from core.provenance import _file_sha256
from core.registry import DETECTORS, discover_modules
from defenses.lee_contract import validate_config
from workflow.calibrate_detector import _editable_mask
from workflow.lee_registration import load_registered_lee_detector


def load_registered_detector(*, cfg: Mapping[str, Any], store, target_wrapper,
                             target_ckpt: Path, target_meta: Mapping[str, Any],
                             target_digest: str, target_seed: int, detector_seed: int,
                             seed: int, target_norm, feature_names: tuple[str, ...],
                             logger: logging.Logger | None = None):
    """Return the qualified detector and its checkpoint evidence, or (None, None)."""
    if (cfg.get('detector') or {}).get('name') == 'mahalanobis_multilayer_val_calibrated':
        validate_config(cfg['detector'])
    # Detector identity and fitted parameters must match the target state.
    detector_cfg = dict(cfg.get("detector", {}) or {})
    detector = None
    detector_artifact = None
    if bool(detector_cfg.get("enabled", False)):
        discover_modules(('defenses',))
        if not callable(getattr(target_wrapper, "extract_features", None)):
            raise ConfigurationError(
                f"Target wrapper {type(target_wrapper).__name__} does not support detector feature extraction"
            )
        detector_name = str(detector_cfg.get("name", "mahalanobis"))
        detector_params = dict(detector_cfg.get("params", {}))
        detector_cls = DETECTORS.get(detector_name)
        detector = detector_cls(**detector_params)
        if detector_cfg.get('checkpoint'):
            raise ConfigurationError('Explicit external detector checkpoints are not supported in experiment_dir')
        detector_path = store.detector_path(target_ckpt)
        if detector_seed != target_seed:
            raise ConfigurationError('Detector must be bound to the selected target seed and model state')
        store.require('detector', detector_path, seed=detector_seed)
        if not detector_path.exists():
            raise ConfigurationError(
                f"Detector {detector_name!r} is enabled but its fitted state is missing: {detector_path}. "
                "Run train_nids with detector.enabled=true after training the classifier."
            )
        detector_payload = torch.load(detector_path, map_location="cpu", weights_only=False)
        if int(detector_payload.get('seed', -1)) != detector_seed:
            raise ConfigurationError('Detector artifact seed differs from selected detector seed')
        if (detector_payload.get("split_manifest_sha256") != target_meta["split_manifest_sha256"]
                or detector_payload.get("fit_split") != "train"
                or detector_payload.get("target_model_state_sha256") != target_digest):
            raise ConfigurationError(
                "Detector checkpoint does not match this exact frozen target state and clean training split; retrain detector"
            )
        saved_name = str(detector_payload.get("name", detector_name))
        if saved_name != detector_name:
            raise ConfigurationError(
                f"Configured detector {detector_name!r} does not match checkpoint detector {saved_name!r}"
            )
        # The registry proves checkpoint identity, but not that the requested
        # fit regime matches its fitted covariance. The stored state overrides
        # constructor settings, so reconcile fit-critical parameters first.
        if detector_name == "mahalanobis":
            state = detector_payload["state_dict"]
            fit_key = "covariance_ridge"
            saved_ridge = state.get(fit_key)
            declared_ridge = (detector_payload.get("params") or {}).get(fit_key, saved_ridge)
            if (saved_ridge is None or float(declared_ridge) != float(saved_ridge)
                    or float(saved_ridge) != detector.covariance_ridge):
                raise ConfigurationError(
                    "Detector covariance_ridge differs from the registered fitted detector; "
                    "evaluate using the fitted ridge or refit on authorized clean training data"
                )
            # Scoring batch size changes only bounded inference batching, not
            # fitted means/covariance. Apply the requested setting after load.
            scoring_batch_size = detector.score_batch_size
        if detector_name == 'mahalanobis_multilayer_val_calibrated':
            state = detector_payload['state_dict']
            if state.get('version') != 3:
                raise ConfigurationError('Incompatible Lee detector schema; v3 required; recalibrate in a fresh experiment')
            if (state.get('calibration_coef') is None
                    or detector_payload.get('validation_membership_sha256') != state.get('calibration_membership_sha256')
                    or state.get('covariance_ridge') != detector.covariance_ridge
                    or state.get('preprocessing_magnitude') != detector.preprocessing_magnitude):
                raise ConfigurationError('Lee detector calibration/fit parameters differ from registered state')
            scoring_batch_size = detector.score_batch_size
        if detector_name == 'mahalanobis_multilayer_val_calibrated':
            detector = load_registered_lee_detector(store, target_ckpt, cfg, seed)
        else:
            detector.load_state_dict(detector_payload["state_dict"])
        if detector_name == 'mahalanobis_multilayer_val_calibrated':
            detector.score_batch_size = scoring_batch_size
            if detector.preprocessing_magnitude:
                # Virtual defense-side Lee gradient scores use the same
                # directional/immutable/padded masks as authorized packet
                # edits. This callback is never exposed to attack generation.

                immutable_for_detector = tuple(cfg['dataset'].get('immutable_features', ('DIR','FLG')))
                detector.scoring_mask_builder = lambda data, valid, applicable=None: _editable_mask(
                    np.asarray(data), target_norm, feature_names, np.asarray(valid),
                    immutable_for_detector, applicable)
            fitted_params = {'covariance_ridge': detector.covariance_ridge,
                             'preprocessing_magnitude': detector.preprocessing_magnitude,
                             'layers': tuple(detector.layers_)}
            scoring_params = {'score_batch_size': detector.score_batch_size}
        elif detector_name == "mahalanobis":
            detector.score_batch_size = scoring_batch_size
            fitted_params = {"covariance_ridge": detector.covariance_ridge}
            scoring_params = {"score_batch_size": detector.score_batch_size}
        else:
            fitted_params = dict(detector_payload.get("params") or {})
            scoring_params = {}
        detector_artifact = {
            "name": detector_name,
            "checkpoint_sha256": _file_sha256(detector_path),
            "fit_split": "train",
            "fitted_params": fitted_params,
            "scoring_params": scoring_params,
            "target_model_state_sha256": target_digest,
        }
        if logger:
            logger.info("Loaded %s detector from %s; fitted=%s scoring=%s",
                        detector_name, detector_path, fitted_params, scoring_params)

    return detector, detector_artifact
