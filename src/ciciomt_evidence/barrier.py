"""Non-configurable model-operation hold at ordinary evaluator entry points."""
from core.exceptions import ConfigurationError
from core.packet_schema import CICIOMT2024_FIELDS

REAL_ADMISSION = 'REAL_ADMISSION_HOLD'
CNN_SCORING = 'CNN_SCORING_NOT_AUTHORIZED'


def require_scoring_release(*, dataset_name=None, feature_names=()):
    """No production release mechanism exists for this evidence scope. Other schemas are unchanged.

    Dataset identity must be supplied by the workflow; the canonical signature
    also catches direct engine calls with the six fields (or extra fields).
    This is not an authentication or arbitrary-Python security boundary.
    """
    if (str(dataset_name).strip().casefold() == 'ciciomt2024' or
            set(CICIOMT2024_FIELDS) <= {str(n).strip().upper() for n in feature_names}):
        raise ConfigurationError(f'{REAL_ADMISSION}: {CNN_SCORING}; use model-free evidence review')


# Attack-generation training and detector calibration can themselves invoke a
# source model. Classifier fitting is also held in this model-free scope.
HELD_ACTIONS = frozenset(('evaluate_attack', 'evaluate_distribution_stress',
                          'calibrate_detector', 'train_attack', 'train_nids'))

def require_action_release(dataset_name, action, feature_names=()):
    if action == "preprocess":
        raise ConfigurationError("REGISTERED_PHYSICAL_PREPROCESSING_HOLD: standalone extraction retired; "
                                 "use SelectedFlow.canonical_window and independent model-free evidence review")
    if action in HELD_ACTIONS:
        require_scoring_release(dataset_name=dataset_name, feature_names=feature_names)


def require_problem_space_review(problem_space: bool):
    """Ordinary raw-capture evaluation has no maintained operational adapter."""
    if problem_space:
        raise ConfigurationError(f'{REAL_ADMISSION}: no maintained operational raw-capture adapter; '
                                 'use independent model-free evidence review')


def require_config_release(config):
    """Reject the registered name or explicitly declared canonical fields before artifacts."""
    dataset = config.get('dataset') or {}
    require_scoring_release(dataset_name=dataset.get('name'),
                            feature_names=(dataset.get('params') or {}).get('fields') or ())
