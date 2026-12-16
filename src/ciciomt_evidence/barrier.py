"""Keep genuinely postponed research actions separate from normal NIDS operation."""

from core.exceptions import ConfigurationError
from core.packet_schema import CICIOMT2024_FIELDS

_DEFERRED_ACTIONS = frozenset({'evaluate_distribution_stress'})
_DEFERRED_ATTACKS = frozenset({
    'amd_gan', 'transformer_gan',
    'deepred', 'mirage', 'tantra', 'problem_space_dummy',
})


_NATIVE_METHODS = frozenset({'deepred', 'mirage', 'tantra'})
_REGISTERED_NATIVE_MODES = frozenset({
    'registered_generator_diagnostic', 'registered_generator_operational',
    'udp_physical_diagnostic', 'tcp_physical_diagnostic',
})


def is_registered_native_evaluation(config, action):
    """Recognize the narrow registered PCAP route before legacy action gates.

    This is only dispatch permission. The native worker must still prove split,
    source, generator, physical semantics and independent canonical admission.
    """
    dataset = config.get('dataset') or {}
    attack = config.get('attack') or {}
    evaluation = config.get('evaluation') or {}
    return (action == 'evaluate_attack'
            and str(dataset.get('name')) == 'ciciomt2024'
            and str(attack.get('name')) in _NATIVE_METHODS
            and evaluation.get('native_mode') in _REGISTERED_NATIVE_MODES)


def require_action_release(dataset_name, action, feature_names=(), *, attack_name=None):
    """Admit normal offline training and feature-space evaluation.

    This is a research-workstream boundary, not a second dataset validator.
    Physical-source binding, split provenance and the independent final gate
    remain enforced by the ordinary workflows.
    """
    if action == 'preprocess':
        raise ConfigurationError(
            'REGISTERED_PHYSICAL_PREPROCESSING_HOLD: standalone extraction retired; '
            'use the registered SelectedFlow.canonical_window'
        )
    is_ciciomt = (str(dataset_name).strip().casefold() == 'ciciomt2024' or
                  set(CICIOMT2024_FIELDS) <= {
                      str(name).strip().upper() for name in feature_names
                  })
    if not is_ciciomt:
        return
    if action in _DEFERRED_ACTIONS:
        raise ConfigurationError(f'DEFERRED_WORKSTREAM: {action} is postponed for CICIoMT2024')
    if (action == 'train_attack'
            and str(attack_name or '').strip().lower() in {'deepred', 'mirage', 'tantra'}):
        # The ordinary trainer independently checks the registered classifier
        # and TRAIN membership before dispatching a native method.
        return
    if (action in {'evaluate_attack', 'train_attack'}
            and str(attack_name or '').strip().lower() in _DEFERRED_ATTACKS):
        raise ConfigurationError(
            f'DEFERRED_WORKSTREAM: {attack_name} is postponed for CICIoMT2024'
        )


def require_problem_space_review(problem_space: bool):
    if problem_space:
        raise ConfigurationError('PROBLEM_SPACE_HOLD: no maintained operational raw-capture adapter')
