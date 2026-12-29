"""Distinct RF empirical augmentation modes and their required inner objectives.

The historic ``empirical_at`` mode remains loadable; new variants use separate
mode names so all registered model paths and report labels stay unambiguous.
"""

RF_EMPIRICAL_GENERATORS = {
    "rf_empirical_pgd_ce": "pgd",
    "rf_empirical_trades_kl": "trades",
}
EMPIRICAL_MODES = frozenset(("empirical_at", *RF_EMPIRICAL_GENERATORS))


def reported_attack_name(config, action: str) -> str:
    """Use the registered RF training variant, not the unrelated top-level attack."""
    if action == 'train_nids':
        mode = str(config.get('model', {}).get('training', {}).get('defense_mode', 'none'))
        if mode in RF_EMPIRICAL_GENERATORS:
            return mode
    return str(config.get('attack', {}).get('name', 'none'))
