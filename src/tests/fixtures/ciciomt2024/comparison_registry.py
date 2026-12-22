"""Disposable registered executions for semantic report-comparison tests."""

from pathlib import Path

from runtime.experiment import ExperimentStore


def comparison_directories(root, names):
    store = ExperimentStore(root, dataset='ciciomt2024', create=True)
    return tuple(store.root / 'executions' / name for name in names)


def commit_comparison_fixtures(*directories):
    """Publish the final fixture bytes through the real execution registry.

    Use only while constructing intentional synthetic report inputs. Tests for
    tampering retain the original registered commitment after changing bytes.
    """
    for directory in directories:
        directory = Path(directory)
        store = ExperimentStore(directory.parent.parent)
        name = directory.name
        config = directory / 'resolved_config.json'
        if not config.exists():
            config.write_text('{}', encoding='utf-8')
        seeds = sorted(int(path.stem.removeprefix('evaluate_seed_'))
                       for path in (directory / 'per_seed').glob('evaluate_seed_*.json'))
        if name not in store.read()['executions']:
            store.record_execution(name, action='evaluate_attack', seeds=seeds, output_dir=directory)
        store.finish_execution(name, success=True)
