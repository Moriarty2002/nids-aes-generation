"""Regression: registered native output cannot overwrite protected artifacts."""

import json

import pytest

from test_ciciomt2024_curated_source import dataset_for, miniature
from test_ciciomt2024_native_registered_workflow import _config, _stubs
from workflow import native_execution as native

pytestmark = pytest.mark.held_workstream


@pytest.mark.parametrize("flatten", (False, True))
def test_fresh_registered_execution_shell_is_allowed(miniature, monkeypatch, tmp_path, flatten):
    with dataset_for(miniature, flatten=flatten) as dataset:
        row = next(int(i) for i in dataset.partition_indices["test"]
                   if int(dataset._labels[i]) != 0 and i != 0)
        store_root = tmp_path / "registered-experiment"
        output = store_root / "executions" / "new-registered-run"
        output.mkdir(parents=True)
        (output / "config.yaml").write_text("action: evaluate_attack\n")
        (output / "resolved_config.json").write_text("{}\n")
        (output / "environment.json").write_text("{}\n")
        (output / "logs").mkdir()
        config = _config(miniature[0], output, rows=(row,))
        _stubs(monkeypatch, dataset, store_root)
        result = native.evaluate_registered_native_seed(config=config, seed=1)
        assert result["native_selected"] == 1
        assert result["native_scored"] == 1
        receipt = json.loads((output / "per_seed/native_outcomes_seed1.json").read_text())
        assert receipt["status"] == "DIAGNOSTIC_COMPLETED"


@pytest.mark.parametrize("suffix", ("checkpoints/not-permitted", "executions/previous-run"))
def test_existing_artifacts_cannot_be_overwritten(miniature, monkeypatch, tmp_path, suffix):
    with dataset_for(miniature) as dataset:
        row = next(int(i) for i in dataset.partition_indices["test"]
                   if int(dataset._labels[i]) != 0)
        store_root = tmp_path / "registered-experiment"
        output = store_root / suffix
        output.mkdir(parents=True)
        (output / "native_scratch").mkdir()
        config = _config(miniature[0], output, rows=(row,))
        _stubs(monkeypatch, dataset, store_root)
        with pytest.raises(ValueError, match="NATIVE_OUTPUT_(OVERLAPS_REGISTERED_STORAGE|EXISTS_NO_OVERWRITE)"):
            native.evaluate_registered_native_seed(config=config, seed=1)
        assert (output / "native_scratch").is_dir()
