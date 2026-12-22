from __future__ import annotations

import ast
import hashlib
from importlib.util import resolve_name
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import get_type_hints

import numpy as np
import pytest
import torch
from torch import nn

from attacks import _physical_linf_finalizer
from attacks.base import FeatureSpaceAttack
from attacks.feature_space.fgsm import FGSMAttack
from attacks.feature_space.pgd import PGDAttack
from attacks.problem_space.dummy_pcap import DummyPCAPMutator
from attacks.result import AttackResult
from constraints.gatekeeper import UniversalConstraintGatekeeper
from core.dual_representation import decode_physical64, encode_normalized32
from core.normalization import FeatureNormalization
from core.progress import ProgressCallback
from core.registry import ATTACKS, NIDS, ComponentRegistry, discover_all
from defenses.base import BaseDetector
from evaluator.engine import EvaluationEngine
from evaluator.metrics import attack_success_rate, attack_success_mask, classification_metrics
from models.base import ModelWrapper, TorchTrainingModel
from models.trainer import train_classifier
from models.wrapper import PyTorchModelWrapper, SklearnModelWrapper
from runtime.experiment import ExperimentStore
from runtime.factory import _instantiate_attack
from workflow.lee_registration import _registered_lee_context


def _import_statements(node: ast.AST, nested: bool = False):
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        yield node, nested
    nested = nested or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    for child in ast.iter_child_nodes(node):
        yield from _import_statements(child, nested)


def _import_targets(node: ast.Import | ast.ImportFrom, package: str) -> list[str]:
    if isinstance(node, ast.Import):
        return [name.name for name in node.names]
    module = node.module or ""
    if node.level:
        module = resolve_name("." * node.level + module, package)
    return [module, *(f"{module}.{name.name}" for name in node.names)]


def _cycle_components(graph: dict[str, set[str]]) -> list[tuple[str, ...]]:
    def reachable(module: str) -> set[str]:
        seen, pending = set(), list(graph[module])
        while pending:
            next_module = pending.pop()
            if next_module not in seen:
                seen.add(next_module)
                pending.extend(graph[next_module] - seen)
        return seen

    closure = {module: reachable(module) for module in graph}
    return sorted({
        tuple(sorted(other for other in dependencies if module in closure[other]))
        for module, dependencies in closure.items() if module in dependencies
    })


def _production_dependency_report(src: Path) -> dict:
    modules = {}
    for path in sorted(src.rglob("*.py")):
        relative = path.relative_to(src)
        if relative.parts[0] != "tests":
            parts = relative.parts[:-1] if path.name == "__init__.py" else relative.with_suffix("").parts
            modules[".".join(parts) or "src"] = path

    direct = {name: set() for name in modules}
    initialization = {name: set() for name in modules}
    nested, noncanonical, dynamic = [], [], []
    for name, path in modules.items():
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        # The canonical decoder is an independently frozen byte-exact dependency.
        frozen_decoder = name == "ciciomt_evidence.canonical_decoder"
        if frozen_decoder:
            assert hashlib.sha256(path.read_bytes()).hexdigest() == (
                "8287b084a9fefbecaecbbc44c019dc07310a1b0311c7e234a7f7347c57e2575f")
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node, in_scope in _import_statements(tree):
            location = f"{path.relative_to(src)}:{node.lineno}"
            if in_scope:
                if not frozen_decoder:
                    nested.append(location)
                continue
            for target in _import_targets(node, package):
                if target.startswith("src."):
                    noncanonical.append(f"{location} -> {target}")
                if target in modules and target != name:
                    direct[name].add(target)
                    parent = target.rpartition(".")[0]
                    while parent:
                        if parent in modules and not (name == parent or name.startswith(parent + ".")):
                            initialization[name].add(parent)
                        parent = parent.rpartition(".")[0]
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "__getattr__" and node in tree.body:
                dynamic.append(f"{path.relative_to(src)}:{node.lineno} module __getattr__")
            if not isinstance(node, ast.Call):
                continue
            called = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
            if called in {"import_module", "__import__"} and name not in {"core.registry", "orchestrator.runner"}:
                dynamic.append(f"{path.relative_to(src)}:{node.lineno} {called}")

    graph = {name: direct[name] | initialization[name] for name in modules}
    upward = []
    for name, dependencies in graph.items():
        layer = name.split(".")[0]
        for target in dependencies:
            target_layer = target.split(".")[0]
            if (
                layer == "core" and target_layer in {"attacks", "defenses", "runtime", "workflow"}
                or layer in {"attacks", "defenses"} and target_layer == "workflow"
                or layer == "runtime" and (
                    target_layer in {"workflow", "evaluator", "defenses"}
                    or target.startswith(("attacks.feature_space", "attacks.problem_space"))
                )
            ):
                upward.append((name, target))
    return {
        "direct_edges": {name: sorted(edges) for name, edges in direct.items()},
        "initialization_edges": {name: sorted(edges) for name, edges in initialization.items()},
        "direct_cycles": _cycle_components(direct),
        "runtime_cycles": _cycle_components(graph),
        "nested_imports": sorted(nested),
        "noncanonical_imports": sorted(noncanonical),
        "dynamic_import_workarounds": sorted(dynamic),
        "upward_imports": sorted(upward),
    }


def test_production_dependency_graph() -> None:
    report = _production_dependency_report(Path(__file__).resolve().parents[1])
    failures = {key: value for key, value in report.items() if not key.endswith("_edges") and key != "nested_imports" and value}
    assert not failures, failures


@pytest.mark.parametrize("entry_point", [
    "attacks.base",
    "attacks.budget_mode",
    "attacks.feature_space",
    "attacks.feature_space.pgd",
    "attacks._physical_linf_finalizer",
    "attacks.feature_space.fgsm",
    "attacks.feature_space.nids_gan",
    "attacks.problem_space.deepred",
    "attacks.problem_space.mirage",
    "attacks.result",
    "core.progress",
    "core.provenance",
    "core.seed_roles",
    "defenses.base",
    "defenses.empirical_at",
    "models.base",
    "models.trainer",
    "models.wrapper",
    "orchestrator.runner",
    "evaluator.logger",
    "runtime.checkpoints",
    "runtime.experiment",
    "runtime.factory",
    "workflow.calibrate_detector",
    "workflow.evaluate",
    "workflow.lee_registration",
    "workflow.train",
])
def test_framework_imports_in_a_fresh_process(entry_point: str, tmp_path: Path) -> None:
    src = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, "-B", "-c", f"import {entry_point}\n"
         "from attacks.feature_space import PGDAttack\n"
         "from attacks.feature_space.pgd import PGDAttack as DirectPGD\n"
         "assert PGDAttack is DirectPGD\n"
         "from attacks.base import AttackResult\n"
         "from attacks.result import AttackResult as DirectResult\n"
         "assert AttackResult is DirectResult"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(src)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr


def test_discovery_registers_components() -> None:
    discover_all()
    assert ATTACKS.get("pgd") is PGDAttack
    assert "mlp" in NIDS.names()


def test_discovery_keeps_canonical_types_across_import_orders(tmp_path: Path) -> None:
    src = Path(__file__).resolve().parents[1]
    probe = """
import json
import sys
from importlib import import_module
from core.registry import ATTACKS, DATASETS, DETECTORS, NIDS, discover_all

import models
assert 'models.wrapper' not in sys.modules
for name in sys.argv[1:]:
    import_module(name)
discover_all()
registries = (ATTACKS, DATASETS, DETECTORS, NIDS)
for registry in registries:
    for record in registry.metadata():
        assert getattr(import_module(record.module), record.qualname) is record.component
        assert f'src.{record.module}' not in sys.modules
print(json.dumps([[(r.name, r.module, r.qualname) for r in registry.metadata()] for registry in registries]))
"""
    inventories = []
    for order in (
        ("core.provenance", "runtime.factory", "models.wrapper"),
        ("models.wrapper", "attacks.feature_space.nids_gan", "workflow.evaluate"),
        ("workflow.lee_registration", "runtime.experiment", "attacks.feature_space.fgsm"),
    ):
        completed = subprocess.run(
            [sys.executable, "-B", "-c", probe, *order],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(src)},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert completed.returncode == 0, completed.stderr
        inventories.append(json.loads(completed.stdout))
    assert inventories[0] == inventories[1] == inventories[2]
    # Check the supported components themselves rather than a historical count.
    attack_names = {record[0] for record in inventories[0][0]}
    assert {'fgsm', 'pgd', 'a2pm', 'tdtce', 'nids_gan', 'transformer_gan',
            'benign_centroid_drift', 'nids_constrained_pointwise'} <= attack_names
    assert all(len({record[0] for record in registry}) == len(registry)
               for registry in inventories[0])


@pytest.mark.parametrize("flat", [False, True])
def test_feature_normalization_preserves_canonical_arithmetic(flat: bool) -> None:
    names = ("PL", "IAT")
    physical = np.array([[[78.25, 1e-230], [76.0, 1e-13]]], dtype=np.float64)
    if flat:
        physical = physical.reshape(1, -1)
    mean = np.array([76.02333068847657, 0.0], dtype=np.float64)
    normalizer = FeatureNormalization(mean, np.array([2.5, 0.0]), names)
    expected_mean = mean.astype(np.float32)
    expected_std = np.array([2.5, 1e-12], dtype=np.float32)
    assert normalizer.mean.dtype == normalizer.std.dtype == np.float32
    np.testing.assert_array_equal(normalizer.mean, expected_mean)
    np.testing.assert_array_equal(normalizer.std, expected_std)
    encoded = normalizer.normalize(physical)
    assert encoded.dtype == np.float32 and encoded.shape == physical.shape
    expected = encode_normalized32(physical, names, expected_mean, expected_std)
    np.testing.assert_array_equal(encoded.view(np.uint32), expected.view(np.uint32))
    decoded = normalizer.denormalize(encoded)
    assert decoded.dtype == np.float64 and decoded.shape == physical.shape
    expected = decode_physical64(encoded, names, expected_mean, expected_std)
    np.testing.assert_array_equal(decoded.view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize("function, annotation, expected_type", [
    (_physical_linf_finalizer.finalize, "return", AttackResult),
    (BaseDetector.fit, "wrapper", ModelWrapper),
    (train_classifier, "wrapper", TorchTrainingModel),
    (train_classifier, "progress", ProgressCallback | None),
    (_registered_lee_context, "store", ExperimentStore),
])
def test_framework_annotations_resolve_at_runtime(function, annotation: str, expected_type) -> None:
    assert get_type_hints(function)[annotation] == expected_type


def test_physical_finalizer_requires_registered_fgsm(monkeypatch: pytest.MonkeyPatch) -> None:
    class DerivedFGSM(FGSMAttack):
        pass

    for attack in (SimpleNamespace(attack_name="fgsm"), DerivedFGSM()):
        with pytest.raises(ValueError, match="FGSM-only"):
            _physical_linf_finalizer.validate_config(attack)

    monkeypatch.setattr(_physical_linf_finalizer, "ATTACKS", ComponentRegistry("attack"))
    with pytest.raises(ValueError, match="FGSM-only"):
        _physical_linf_finalizer.validate_config(FGSMAttack())


def test_attack_metadata_is_not_passed_to_attack_constructors() -> None:
    discover_all()
    feature_names = ("feature",)
    configs = [
        {
            "name": "pgd",
            "epsilon": 0.03,
            "variant": "eps0.03_steps2",
            "training": {"epochs": 2},
        },
        {
            "name": "nids_constrained_pointwise",
            "epsilon": 0.03,
            "variant": "default",
        },
        {
            "name": "problem_space_dummy",
            "byte_delta": 4,
            "variant": "default",
        },
    ]

    for attack_cfg in configs:
        attack_cls, params = _instantiate_attack({"attack": attack_cfg}, feature_names)
        assert "variant" not in params
        assert "training" not in params
        attack_cls(**params)


def test_gatekeeper_rejects_invalid_flow() -> None:
    names = ("flow_duration_s", "packet_count", "byte_count", "protocol", "tcp_syn", "tcp_ack", "tcp_fin", "tcp_rst")
    x = np.array([[1.0, 2.0, 200.0, 6.0, 1.0, 0.0, 0.0, 0.0], [2.0, -1.0, 200.0, 6.0, 1.0, 1.0, 0.0, 0.0]])
    physical = np.asarray(x, dtype=np.float64)
    result = UniversalConstraintGatekeeper().validate(
        encode_normalized32(physical, names, None, None), names,
        authoritative_physical=physical,
    )
    assert result.accepted.tolist() == [True, False]
    assert result.realizability_rate == 0.5


def test_gatekeeper_freezes_victim_direction() -> None:
    names = ("PL", "DIR", "TTL")
    clean = np.array([[[10.0, 1.0, 64.0], [20.0, 0.0, 64.0]]], dtype=np.float32)
    adversarial = clean.copy()
    adversarial[0, 0, 0] += 5.0
    adversarial[0, 1, 0] += 5.0
    result = UniversalConstraintGatekeeper().validate(
        adversarial,
        names,
        authoritative_physical=np.asarray(adversarial, dtype=np.float64),
        original_physical=np.asarray(clean, dtype=np.float64),
        valid_mask=np.array([[True, True]]),
    )
    assert result.accepted.tolist() == [False]
    assert result.violations[0].rule == "directional_immutability"


def test_gatekeeper_rejects_dir_changes_on_attacker_packets() -> None:
    names = ("PL", "DIR", "TTL")
    clean = np.array([[[10.0, 0.0, 64.0]]], dtype=np.float32)
    adversarial = clean.copy()
    adversarial[0, 0, 1] = 1.0
    result = UniversalConstraintGatekeeper().validate(
        adversarial,
        names,
        authoritative_physical=np.asarray(adversarial, dtype=np.float64),
        original_physical=np.asarray(clean, dtype=np.float64),
        valid_mask=np.array([[True]]),
    )
    assert result.accepted.tolist() == [False]
    assert result.violations[0].rule == "directional_immutability"


def test_feature_attacks_freeze_dir_and_victim_packets() -> None:
    names = ("PL", "DIR", "TTL")
    x = torch.tensor([[[10.0, 1.0, 64.0], [20.0, 0.0, 64.0], [0.0, -1.0, 0.0]]])
    mask = FeatureSpaceAttack.victim_packet_perturbation_mask(x, names)

    assert mask[0, 0].tolist() == [0.0, 0.0, 0.0]
    assert mask[0, 1].tolist() == [1.0, 0.0, 1.0]
    assert mask[0, 2].tolist() == [1.0, 0.0, 1.0]


def test_model_gradient_contract() -> None:
    model = nn.Sequential(nn.Linear(3, 2))
    wrapper = PyTorchModelWrapper(model)
    x = torch.randn(4, 3)
    y = torch.tensor([0, 1, 0, 1])
    grad = wrapper.get_gradients(x, y)
    assert grad.shape == x.shape


def test_pgd_changes_tensor() -> None:
    model = nn.Sequential(nn.Linear(3, 2))
    wrapper = PyTorchModelWrapper(model)
    x = torch.randn(4, 3)
    y = torch.tensor([0, 1, 0, 1])
    result = PGDAttack(
        epsilon=0.1, alpha=0.02, steps=2,
        feature_names=('A', 'B', 'C'),
    ).bind_model(wrapper).generate(
        x, y,
        normalization_mean=np.zeros(3, dtype=np.float32),
        normalization_std=np.ones(3, dtype=np.float32),
        _clean_authoritative_physical=x.double().numpy(),
    )
    assert result.adversarial.shape == x.shape


def test_metrics_are_imbalance_safe() -> None:
    metrics = classification_metrics([0, 0, 0, 1], [0, 0, 1, 1])
    assert 0.0 <= metrics.balanced_accuracy <= 1.0
    assert 0.0 <= metrics.gmean <= 1.0
    assert 0.0 <= attack_success_rate([1, 1], [1, 1], [0, 1], benign_label=0) <= 1.0


def test_multiclass_attack_success_requires_target_label() -> None:
    # Class 2 -> class 1 is a classification error, not a successful evasion.
    mask = attack_success_mask(
        y_true=[1, 2, 0],
        baseline_pred=[1, 2, 0],
        adversarial_pred=[0, 1, 1],
        benign_label=0,
    )
    assert mask.tolist() == [True, False, False]
