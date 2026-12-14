"""Focused, isolated-process tests of authoritative read-only mask conversions.

Each probe launches a new interpreter: PyTorch suppresses repeats of its NumPy
non-writable warning within one process, so multiple calls in a single pytest
process cannot reliably establish warning freedom.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import warnings

import pytest

CASES = (
    "range_clipping",
    "lattice_projection",
    "physical_restoration",
    "attack_editability_flat",
    "attack_editability_sequence",
    "sequence_forward",
    "sequence_prefix",
    "sequence_wrapper",
    "sequence_training_mask_expression",
    "tdtce_sample_occupancy",
    "finalizer_clean_authority",
    "negative_controls",
)


def _masks():
    import numpy as np
    names = ("PL", "IAT", "DIR", "WIN", "FLG", "TTL")
    b, t, f = 2, 20, 6
    original = np.zeros((b, t, f), dtype=np.float64)
    original[:, :, 0] = 100.0
    original[:, :, 1] = 20.0
    original[:, :, 3] = 1200.0
    original[:, :, 5] = 64.0
    original[0, 1, 2] = 1.0  # protected DIR=1 packet
    original[0, 2, 3] = -1.0  # real non-TCP WIN sentinel
    original[0, 2, 4] = -1.0  # real non-TCP FLG sentinel
    original[1, 0, 3] = 0.0   # legitimate TCP zero window
    original[1, 0, 4] = 0.0   # legitimate TCP zero flags
    valid = np.zeros((b, t), dtype=np.bool_)
    valid[0, :4] = True
    valid[1, :3] = True
    applicable = np.broadcast_to(valid[..., None], (b, t, f)).copy()
    applicable[0, 2, 3:5] = False  # real non-TCP traffic, not padding
    applicable[:, :, 2] = False   # DIR never editable
    applicable[0, 1, :] = True    # occupancy/applicability != DIR protection
    original[:, 4:, :] = -1.0
    original[1, 3:, :] = -1.0
    source_flags = valid.flags.writeable, applicable.flags.writeable
    valid.setflags(write=False)
    applicable.setflags(write=False)
    return names, original, valid, applicable, source_flags


def _numeric_list(x):
    import numpy as np
    import torch
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    a = np.asarray(x)
    return a.tolist()


def _run_case(case: str):
    import numpy as np
    import torch

    from attacks.base import FeatureSpaceAttack
    from attacks.result import AttackResult
    from models.architectures.masking import prefix_valid_mask
    from models.forward import forward_model
    from models.wrapper import PyTorchModelWrapper

    class FixtureAttack(FeatureSpaceAttack):
        attack_name = "deepfool"

        def generate(self, x, y, **kwargs):
            raise AssertionError("Not needed for mask conversion smoke")

    names, original, valid, applicable, _ = _masks()
    original_valid = valid.copy()
    original_applicable = applicable.copy()
    read_only_valid = not valid.flags.writeable
    read_only_applicable = not applicable.flags.writeable
    target = torch.device("cpu")
    attack = FixtureAttack(
        feature_names=names,
        immutable_features=("FLG",),
        physical_finalizer="lattice",
        clip_ranges={"IAT": (0.0, 1_000_000.0), "PL": (0.0, 1500.0),
                     "TTL": (0.0, 255.0), "WIN": (0.0, 65535.0)},
    )

    # Instrument the actual conversion boundaries, rather than assuming
    # warning absence proves there is no shared memory.
    observations = []
    old_tensor, old_as_tensor = torch.tensor, torch.as_tensor

    def monitored(name, call):
        def wrapper(value, *args, **kwargs):
            result = call(value, *args, **kwargs)
            if isinstance(value, np.ndarray) and not value.flags.writeable and value.dtype.kind in "bf":
                observed = bool(np.shares_memory(result.detach().cpu().numpy(), value))
                observations.append({"function": name, "shared_storage": observed,
                                     "shape": list(value.shape), "dtype": str(result.dtype),
                                     "device": str(result.device)})
            return result
        return wrapper

    torch.tensor = monitored("torch.tensor", old_tensor)
    torch.as_tensor = monitored("torch.as_tensor", old_as_tensor)
    result = None
    try:
        if case in ("range_clipping", "lattice_projection"):
            physical = torch.tensor(original.copy(), dtype=torch.float64, device=target)
            physical[0, 0, 0] = 1800.4
            physical[0, 0, 3] = 75000.9
            physical[0, 2, 3] = 99999.0   # non-TCP invalid editing; leave unchanged until restoration
            physical[0, 0, 5] = 300.4
            baseline = physical.clone()
            reference = original.copy()
            reference.setflags(write=False)
            if case == "range_clipping":
                out = attack._apply_range_clipping(
                    physical, names, clip_ranges=attack.clip_ranges,
                    source_applicable=applicable, clean_reference=reference)
                assert out is physical
                assert physical[0, 0, 0] == 1500.0
                assert physical[0, 0, 3] == 65535.0
                assert physical[0, 0, 5] == 255.0
                assert physical[0, 2, 3] == baseline[0, 2, 3]
            else:
                out = attack._apply_discrete_lattice_projection(
                    physical, names, source_applicable=applicable,
                    clean_reference=torch.tensor(original.copy()))
                assert out is physical
                assert physical[0, 0, 0] == 1800.0
                assert physical[0, 0, 3] == 75001.0
                assert physical[0, 0, 5] == 300.0
                assert physical[0, 2, 3] == baseline[0, 2, 3]
            result = _numeric_list(physical)
        elif case == "physical_restoration":
            physical = torch.tensor(original.copy(), dtype=torch.float64)
            physical[:, :, 0] += 13.0
            physical[:, :, 3] += 1.0
            physical[:, :, 4] += 1.0
            reference = original.copy()
            reference.setflags(write=False)
            out = attack._restore_protected_values(
                physical.reshape(2, 120), reference.reshape(2, 120),
                names, valid_mask=valid, source_applicable=applicable)
            assert out is physical.reshape(2, 120) or out.shape == (2, 120)
            observed = physical.reshape(2, 20, 6)
            assert torch.all(observed[0, 1] == torch.tensor(original[0, 1]))  # DIR=1
            assert torch.all(observed[0, 4:] == torch.tensor(original[0, 4:]))  # padding
            assert observed[0, 2, 3] == original[0, 2, 3]  # non-TCP nonapplicable
            assert observed[1, 0, 0] == original[1, 0, 0] + 13.0  # legitimate TCP
            assert torch.all(observed[..., 4] == torch.tensor(original[..., 4]))  # FLG immutable
            result = _numeric_list(out)
        elif case.startswith("attack_editability_"):
            flat = case.endswith("flat")
            physical = original.astype(np.float32, copy=True)
            x = torch.tensor(physical.reshape(2, 120) if flat else physical,
                             dtype=torch.float32, requires_grad=True)
            mean = np.zeros(6, dtype=np.float32)
            std = np.ones(6, dtype=np.float32)
            mean.setflags(write=False)
            std.setflags(write=False)
            m = attack.victim_packet_perturbation_mask(
                x, names, normalization_mean=mean,
                normalization_std=std, valid_mask=valid,
                source_applicable=applicable)
            assert m.shape == x.shape and m.dtype == x.dtype and m.device == x.device
            mm = m.reshape(2, 20, 6)
            assert mm[0, 2, 3] == 0 and mm[0, 2, 4] == 0  # non-TCP applicability
            assert mm[0, 1].sum() == 0  # protected DIR=1
            assert mm[1, 0, 3] == 1 and mm[1, 0, 4] == 1  # legitimate TCP WIN=0/FLG=0
            assert mm[0, 6:].sum() == 0 and mm[1, 3:].sum() == 0
            (x * m).sum().backward()
            assert torch.equal(x.grad, m)
            result = _numeric_list(m)
        elif case in ("sequence_forward", "sequence_prefix", "sequence_wrapper"):
            class SimpleSequence(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.weight = torch.nn.Parameter(torch.tensor(1.0))
                def forward(self, x, valid_mask):
                    assert valid_mask.dtype == torch.bool and valid_mask.device == x.device
                    return (x * valid_mask.unsqueeze(-1)).sum((1, 2)).unsqueeze(1) * self.weight
            m = SimpleSequence()
            x = torch.ones((2, 20, 6), requires_grad=True)
            if case == "sequence_forward":
                out = forward_model(m, x, valid_mask=valid)
                assert out.shape == (2, 1)
                out.sum().backward()
                assert torch.all(x.grad[0, :4] == 1) and torch.all(x.grad[0, 4:] == 0)
                result = _numeric_list(out)
            elif case == "sequence_prefix":
                mask, lengths = prefix_valid_mask(x, valid)
                assert mask.dtype == torch.bool and tuple(lengths.tolist()) == (4, 3)
                assert torch.equal(mask, torch.tensor(valid))
                result = _numeric_list(mask)
            else:
                wrapped = PyTorchModelWrapper(m, device="cpu")
                out = wrapped._forward(x, valid_mask=valid)
                out.sum().backward()
                assert torch.all(x.grad[0, 4:] == 0)
                result = _numeric_list(out)
        elif case == "sequence_training_mask_expression":
            # Execute only the real mask initialization expression extracted from
            # workflow/train.py; never start any training or dataset loading.
            from types import SimpleNamespace
            source_dir = Path(os.environ.get("CI_MASK_SOURCE_DIR",
                                             str(Path(__file__).resolve().parents[1])))
            source = (source_dir / "workflow" / "train.py").read_text()
            tree = ast.parse(source)
            expression = None
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == "packet_mask_for_model"
                    for target in node.targets):
                    expression = node.value
                    break
            assert expression is not None
            class DummyWrapper:
                _supports_valid_mask = True
            env = {"dataset": SimpleNamespace(valid_mask=valid),
                   "checked_packet_mask": None, "wrapper": DummyWrapper(),
                   "PyTorchModelWrapper": DummyWrapper, "torch": torch}
            output = eval(compile(ast.Expression(expression), "<packet_mask_for_model>", "eval"),env)
            assert torch.equal(output, torch.tensor(valid))
            result = _numeric_list(output)
        elif case == "tdtce_sample_occupancy":
            from attacks.feature_space.tdtce import _NormalizedArrayDataset
            ds = _NormalizedArrayDataset(
                features=original, labels=np.array([0, 1], dtype=np.int64),
                indices=np.array([0, 1], dtype=np.int64),
                mean=np.zeros(6, dtype=np.float32), std=np.ones(6, dtype=np.float32),
                valid_mask=valid, feature_names=names)
            _, _, mask = ds[0][:3]
            assert mask.dtype == torch.bool and torch.equal(mask, torch.tensor(valid[0]))
            result = _numeric_list(mask)
        elif case == "finalizer_clean_authority":
            class CopyAttack(FeatureSpaceAttack):
                attack_name = "deepfool"

                def generate(self, x, y, **kwargs):
                    return AttackResult(adversarial=x.clone(), feature_names=names)

            instance = CopyAttack(
                feature_names=names, immutable_features=("FLG",),
                physical_finalizer="lattice", clip_ranges=attack.clip_ranges)
            clean = original.copy()
            clean.setflags(write=False)
            x = torch.tensor(original.astype(np.float32), dtype=torch.float32)
            outcome = instance.generate(
                x, torch.tensor([0, 1], dtype=torch.long),
                normalization_mean=np.zeros(6, dtype=np.float32),
                normalization_std=np.ones(6, dtype=np.float32),
                valid_mask=valid, _source_applicable=applicable,
                _clean_authoritative_physical=clean,
            )
            assert outcome.authoritative_physical is not None
            assert torch.equal(outcome.authoritative_physical,
                               torch.tensor(original.copy(), dtype=torch.float64))
            result = _numeric_list(outcome.authoritative_physical)
        elif case == "negative_controls":
            x = torch.tensor(original.astype(np.float32))
            for broken in (np.ones((2, 20, 5), dtype=np.bool_),
                           np.ones((2, 20, 6), dtype=np.int32)):
                broken.setflags(write=False)
                try:
                    attack.victim_packet_perturbation_mask(x, names, valid_mask=valid,
                                                           source_applicable=broken)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Malformed applicability accepted")
            try:
                attack._restore_protected_values(
                    torch.tensor(original.copy()), torch.tensor(original.copy()),
                    names, valid_mask=np.ones((2, 19), dtype=bool), source_applicable=applicable)
            except ValueError:
                pass
            else:
                raise AssertionError("Malformed occupancy accepted")
            broken_prefix = valid.copy()
            broken_prefix[0, 2] = False
            broken_prefix[0, 3] = True
            broken_prefix.setflags(write=False)
            try:
                prefix_valid_mask(x, broken_prefix)
            except ValueError:
                pass
            else:
                raise AssertionError("Non-prefix occupancy accepted")
            result = "negative controls rejected invalid data"
        else:
            raise ValueError(f"Unknown test case {case}")
    finally:
        torch.tensor = old_tensor
        torch.as_tensor = old_as_tensor

    assert np.array_equal(valid, original_valid)
    assert np.array_equal(applicable, original_applicable)
    assert (not valid.flags.writeable) and (not applicable.flags.writeable)
    return {"case": case, "semantic": result, "read_only_source_preserved":
            read_only_valid and read_only_applicable,
            "observed_readonly_mask_conversions": observations}


def _probe(case):
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", UserWarning)
        data = _run_case(case)
    data["warnings"] = [str(x.message) for x in captured if
                        "NumPy array is not writable" in str(x.message)]
    data["unsafe_alias_count"] = sum(x["shared_storage"] for x in data["observed_readonly_mask_conversions"])
    return data


@pytest.mark.parametrize("case", CASES)
def test_authoritative_mask_path_in_fresh_process(case):
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--probe", case],
        capture_output=True, text=True, timeout=40,
    )
    assert completed.returncode == 0, f"{case}: {completed.stderr}\n{completed.stdout}"
    result = json.loads(completed.stdout)
    assert result["warnings"] == [], (case, result["warnings"])
    assert result["unsafe_alias_count"] == 0, (case, result["observed_readonly_mask_conversions"])
    assert result["read_only_source_preserved"]


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--probe":
        raise SystemExit("Usage: python test_...py --probe CASE")
    print(json.dumps(_probe(sys.argv[2]), sort_keys=True))
