from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, ClassVar, Sequence

import numpy as np
import torch

from constraints.budget import FinalAttackBudget
from core.dual_representation import decode_physical64, encode_normalized32, layout
from models.base import ModelWrapper

from ._linf_utils import project_box_delta
from ._physical_linf_finalizer import finalize, prepare, require_method_support
from .budget_mode import attack_receipt, capture_budget_stages, finalizer_receipt, validate_attack
from .result import AttackResult


class BaseAttack(ABC):
    """Strategy interface for threat-model-specific adversarial generation.

    Attacks report their own optimization outcome, but the evaluation engine
    remains responsible for final target-model success and constraint scoring.
    """

    attack_name: str
    query_based: bool = False
    requires_gradients: bool = False

    def __init__(self, model: ModelWrapper | None = None) -> None:
        self.model = model

    @abstractmethod
    def generate(self, x: Any, y: Any, **kwargs: Any) -> AttackResult:
        raise NotImplementedError

    def bind_model(self, model: ModelWrapper) -> "BaseAttack":
        self.model = model
        return self


@dataclass(kw_only=True)
class FeatureSpaceAttack(BaseAttack):
    """Base class for normalized feature-space attacks.

    ``physical_finalizer`` selects a *post-generation* transformation. It
    is deliberately separate from the attack objective and from the universal
    constraint gatekeeper: attacks optimize their continuous feature-space
    objective first, then this optional adapter snaps selected physical fields
    to integer lattice points before the result reaches evaluation.

    Finalization is installed as a small wrapper around concrete subclasses'
    ``generate`` methods. This centralizes immutable-field and padding
    restoration, followed by optional lattice projection, so newly registered
    feature-space attacks inherit the safety policy. Problem-space attacks do
    not inherit this class and are unaffected.
    """

    physical_finalizer: str = 'auto'
    budget_mode: str = 'native'
    clip_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    feature_names: tuple[str, ...] = ()
    immutable_features: tuple[str, ...] = ()
    operates_on_physical_features: ClassVar[bool] = False
    # Each optimizer with a hard epsilon must explicitly identify its norm;
    # CW, DeepFool and GANs without a hard mathematical budget are not assigned
    # a fictional epsilon envelope by the evaluator.
    hard_budget_norm: ClassVar[str | None] = None
    model: ModelWrapper | None = field(default=None, init=False, repr=False, compare=False)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Finalize feature-space attacks in an authoritative physical domain.

        Normalized attacks retain their existing float32 input/output contract.
        Opted-in physical generators receive and emit float64 measurements.

        Both paths converge on the same physical constraint projection followed
        by canonical float32 encoding. The gatekeeper remains independent.
        """
        super().__init_subclass__(**kwargs)

        implementation = cls.__dict__.get("generate")
        if implementation is None or getattr(implementation, "_physical_finalizer_wrapped", False):
            return

        @wraps(implementation)
        def _generate_with_physical_finalizer(
            self: "FeatureSpaceAttack",
            *args: Any,
            **call_kwargs: Any,
        ) -> AttackResult:
            # Engine supplies the unquantized physical baseline. Never forward
            # this internal argument to concrete PGD/gradient-attack methods.
            clean_authoritative = call_kwargs.pop("_clean_authoritative_physical", None)
            source_applicable = call_kwargs.get("_source_applicable")
            validate_attack(self)
            self._validate_optimizer_box(args[0] if args else call_kwargs.get('x'))
            policy = finalizer_receipt(self)
            context = None
            if getattr(self, 'attack_name', None) == 'fgsm' or policy['effective'] == 'hard_linf_budget_aware':
                original = args[0] if args else call_kwargs.get("x")
                context = prepare(self, original, clean_authoritative, call_kwargs)
                require_method_support(context)
            result = implementation(self, *args, **call_kwargs)

            if not isinstance(result, AttackResult) or result.adversarial is None:
                return result

            original = args[0] if args else call_kwargs.get("x")
            names = tuple(
                result.feature_names
                or self.feature_names
                or call_kwargs.get("feature_names", ())
            )

            mean = call_kwargs.get("normalization_mean")
            std = call_kwargs.get("normalization_std")

            if mean is None or std is None:
                raise ValueError("Dual-representation feature attacks require normalization statistics")
            if original is None:
                raise ValueError("Dual-representation feature attacks require a clean input")
            source = result.adversarial

            if not isinstance(source, (np.ndarray, torch.Tensor)):
                raise TypeError("Feature attack must return a NumPy array or PyTorch tensor")
            if self.budget_mode == 'unbounded':
                finite = torch.isfinite(source).all() if isinstance(source, torch.Tensor) else np.isfinite(source).all()
                if not bool(finite):
                    raise ValueError('Nonfinite unbounded attack proposal')

            physical_mode = bool(self.operates_on_physical_features)

            expected_dtype = (
                torch.float64
                if physical_mode and isinstance(source, torch.Tensor)
                else np.float64
                if physical_mode
                else torch.float32
                if isinstance(source, torch.Tensor)
                else np.float32
            )

            if source.dtype != expected_dtype:
                raise TypeError(
                    "Physical-space attacks must generate float64; "
                    "normalized-space attacks must generate float32"
                )

            if tuple(source.shape) != tuple(original.shape):
                raise ValueError("Attack and baseline shapes differ")

            if physical_mode and (
                not isinstance(original, (np.ndarray, torch.Tensor))
                or original.dtype != (
                    torch.float64
                    if isinstance(original, torch.Tensor)
                    else np.float64
                )
            ):
                raise TypeError("Physical feature attacks require float64 inputs")

            if clean_authoritative is None:
                raise ValueError(
                    "Authoritative clean physical baseline is required; "
                    "normalized float32 values cannot recover exact physical truth"
                )

            result.budget_stage_failures = capture_budget_stages(
                self, source, clean_authoritative, names, mean, std)
            result.metadata['physical_finalizer'] = policy
            if policy['effective'] == 'hard_linf_budget_aware':
                result = finalize(self, result, context)
                result.metadata['budget_contract'] = attack_receipt(
                    self, seed_provider=result.metadata.get('seed_provider'))
                return result

            if physical_mode and (
                not isinstance(clean_authoritative, (np.ndarray, torch.Tensor))
                or clean_authoritative.dtype != (
                    torch.float64
                    if isinstance(clean_authoritative, torch.Tensor)
                    else np.float64
                )
            ):
                raise TypeError("Physical feature attacks require a float64 clean baseline")

            if physical_mode:
                # The generator has already emitted authoritative physical
                # measurements. Never decode these values from normalized space.
                if isinstance(source, torch.Tensor):
                    physical = source.detach().contiguous()
                else:
                    physical = (
                        source
                        if source.flags.writeable and source.flags.c_contiguous
                        else np.array(
                            source,
                            dtype=np.float64,
                            copy=True,
                            order="C",
                        )
                    )
            else:
                # Preserve the original PGD like float32 contract.
                physical = decode_physical64(
                    source,
                    names,
                    mean,
                    std,
                )

            if isinstance(physical, torch.Tensor):
                clean_physical = (clean_authoritative.to(dtype=torch.float64, device=physical.device)
                                  if isinstance(clean_authoritative, torch.Tensor)
                                  else torch.tensor(clean_authoritative, dtype=torch.float64,
                                                    device=physical.device))
            else:
                clean_physical = np.asarray(
                    clean_authoritative,
                    dtype=np.float64,
                )

            if clean_physical.shape != physical.shape:
                raise ValueError("Clean authoritative physical shape differs from attack shape")

            result.metadata["clean_baseline_provenance"] = (
                "pre_normalization_physical"
            )
            
            # Never trust a generator's own bounds or discrete outputs as could suffer from float drifting.
            self._apply_range_clipping(
                physical,
                names,
                clip_ranges=self.clip_ranges,
                source_applicable=source_applicable,
                clean_reference=clean_physical,
            )

            self._apply_discrete_lattice_projection(
                physical,
                names,
                source_applicable=source_applicable,
                clean_reference=clean_physical,
            )

            if not physical_mode:
                # An unchanged float32 normalized coordinate does NOT recover its
                # pristine physical value on inverse normalization. Restore that
                # coordinate from authoritative float64 before canonical encoding.
                if isinstance(source, torch.Tensor):
                    pristine = torch.as_tensor(original, device=source.device, dtype=torch.float32)
                    unchanged = source.contiguous().view(torch.int32) == pristine.contiguous().view(torch.int32)
                    with torch.no_grad():
                        torch.where(unchanged, clean_physical, physical, out=physical)
                else:
                    generated = np.ascontiguousarray(source, dtype=np.float32)
                    pristine = np.ascontiguousarray(original, dtype=np.float32)
                    unchanged = generated.view(np.uint32) == pristine.view(np.uint32)
                    np.copyto(physical, clean_physical, where=unchanged)

            # Restore protected coordinates LAST, after every operation that
            # could otherwise alter protected original DIR=1 rows, immutable metadata, or padding.
            self._restore_protected_values(
                physical,
                clean_physical,
                names,
                valid_mask=call_kwargs.get("valid_mask"),
                source_applicable=source_applicable,
            )

            if context is not None:
                invalid = ~context.eligible
                if isinstance(physical, torch.Tensor):
                    invalid = torch.as_tensor(invalid, device=physical.device)
                physical[invalid] = clean_physical[invalid]

            # NIDSGAN retains its trained soft-L2 hinge. Its native evaluation
            # proposal must additionally satisfy the independent hard-L2
            # acceptance contract after this shared physical lattice/range step.
            if getattr(self, 'attack_name', None) == 'nids_gan' and self.budget_mode == 'native':
                result.metadata['nidsgan_native_l2_projection'] = self._project_native_l2(
                    physical, clean_physical, original, source, names,
                    normalization_mean=mean, normalization_std=std,
                    valid_mask=call_kwargs.get('valid_mask'),
                    source_applicable=source_applicable,
                )

            result.authoritative_physical = physical

            # Sole output conversion for the surrogate/model contract.
            result.adversarial = encode_normalized32(
                physical,
                names,
                mean,
                std,
            )

            result.metadata.update({
                "range_clipping_enabled": bool(self.clip_ranges),
                "range_clipping_applied": bool(self.clip_ranges),
                "lattice_projection_enabled": policy['effective'] == 'lattice',
                "lattice_projection_applied": bool(
                    policy['effective'] == 'lattice'
                    and {str(n).upper() for n in names}.intersection(
                        {"PL", "TTL", "WIN"}
                    )
                ),
                "dual_authoritative_representation": True,
                "source_domain": ("physical_float64" if physical_mode else "normalized_float32"),
                "budget_contract": attack_receipt(
                    self, seed_provider=result.metadata.get('seed_provider')),
            })

            return result

        setattr(_generate_with_physical_finalizer, "_physical_finalizer_wrapped", True)
        setattr(cls, "generate", _generate_with_physical_finalizer)

    def final_budget_contract(self) -> FinalAttackBudget | None:
        """Immutable declaration read by the *independent* admission oracle."""
        validate_attack(self)
        if self.budget_mode == 'unbounded':
            return None
        norm = self.hard_budget_norm
        if norm is None:
            if hasattr(self, "epsilon"):
                raise ValueError(
                    f"{type(self).__name__} has epsilon without a declared final hard-budget norm"
                )
            return None
        if not hasattr(self, "epsilon"):
            raise ValueError(f"{type(self).__name__} declares a norm but has no epsilon")
        return FinalAttackBudget(norm=norm, epsilon=float(self.epsilon))

    def _validate_optimizer_box(self, original: Any) -> None:
        """Malformed optional bounds must fail before a source/target forward."""
        if (getattr(self, 'attack_name', None) in {'fgsm', 'bim', 'pgd'}
                and (self.clip_min is not None or self.clip_max is not None)):
            value = torch.as_tensor(original, dtype=torch.float32)
            project_box_delta(value, torch.zeros_like(value), torch.zeros_like(value),
                clip_min=self.clip_min, clip_max=self.clip_max, feature_names=self.feature_names)

    def _restore_protected_values(
        self,
        x_adv: np.ndarray | torch.Tensor,
        x_orig: np.ndarray | torch.Tensor,
        feature_names: Sequence[str],
        *,
        valid_mask: np.ndarray | torch.Tensor | None = None,
        source_applicable: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray | torch.Tensor:
        """Restore immutable fields, protected original DIR=1 rows, and padding in place."""
        if x_adv.dtype != (torch.float64 if isinstance(x_adv, torch.Tensor) else np.float64):
            raise TypeError("Physical restoration requires float64 adversarial input")
        b, t, f = layout(x_adv, feature_names)
        if tuple(x_adv.shape) != tuple(x_orig.shape):
            raise ValueError("Clean and attack physical shapes must match")
        names = tuple(str(n).upper() for n in feature_names)
        applicable = None
        if source_applicable is not None:
            applicable = source_applicable.detach().cpu().numpy() if isinstance(source_applicable, torch.Tensor) else np.asarray(source_applicable)
            if applicable.dtype != np.bool_ or applicable.shape != (b,t,f):
                raise ValueError("Source applicability must be Boolean (B,T,F)")
        immutable = {str(n).upper() for n in self.immutable_features} | ({"DIR"} if "DIR" in names else set())
        # The optional canonical packet-occupancy channel is structural, never
        # an attacker-editable wire measurement.
        if "FEAT_PAD_MASK" in names:
            immutable.add("FEAT_PAD_MASK")
        if immutable - set(names):
            raise ValueError(f"Unknown immutable features: {sorted(immutable - set(names))}")
        if isinstance(x_adv, torch.Tensor):
            clean = (x_orig.to(dtype=torch.float64, device=x_adv.device)
                     if isinstance(x_orig, torch.Tensor)
                     else torch.tensor(x_orig, dtype=torch.float64, device=x_adv.device)).reshape(b,t,f)
            adv = x_adv.reshape(b,t,f)
            if valid_mask is None:
                valid = None
            else:
                valid = (valid_mask.to(device=x_adv.device, dtype=torch.bool)
                         if isinstance(valid_mask, torch.Tensor)
                         else torch.tensor(valid_mask, dtype=torch.bool, device=x_adv.device))
                if tuple(valid.shape) != (b,t):
                    raise ValueError("Invalid valid_mask shape")
            with torch.no_grad():
                if "DIR" in names:
                    victim = torch.isclose(clean[...,names.index("DIR")],
                                            torch.tensor(1.0, dtype=torch.float64, device=x_adv.device),
                                            atol=1e-2, rtol=0.0)
                    if valid is not None:
                        victim &= valid
                    torch.where(victim.unsqueeze(-1), clean, adv, out=adv)
                for field_name in immutable:
                    j = names.index(field_name)
                    adv[...,j].copy_(clean[...,j])
                if applicable is not None:
                    torch.where(torch.as_tensor(~applicable, device=x_adv.device), clean, adv, out=adv)
                if valid is not None:
                    torch.where((~valid).unsqueeze(-1), clean, adv, out=adv)
            return x_adv
        adv = x_adv.reshape(b,t,f)
        clean = np.asarray(x_orig, dtype=np.float64).reshape(b,t,f)
        if valid_mask is None:
            valid_np = None
        else:
            valid_np = np.asarray(valid_mask, dtype=bool)
            if valid_np.shape != (b,t):
                raise ValueError("Invalid valid_mask shape")
        if "DIR" in names:
            victim_np = np.isclose(clean[...,names.index("DIR")], 1.0, atol=1e-2, rtol=0.0)
            if valid_np is not None:
                victim_np &= valid_np
            np.copyto(adv, clean, where=victim_np[...,None])
        for field_name in immutable:
            j = names.index(field_name)
            np.copyto(adv[...,j], clean[...,j])
        if applicable is not None:
            np.copyto(adv, clean, where=~applicable)
        if valid_np is not None:
            np.copyto(adv, clean, where=(~valid_np)[...,None])
        return x_adv

    def _require_model(self) -> ModelWrapper:
        if self.model is None:
            raise RuntimeError(f"{type(self).__name__} requires a bound model")
        return self.model

    def _apply_range_clipping(
        self,
        x_adv: np.ndarray | torch.Tensor,
        feature_names: Sequence[str],
        *,
        clip_ranges: dict[str, tuple[float, float]],
        source_applicable: np.ndarray | torch.Tensor | None = None,
        clean_reference: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray | torch.Tensor:
        """In-place float64 physical clipping; no normalized-space conversion."""
        b, t, f = layout(x_adv, feature_names)
        if x_adv.dtype != (torch.float64 if isinstance(x_adv, torch.Tensor) else np.float64):
            raise TypeError("Physical clipping requires float64")
        names = tuple(str(n).upper() for n in feature_names)
        view = x_adv.reshape(b,t,f)
        applicable = None
        if source_applicable is not None:
            applicable = source_applicable.detach().cpu().numpy() if isinstance(source_applicable, torch.Tensor) else np.asarray(source_applicable)
            if applicable.dtype != np.bool_ or applicable.shape != (b,t,f):
                raise ValueError("Source applicability must be Boolean (B,T,F)")
        clean = None
        if applicable is not None:
            if clean_reference is None:
                raise ValueError("Applicability-aware clipping requires authoritative clean physical64")
            clean = ((clean_reference.to(dtype=torch.float64, device=view.device)
                      if isinstance(clean_reference, torch.Tensor)
                      else torch.tensor(clean_reference, dtype=torch.float64, device=view.device)).reshape(b,t,f)
                     if isinstance(view, torch.Tensor) else np.asarray(clean_reference).reshape(b,t,f))
            if clean.dtype != view.dtype:
                raise TypeError("Authoritative clean clipping reference must be float64")
        if clip_ranges:
            for key, bound in clip_ranges.items():
                name = str(key).upper()
                if name not in names:
                    raise ValueError(f"Unknown clip_ranges feature {key!r}")
                if len(bound) != 2:
                    raise ValueError(f"Invalid physical bounds for {key!r}")
                lower, upper = float(bound[0]), float(bound[1])
                if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
                    raise ValueError(f"Invalid physical bounds for {key!r}")
                j = names.index(name)
                if isinstance(view, torch.Tensor):
                    with torch.no_grad():
                        if applicable is None:
                            view[...,j].clamp_(min=lower, max=upper)
                        else:
                            column = view[...,j]
                            changed = column.view(torch.int64) != clean[...,j].view(torch.int64)
                            allowed = torch.tensor(applicable[...,j], device=view.device, dtype=torch.bool) & changed
                            torch.where(allowed,
                                        column.clamp(min=lower, max=upper), column, out=column)
                else:
                    if applicable is None:
                        np.clip(view[...,j], lower, upper, out=view[...,j])
                    else:
                        changed = view[...,j].view(np.uint64) != clean[...,j].view(np.uint64)
                        np.copyto(view[...,j], np.clip(view[...,j], lower, upper),
                                  where=applicable[...,j] & changed)
        return x_adv

    def _apply_discrete_lattice_projection(
        self,
        x_adv: np.ndarray | torch.Tensor,
        feature_names: Sequence[str],
        *,
        source_applicable: np.ndarray | torch.Tensor | None = None,
        clean_reference: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray | torch.Tensor:
        """Round named physical64 integer fields; admission remains independent."""
        if finalizer_receipt(self)['effective'] != 'lattice':
            return x_adv
        b, t, f = layout(x_adv, feature_names)
        if x_adv.dtype != (torch.float64 if isinstance(x_adv, torch.Tensor) else np.float64):
            raise TypeError("Physical lattice projection requires float64")
        view = x_adv.reshape(b,t,f)
        applicable = None
        if source_applicable is not None:
            applicable = source_applicable.detach().cpu().numpy() if isinstance(source_applicable, torch.Tensor) else np.asarray(source_applicable)
            if applicable.dtype != np.bool_ or applicable.shape != (b,t,f):
                raise ValueError("Source applicability must be Boolean (B,T,F)")
        clean = None
        if applicable is not None:
            if clean_reference is None:
                raise ValueError("Applicability-aware lattice projection requires authoritative clean physical64")
            clean = ((clean_reference.to(dtype=torch.float64, device=view.device)
                      if isinstance(clean_reference, torch.Tensor)
                      else torch.tensor(clean_reference, dtype=torch.float64, device=view.device)).reshape(b,t,f)
                     if isinstance(view, torch.Tensor) else np.asarray(clean_reference).reshape(b,t,f))
            if clean.dtype != view.dtype:
                raise TypeError("Authoritative clean lattice reference must be float64")
        for j, name in enumerate(feature_names):
            if str(name).upper() not in {"PL", "TTL", "WIN"}:
                continue
            if isinstance(view, torch.Tensor):
                with torch.no_grad():
                    if applicable is None:
                        view[...,j].round_()
                    else:
                        column = view[...,j]
                        changed = column.view(torch.int64) != clean[...,j].view(torch.int64)
                        allowed = torch.tensor(applicable[...,j], device=view.device, dtype=torch.bool) & changed
                        torch.where(allowed,
                                    column.round(), column, out=column)
            else:
                if applicable is None:
                    np.rint(view[...,j], out=view[...,j])
                else:
                    changed = view[...,j].view(np.uint64) != clean[...,j].view(np.uint64)
                    np.copyto(view[...,j], np.rint(view[...,j]), where=applicable[...,j] & changed)
        return x_adv

    @staticmethod
    def _normalization_vector(
        value: Sequence[float] | np.ndarray | torch.Tensor,
        name: str,
    ) -> np.ndarray:
        """Convert a normalization vector to a validated flat CPU NumPy array."""
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        out = np.asarray(value, dtype=np.float64).reshape(-1)
        if not out.size:
            raise ValueError(f"{name} cannot be empty")
        return out

    @staticmethod
    def victim_packet_perturbation_mask(
        x: torch.Tensor,
        feature_names: Sequence[str],
        *,
        normalization_mean: Sequence[float] | np.ndarray | torch.Tensor | None = None,
        normalization_std: Sequence[float] | np.ndarray | torch.Tensor | None = None,
        valid_mask: np.ndarray | torch.Tensor | None = None,
        source_applicable: np.ndarray | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mark the declared conservative feature-space coordinates as editable.

        Natural-flow DIR does not authenticate endpoint ownership. Under the
        accepted fixed-position restriction, physical ``DIR == 1`` packet rows
        remain immutable. The direction column is immutable. Sequence padding is not
        traffic: when ``valid_mask[b, t]`` is false, **all** of its feature
        coordinates must have zero gradient/random-start/PGD updates.

        ``source_applicable`` is independently attested original-occurrence
        metadata, never guessed from sentinel values. It only removes physically
        meaningless edits; the original loss, steps and budgets remain intact.

        ``valid_mask`` has shape ``(B, T)`` and is converted to the device of
        ``x``. Both ``(B, T*F)`` and ``(B, T, F)`` layouts, with ``F`` or
        ``T*F`` normalization statistics, are supported. The returned tensor
        has exactly the input's shape, device and dtype (normally float32).
        For a schema without DIR, padding is still enforced.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError("Directional masking requires a torch.Tensor")
        if x.ndim not in (2, 3):
            raise ValueError(
                f"Directional masking requires (B, T*F) or (B, T, F), got {tuple(x.shape)}"
            )

        names = tuple(feature_names)
        feature_count = len(names)
        batch_size = int(x.shape[0])
        valid: torch.Tensor | None = None
        if valid_mask is not None:
            # Registered NumPy masks can be read-only; torch.tensor owns safe storage.
            valid = (valid_mask.to(device=x.device, dtype=torch.bool)
                     if isinstance(valid_mask, torch.Tensor)
                     else torch.tensor(valid_mask, dtype=torch.bool, device=x.device))
            if valid.ndim != 2 or valid.shape[0] != batch_size:
                raise ValueError(
                    "valid_mask must have shape (B, T) with B equal to x.shape[0]"
                )

        if x.ndim == 3:
            time_steps = int(x.shape[1])
            if feature_count == 0:
                feature_count = int(x.shape[2])
            elif x.shape[2] != feature_count:
                raise ValueError("Sequence width differs from feature_names")
        else:
            width = int(x.shape[1])
            if feature_count == 0:
                # An absent schema historically permits all changes; with a
                # packet mask we can still infer layout and freeze padding.
                if valid is None:
                    return torch.ones_like(x)
                if valid.shape[1] == 0 or width % int(valid.shape[1]):
                    raise ValueError("Cannot infer packet width from valid_mask")
                time_steps = int(valid.shape[1])
                feature_count = width // time_steps
            else:
                if width % feature_count:
                    raise ValueError(
                        f"Flattened width {width} not divisible by {feature_count} features"
                    )
                time_steps = width // feature_count

        if feature_count == 0:
            raise ValueError("At least one feature coordinate is required")
        if valid is not None and tuple(valid.shape) != (batch_size, time_steps):
            raise ValueError(
                f"valid_mask shape {tuple(valid.shape)} does not match "
                f"packet layout {(batch_size, time_steps)}"
            )

        x_packets = x.reshape(batch_size, time_steps, feature_count)
        direction_index = names.index("DIR") if "DIR" in names else None
        if direction_index is None:
            if valid is None:
                return torch.ones_like(x)
            return (
                valid.unsqueeze(-1)
                .expand(batch_size, time_steps, feature_count)
                .reshape_as(x)
                .to(dtype=x.dtype)
            )

        direction = x_packets[..., direction_index]
        if normalization_mean is not None or normalization_std is not None:
            if normalization_mean is None or normalization_std is None:
                raise ValueError("normalization_mean and normalization_std must be supplied together")
            mean = (normalization_mean.to(device=x.device, dtype=x.dtype)
                if isinstance(normalization_mean, torch.Tensor)
                else torch.tensor(normalization_mean, device=x.device, dtype=x.dtype)).reshape(-1)
            std = (normalization_std.to(device=x.device, dtype=x.dtype)
               if isinstance(normalization_std, torch.Tensor)
               else torch.tensor(normalization_std, device=x.device, dtype=x.dtype)).reshape(-1)
            if mean.numel() == feature_count and std.numel() == feature_count:
                direction_mean = mean[direction_index]
                direction_std = std[direction_index]
            elif mean.numel() == time_steps * feature_count and std.numel() == time_steps * feature_count:
                direction_mean = mean.reshape(time_steps, feature_count)[:, direction_index]
                direction_std = std.reshape(time_steps, feature_count)[:, direction_index]
            else:
                raise ValueError(
                    "Normalization statistics must have F or T*F elements"
                )
            direction = direction * direction_std + direction_mean

        victim = torch.isclose(direction, torch.ones_like(direction), atol=1e-2, rtol=0.0)
        editable = ~victim
        if valid is not None:
            editable = editable & valid

        # Materialize independent writable storage before zeroing the DIR
        # coordinate; expanded views cannot be written to safely.
        packet_mask = editable.unsqueeze(-1).expand_as(x_packets).clone()
        packet_mask[..., direction_index] = False
        if source_applicable is not None:
            applicable = source_applicable.detach().cpu().numpy() if isinstance(source_applicable, torch.Tensor) else np.asarray(source_applicable)
            if (applicable.dtype != np.bool_ or
                    applicable.shape != (batch_size, time_steps, feature_count)):
                raise ValueError('Source applicability must be Boolean (B,T,F)')
            # Avoid a tensor alias to the immutable source applicability view.
            packet_mask &= torch.tensor(applicable, device=x.device, dtype=torch.bool)
        return packet_mask.reshape_as(x).to(dtype=x.dtype)


class ProblemSpaceAttack(BaseAttack):
    """
    Base class for all problem-space (raw traffic/PCAP) attacks.
    
    Mutate raw traffic before the preprocessor converts it into model features. 
    CRITICAL ARCHITECTURAL REQUIREMENT:
    Because problem-space attacks can inject or drop packets, the generated adversarial sequence 
    loses 1:1 positional alignment with the clean baseline. Consequently, the EvaluationEngine 
    disables post-hoc row-by-row directional immutability checks for these attacks, as array 
    differentials are mathematically undefined on unaligned sequences.

    To maintain threat-model integrity, concrete implementations MUST:
    1. Enforce packet ownership intrinsically during the PCAP mutation phase (e.g., strictly 
       verifying that victim packets are never modified).
    2. Explicitly populate the `intrinsic_feasible_mask` field in the returned `AttackResult` 
       with a 1D boolean numpy array of shape `(batch_size,)`.
    
    The framework operates on a strict fail-closed security principle. If `intrinsic_feasible_mask` 
    is returned as `None`, the EvaluationEngine will intercept it and intentionally raise a 
    RuntimeError to prevent unverified topological changes from bypassing the gatekeeper.
    """

    query_based: bool = True

    @abstractmethod
    def generate_raw(self, traffic: Any, y: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def generate(self, x: Any, y: Any, **kwargs: Any) -> AttackResult:
        """Require intrinsic feasibility evidence from raw mutators; never fabricate it."""
        result = self.generate_raw(x, y, **kwargs)
        if not isinstance(result, AttackResult):
            raise TypeError(
                'ProblemSpaceAttack.generate_raw must return an AttackResult with '
                'raw_adversarial and intrinsic_feasible_mask; raw lists are insufficient'
            )
        if result.raw_adversarial is None or result.intrinsic_feasible_mask is None:
            raise ValueError('Problem-space mutation must supply raw traffic and intrinsic feasibility')
        return result
