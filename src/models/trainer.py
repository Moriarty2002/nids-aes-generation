from __future__ import annotations

import copy
import csv
import logging
import os
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from torch.utils.data import DataLoader

from core.progress import ProgressCallback
from defenses.robust_optimization import (
    PerturbationMaskFn,
    _classification_loss,
    _resolve_perturbation_mask,
    make_step_fn,
    resolve_defense_mode,
)

from .base import TorchTrainingModel
from .forward import forward_model

TrainingBatch = (
    tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
)


def _batch_packet_mask(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    base_mask_fn: PerturbationMaskFn | None,
    packet_valid_mask: torch.Tensor,
    packet_applicable_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Intersect the endpoint edit set with true (unpadded) packet positions.

    ``packet_valid_mask`` travels with each shuffled training example as a
    third dataset tensor. Deriving it from the numeric padding sentinel would
    confuse zero-valued real packets with padding and violate the threat model.
    """
    if x.ndim not in (2, 3):
        raise ValueError("Packet masking requires (B,T*F) or (B,T,F) input")
    raw_valid = torch.as_tensor(packet_valid_mask, device=x.device)
    if raw_valid.dtype != torch.bool and not bool(((raw_valid == 0) | (raw_valid == 1)).all()):
        raise ValueError("packet_valid_mask must be exact binary")
    valid = raw_valid.to(torch.bool)
    if valid.ndim != 2 or valid.shape[0] != x.shape[0]:
        raise ValueError("packet_valid_mask must have shape (B,T)")
    t = valid.shape[1]
    if t < 1:
        raise ValueError("packet_valid_mask must have at least one packet position")
    if x.ndim == 3:
        if t != x.shape[1]:
            raise ValueError("packet_valid_mask packet count differs from sequence length")
        f = x.shape[2]
    else:
        if x.shape[1] % t:
            raise ValueError("Flattened feature width is not divisible by packet count")
        f = x.shape[1] // t
    if base_mask_fn is None:
        full_mask = torch.ones_like(x)
    else:
        full_mask = _resolve_perturbation_mask(x, y, base_mask_fn)
        assert full_mask is not None
    with torch.no_grad():
        permitted = valid.unsqueeze(-1).expand(-1, -1, f)
        if packet_applicable_mask is not None:
            applicable = torch.as_tensor(packet_applicable_mask, device=x.device)
            if applicable.dtype != torch.bool or applicable.shape != (len(x), t, f):
                raise ValueError("packet_applicable_mask must be boolean (B,T,F)")
            if torch.any(applicable & ~valid.unsqueeze(-1)):
                raise ValueError("Applicability cannot include padded packets")
            permitted = permitted & applicable
        return full_mask * permitted.reshape_as(x)




@dataclass(frozen=True)
class TrainingSummary:
    epochs: int
    train_loss: float  # Final online training-epoch objective; not remeasured.
    validation_loss: float | None  # Measured at the checkpoint actually retained.
    best_epoch: int  # Best observed validation epoch, even without restoration.
    history: tuple[dict[str, float | str], ...] = field(default_factory=tuple)
    defense_mode: str = "none"
    last_epoch_train_loss: float | None = None
    last_epoch_validation_loss: float | None = None
    checkpoint_epoch: int | None = None
    checkpoint_monitor: str | None = None
    checkpoint_monitor_value: float | None = None


def _write_training_curve_atomic(output_dir: Path | None, history: list[dict[str, float | str]]) -> None:
    """Atomically publish the complete per-epoch history for live monitoring."""
    if output_dir is None or not history:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "training_curve.csv"
    fieldnames = (
        "epoch", "trn_loss", "trn_acc", "trn_f1", "val_loss", "val_acc", "val_f1",
        "learning_rate", "defense_mode",
    )
    with NamedTemporaryFile(
        mode="w", newline="", encoding="utf-8", dir=output_dir,
        prefix="training_curve_", suffix=".tmp", delete=False,
    ) as handle:
        tmp_path = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow({
                "epoch": int(row["epoch"]),
                "trn_loss": f"{row['trn_loss']:.6f}",
                "trn_acc": f"{row['trn_acc']:.6f}",
                "trn_f1": f"{row['trn_f1']:.6f}",
                "val_loss": "" if not np.isfinite(row["val_loss"]) else f"{row['val_loss']:.6f}",
                "val_acc": "" if not np.isfinite(row["val_acc"]) else f"{row['val_acc']:.6f}",
                "val_f1": "" if not np.isfinite(row["val_f1"]) else f"{row['val_f1']:.6f}",
                "learning_rate": f"{row['learning_rate']:.3e}",
                "defense_mode": row["defense_mode"],
            })
        handle.flush()
        os.fsync(handle.fileno())
    tmp_path.replace(destination)


def _write_sklearn_training_curve(
    output_dir: Path,
    *,
    train_loss: float,
    validation_loss: float,
    train_accuracy: float,
    validation_accuracy: float,
    train_f1: float,
    validation_f1: float,
    defense_mode: str,
) -> None:
    """Write a one-row training curve for estimators trained in a single fit call.

    The column names match the neural training curve so cross-seed plotting
    does not fail when a Random Forest seed has no neural-network epoch loop.
    The file is atomically replaced to avoid partial reads by monitoring jobs.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "training_curve.csv"
    temporary = output_dir / f"training_curve.{os.getpid()}.tmp"
    fields = (
        "epoch", "trn_loss", "trn_acc", "trn_f1", "val_loss", "val_acc",
        "val_f1", "learning_rate", "defense_mode",
    )
    row = {
        "epoch": 1,
        "trn_loss": train_loss,
        "trn_acc": train_accuracy,
        "trn_f1": train_f1,
        "val_loss": validation_loss,
        "val_acc": validation_accuracy,
        "val_f1": validation_f1,
        "learning_rate": 0.0,
        "defense_mode": defense_mode,
    }
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(destination)


def _resolve_early_stopping_monitor(monitor: str) -> tuple[str, bool]:
    """Resolve a validation metric name and its optimization direction.

    Returns:
        A pair containing the canonical training-history key and whether
        smaller values are better.

    Supported metrics:
        val_loss, val_acc, val_f1, val_mcc, including common aliases.
    """
    normalized = monitor.strip().lower().replace("-", "_").replace(" ", "_")

    aliases: dict[str, str] = {
        "loss": "val_loss",
        "val_loss": "val_loss",
        "validation_loss": "val_loss",
        "acc": "val_acc",
        "accuracy": "val_acc",
        "val_acc": "val_acc",
        "val_accuracy": "val_acc",
        "validation_acc": "val_acc",
        "validation_accuracy": "val_acc",
        "f1": "val_f1",
        "macro_f1": "val_f1",
        "val_f1": "val_f1",
        "val_macro_f1": "val_f1",
        "validation_f1": "val_f1",
        "validation_macro_f1": "val_f1",
        "mcc": "val_mcc",
        "val_mcc": "val_mcc",
        "validation_mcc": "val_mcc",
    }

    metric_key = aliases.get(normalized)
    if metric_key is None:
        supported = "val_loss, val_acc, val_f1, val_mcc"
        raise ValueError(
            f"Unsupported early_stopping_monitor={monitor!r}. "
            f"Supported validation metrics: {supported}."
        )

    is_minimize = "loss" in normalized
    return metric_key, is_minimize


def train_classifier(
    wrapper: TorchTrainingModel,
    train_loader: DataLoader[TrainingBatch],
    validation_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] | None = None,
    *,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    adversarial_training: bool = False,
    defense_mode: str | None = None,
    pgd_epsilon: float = 0.04,
    pgd_alpha: float | None = None,
    pgd_steps: int = 10,
    trades_beta: float = 6.0,
    early_stopping_patience: int | None = 0,
    early_stopping_min_delta: float = 0.0,
    early_stopping_monitor: str = "val_f1",
    output_dir: str | Path | None = None,
    seed: int | None = None,
    logger: logging.Logger | None = None,
    perturbation_mask_fn: PerturbationMaskFn | None = None,
    progress: ProgressCallback | None = None,
    physical_projection_fn: Callable[..., torch.Tensor] | None = None,
) -> TrainingSummary:
    """Train a NIDS using natural, PGD adversarial, or TRADES training.

    Optional early stopping monitors a validation metric. When enabled, the
    best model state is deep-copied on improvement and restored before the
    function returns, including when all configured epochs are completed.

    The legacy ``adversarial_training=True`` interface remains supported.
    Validation is performed without optimizer updates, and robust inner loops
    temporarily use evaluation mode to avoid contaminating BatchNorm statistics.

    Args:
        early_stopping_patience: Number of consecutive non-improving epochs
            tolerated before stopping. None or any value <= 0 disables
            early stopping.
        early_stopping_min_delta: Minimum improvement required to reset
            the patience counter. Must be finite and non-negative when enabled.
        early_stopping_monitor: Validation metric to monitor. Supported names
            include val_loss, val_acc, val_f1, and val_mcc.
        perturbation_mask_fn: Optional attack-agnostic callback returning a
            binary per-feature edit mask for ``(x, y)`` on each robust batch.
            A third training-batch tensor, when present, supplies true packet
            validity (B,T), independent of shuffle order. Both restrictions are
            intersected before random starts and at every PGD/TRADES step.
        physical_projection_fn: Optional post-generation physical adaptation of
            the PGD/TRADES training view. Batches then carry the authoritative
            physical float64 rows as a fifth tensor.
    """
    if epochs < 1:
        raise ValueError("epochs must be >= 1")

    epsilon = float(pgd_epsilon)
    alpha = float(pgd_alpha) if pgd_alpha is not None else epsilon / 4.0
    mode = resolve_defense_mode(defense_mode, adversarial_training)

    if mode in {"pgd", "trades"} and (epsilon < 0 or alpha <= 0 or pgd_steps < 1):
        raise ValueError(
            "PGD/TRADES require epsilon >= 0, alpha > 0, and pgd_steps >= 1"
        )
    if trades_beta < 0:
        raise ValueError("trades_beta must be >= 0")

    if physical_projection_fn is not None and mode not in {"pgd", "trades"}:
        raise ValueError("Physical projection belongs only to robust training")

    # Normalize the optional patience value without requiring it to be present
    # in existing Hydra configurations.
    patience = 0 if early_stopping_patience is None else int(early_stopping_patience)
    early_stopping_enabled = patience > 0

    # Required tracking state. Model snapshots are only created when the
    # feature is enabled, so normal training has no deep-copy overhead.
    best_metric_val = float("inf") if "loss" in early_stopping_monitor.lower() else -float("inf")
    epochs_no_improve = 0
    best_state_dict = None
    is_minimize = "loss" in early_stopping_monitor.lower()
    monitor_key: str | None = None
    min_delta = 0.0

    if early_stopping_enabled:
        if validation_loader is None:
            raise ValueError(
                "Early stopping requires a validation_loader."
            )

        min_delta = float(early_stopping_min_delta)
        if not np.isfinite(min_delta) or min_delta < 0:
            raise ValueError(
                "early_stopping_min_delta must be finite and >= 0."
            )

        monitor_key, is_minimize = _resolve_early_stopping_monitor(early_stopping_monitor)

    if logger:
        logger.info(
            "training.start framework=pytorch seed=%s epochs=%d lr=%.3g "
            "weight_decay=%.3g defense=%s epsilon=%.4g alpha=%.4g "
            "steps=%d trades_beta=%.3g batches=%d",
            seed,
            epochs,
            lr,
            weight_decay,
            mode,
            epsilon,
            alpha,
            pgd_steps,
            trades_beta,
            len(train_loader),
        )

        if early_stopping_enabled:
            logger.info(
                "training.early_stopping.start seed=%s monitor=%s "
                "direction=%s patience=%d min_delta=%.6g",
                seed,
                monitor_key,
                "minimize" if is_minimize else "maximize",
                patience,
                min_delta,
            )

    step_fn = make_step_fn(
        mode,
        wrapper=wrapper,
        epsilon=epsilon,
        alpha=alpha,
        steps=pgd_steps,
        trades_beta=trades_beta,
        perturbation_mask_fn=perturbation_mask_fn,
    )

    model = wrapper.model
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    best_val = float("inf")
    best_epoch = 1
    train_loss = float("nan")
    val_loss: float | None = None

    history: list[dict[str, float | str]] = []
    curve_dir = None if output_dir is None else Path(output_dir)

    if curve_dir is not None:
        curve_dir.mkdir(parents=True, exist_ok=True)
        (curve_dir / "training_curve.csv").unlink(missing_ok=True)

    epochs_completed = 0

    for epoch in range(1, epochs + 1):
        epochs_completed = epoch
        model.train()

        running_loss = 0.0
        count = 0
        trn_preds_list: list[np.ndarray] = []
        trn_labels_list: list[np.ndarray] = []

        train_phase = f'train_epoch_{epoch}'
        if progress is not None:
            progress(train_phase, completed=0, total=len(train_loader),
                     unit='batches', epoch=epoch, epochs=epochs)
        for train_batch_number, train_batch in enumerate(train_loader, start=1):
            if not isinstance(train_batch, (tuple, list)) or len(train_batch) not in (2, 3, 4, 5):
                raise ValueError("Training batches must be (x,y[,occupied[,applicable[,physical]]])")
            x, y = train_batch[:2]
            batch_valid_mask = train_batch[2] if len(train_batch) >= 3 else None
            batch_applicable = train_batch[3] if len(train_batch) >= 4 else None
            batch_physical = train_batch[4] if len(train_batch) == 5 else None
            if (batch_physical is None) != (physical_projection_fn is None):
                raise ValueError("Physical projection requires (x,y,occupied,applicable,physical) batches")
            if batch_applicable is not None and mode not in {"pgd", "trades"}:
                raise ValueError("Field applicability belongs only to robust training")
            x = x.to(
                wrapper.device,
                dtype=torch.float32,
                non_blocking=True,
            )
            y = y.to(
                wrapper.device,
                dtype=torch.long,
                non_blocking=True,
            )

            optimizer.zero_grad(set_to_none=True)

            batch_mask_fn = perturbation_mask_fn
            if mode in {"pgd", "trades"} and batch_valid_mask is not None:
                # A shuffled loader must transport padding metadata alongside
                # each example; callbacks alone cannot recover its sample ID.
                batch_mask_fn = partial(
                    _batch_packet_mask,
                    base_mask_fn=perturbation_mask_fn,
                    packet_valid_mask=batch_valid_mask,
                    packet_applicable_mask=batch_applicable,
                )

            batch_projection_fn = None
            if physical_projection_fn is not None:
                batch_projection_fn = partial(
                    physical_projection_fn, physical=batch_physical,
                    valid_mask=batch_valid_mask, applicable=batch_applicable,
                )

            loss, logits = step_fn(model, x, y, batch_mask_fn, batch_valid_mask,
                                   batch_projection_fn)

            loss.backward()
            optimizer.step()

            running_loss += float(loss.detach()) * len(x)
            count += len(x)

            if logits.ndim == 1 or logits.shape[-1] == 1:
                preds = (torch.sigmoid(logits) >= 0.5).long().view(-1)
            else:
                preds = logits.argmax(dim=-1)

            trn_preds_list.append(preds.detach().cpu().numpy())
            trn_labels_list.append(y.detach().cpu().numpy())
            if progress is not None:
                progress(train_phase, completed=train_batch_number,
                         total=len(train_loader), unit='batches', epoch=epoch, epochs=epochs)

        if count == 0:
            raise ValueError("Training DataLoader yielded no samples")

        train_loss = running_loss / count
        train_labels_all = np.concatenate(trn_labels_list)
        train_preds_all = np.concatenate(trn_preds_list)

        trn_acc = float(accuracy_score(train_labels_all, train_preds_all))
        trn_f1 = float(
            f1_score(
                train_labels_all,
                train_preds_all,
                average="macro",
                zero_division=0,
            )
        )

        # Calculate the existing validation metrics, plus MCC for users who
        # explicitly choose it as the early-stopping monitor.
        val_loss = None
        val_acc = float("nan")
        val_f1 = float("nan")
        val_mcc = float("nan")

        if validation_loader is not None:
            model.eval()
            total_val_loss = 0.0
            n_val = 0

            val_preds_list: list[np.ndarray] = []
            val_labels_list: list[np.ndarray] = []

            validation_phase = f'validation_epoch_{epoch}'
            if progress is not None:
                progress(validation_phase, completed=0, total=len(validation_loader),
                         unit='batches', epoch=epoch, epochs=epochs)
            with torch.no_grad():
                for validation_batch_number, validation_batch in enumerate(validation_loader, start=1):
                    x, y = validation_batch[:2]
                    val_packet_mask = validation_batch[2] if len(validation_batch) == 3 else None
                    x = x.to(
                        wrapper.device,
                        dtype=torch.float32,
                        non_blocking=True,
                    )
                    y = y.to(
                        wrapper.device,
                        dtype=torch.long,
                        non_blocking=True,
                    )

                    logits = forward_model(model, x, val_packet_mask)
                    loss = _classification_loss(logits, y)

                    total_val_loss += float(loss) * len(x)
                    n_val += len(x)

                    if logits.ndim == 1 or logits.shape[-1] == 1:
                        preds = (
                            (torch.sigmoid(logits) >= 0.5)
                            .long()
                            .view(-1)
                        )
                    else:
                        preds = logits.argmax(dim=-1)

                    val_preds_list.append(preds.detach().cpu().numpy())
                    val_labels_list.append(y.detach().cpu().numpy())
                    if progress is not None:
                        progress(validation_phase, completed=validation_batch_number,
                                 total=len(validation_loader), unit='batches', epoch=epoch, epochs=epochs)

            if n_val:
                val_loss = total_val_loss / n_val
                val_labels_all = np.concatenate(val_labels_list)
                val_preds_all = np.concatenate(val_preds_list)

                val_acc = float(
                    accuracy_score(val_labels_all, val_preds_all)
                )
                val_f1 = float(
                    f1_score(
                        val_labels_all,
                        val_preds_all,
                        average="macro",
                        zero_division=0,
                    )
                )
                val_mcc = float(
                    matthews_corrcoef(val_labels_all, val_preds_all)
                )

                # Preserve the legacy best-validation-loss behavior when early
                # stopping is disabled. With early stopping enabled, best_epoch
                # instead corresponds to the selected monitor metric.
                if val_loss < best_val:
                    best_val = val_loss
                    if not early_stopping_enabled:
                        best_epoch = epoch

        else:
            # Backward-compatible behavior for training without validation.
            best_epoch = epoch

        # Evaluate the chosen metric after validation has completed.
        if early_stopping_enabled:
            assert monitor_key is not None

            monitored_values: dict[str, float | None] = {
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_f1": val_f1,
                "val_mcc": val_mcc,
            }
            raw_current_val = monitored_values[monitor_key]

            if raw_current_val is None or not np.isfinite(raw_current_val):
                raise ValueError(
                    f"Early-stopping metric {monitor_key!r} is unavailable "
                    f"or non-finite at epoch {epoch}. Check the validation "
                    "loader and validation data."
                )

            current_val = float(raw_current_val)

            if is_minimize:
                improved = current_val < best_metric_val - min_delta
            else:
                improved = current_val > best_metric_val + min_delta

            if improved:
                best_metric_val = current_val
                epochs_no_improve = 0
                best_epoch = epoch

                # Snapshot the full state, including persistent model buffers.
                best_state_dict = copy.deepcopy(
                    wrapper.model.state_dict()
                )
            else:
                epochs_no_improve += 1

        current_lr = float(optimizer.param_groups[0]["lr"])

        history.append({
            "epoch": float(epoch),
            "trn_loss": float(train_loss),
            "trn_acc": float(trn_acc),
            "trn_f1": float(trn_f1),
            "val_loss": (
                float("nan") if val_loss is None else float(val_loss)
            ),
            "val_acc": float(val_acc),
            "val_f1": float(val_f1),
            "val_mcc": float(val_mcc),
            "learning_rate": current_lr,
            "defense_mode": mode,
        })
        
        _write_training_curve_atomic(curve_dir, history)

        if logger:
            logger.info(
                "training.epoch seed=%s epoch=%d/%d defense=%s "
                "train_loss=%.5f train_acc=%.4f train_f1=%.4f "
                "val_loss=%s val_acc=%s val_f1=%s lr=%.3e",
                seed,
                epoch,
                epochs,
                mode,
                train_loss,
                trn_acc,
                trn_f1,
                "n/a" if val_loss is None else f"{val_loss:.5f}",
                "n/a" if not np.isfinite(val_acc) else f"{val_acc:.4f}",
                "n/a" if not np.isfinite(val_f1) else f"{val_f1:.4f}",
                current_lr,
            )

            if early_stopping_enabled:
                logger.info(
                    "training.early_stopping.epoch seed=%s epoch=%d "
                    "monitor=%s value=%.6f best=%.6f stale_epochs=%d/%d",
                    seed,
                    epoch,
                    monitor_key,
                    current_val,
                    best_metric_val,
                    epochs_no_improve,
                    patience,
                )

        if (
            early_stopping_enabled
            and epochs_no_improve >= patience
        ):
            if logger:
                logger.info(
                    "training.early_stopping.stop seed=%s epoch=%d "
                    "best_epoch=%d monitor=%s best_value=%.6f "
                    "patience=%d",
                    seed,
                    epoch,
                    best_epoch,
                    monitor_key,
                    best_metric_val,
                    patience,
                )
            if progress is not None:
                progress('training_stopped_early', status='completed',
                         note=f'best_epoch={best_epoch} stopped_epoch={epoch}')
            break

    # Restore best weights on both early termination and normal completion.
    # This happens before the wrapper is returned to downstream detector fitting
    # and checkpoint serialization in workflow.py.
    if best_state_dict is not None:
        wrapper.model.load_state_dict(best_state_dict)
        if logger:
            logger.info(
                "training.early_stopping.restored seed=%s best_epoch=%d "
                "monitor=%s best_value=%.6f",
                seed,
                best_epoch,
                monitor_key,
                best_metric_val,
            )

    model.eval()

    # Per-epoch validation was measured with the exact evaluation-mode weights
    # later saved at that epoch. Avoid a second validation pass (and any new
    # model-selection opportunity) after restoring the selected checkpoint.
    checkpoint_epoch = best_epoch if best_state_dict is not None else epochs_completed
    selected_loss = float(history[checkpoint_epoch - 1]['val_loss'])
    checkpoint_val_loss = selected_loss if np.isfinite(selected_loss) else None
    monitored_value = float(best_metric_val) if best_state_dict is not None else None

    if logger:
        logger.info(
            "training.done seed=%s epochs=%d best_epoch=%d checkpoint_epoch=%d "
            "last_epoch_train_loss=%.5f checkpoint_val_loss=%s defense=%s",
            seed, epochs_completed, best_epoch, checkpoint_epoch, train_loss,
            "n/a" if checkpoint_val_loss is None else f"{checkpoint_val_loss:.5f}", mode,
        )

    return TrainingSummary(
        epochs=epochs_completed,
        train_loss=float(train_loss),
        validation_loss=checkpoint_val_loss,
        best_epoch=int(best_epoch),
        history=tuple(history),
        defense_mode=mode,
        last_epoch_train_loss=float(train_loss),
        last_epoch_validation_loss=None if val_loss is None else float(val_loss),
        checkpoint_epoch=int(checkpoint_epoch),
        checkpoint_monitor=monitor_key if best_state_dict is not None else None,
        checkpoint_monitor_value=monitored_value,
    )
