from __future__ import annotations

import ast
import json
from pathlib import Path
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder

from core.registry import register_dataset
from core.dual_representation import encode_normalized32
from core.exceptions import ConfigurationError
from .base import BaseDataset, NormalizationStats
from .ciciomt2024_source import CuratedSource, RawSourceView, RegisteredData


from core.packet_schema import (CICIOMT2024_FIELDS, CICIOMT2024_PAD_VALUES,
                                validate_clean_measurements)
from core.provenance import manifest_hash

_DEFAULT_FIELDS: tuple[str, ...] = CICIOMT2024_FIELDS
_DEFAULT_PAD_VALUES: dict[str, float] = dict(CICIOMT2024_PAD_VALUES)


@register_dataset("ciciomt2024")
class SequenceParquetDataset(BaseDataset):
    """Variable-length packet-sequence dataset backed by a Parquet dataframe.

    Every dataframe row represents one flow. Sequence-valued packet fields are
    expanded to a common ``(N, T, F)`` representation. ``FEAT_PAD`` is treated
    as the number of padded packet positions when available; otherwise the
    maximum observed sequence length or explicit ``max_length`` determines T.

    Labels support both binary anomaly detection and string-valued multi-class
    attack classification. For string labels, ``benign_string`` is always
    assigned integer label 0, independent of LabelEncoder's alphabetical order;
    all attack classes are assigned deterministic labels 1..K.
    """

    REGISTRY_NAME = "ciciomt2024"

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        fields: Sequence[str] = _DEFAULT_FIELDS,
        label_column: str = "LABEL-bin",
        benign_string: str = "Benign",
        task_mode: str = "auto",
        max_length: int = 20,
        feat_pad_column: str = "FEAT_PAD",
        flatten: bool = False,
        include_padding_indicator: bool = False,
        padding_indicator_name: str = "FEAT_PAD_MASK",
        pad_values: Mapping[str, float] | None = None,
        strict_feat_pad: bool = True,
        truncate: bool = True,
        normalization_path: str | Path | None = None,
        id_column: str | None = "Index",
        group_column: str | None = None,
        require_explicit_normalization: bool = False,
        collection_root: str | Path | None = None,
        split_seed: int | None = None,
        split_artifact_root: str | Path | None = None,
        split_receipts: Mapping[str, str] | None = None,
        prepare_split: bool = False,
    ) -> None:
        """Load/canonicalize flows and lazily materialize derived feature arrays."""
        super().__init__(None)
        self.registration = None
        self.raw_traffic = None
        self._registered_stats = None
        if collection_root is not None:
            self.registration = RegisteredData(collection_root, split_seed, split_artifact_root, split_receipts, prepare_split)
            if path is not None and Path(path).resolve() != self.registration.parquet:
                raise ConfigurationError('Parquet path differs from the registered collection')
            path = self.registration.parquet
        elif split_seed is not None or split_artifact_root is not None or split_receipts or prepare_split:
            raise ConfigurationError('A registered split seed requires collection_root')
        if path is None:
            raise ConfigurationError('A dataset path or registered collection_root is required')
        self.path = Path(path)
        self.fields = tuple(str(field) for field in fields)
        self.label_column = str(label_column)
        self.benign_string = str(benign_string)
        self.task_mode = str(task_mode).strip().lower()
        if max_length is None or int(max_length) != 20:
            raise ValueError("CICIoMT2024 scientific policy requires max_length=20; retrain other checkpoints")
        if not truncate:
            raise ValueError("CICIoMT2024 requires prefix truncation (truncate=true)")
        self.max_length = 20
        self.sequence_policy = "first_20_real_packets_prefix_v1"
        self.feat_pad_column = str(feat_pad_column)
        self.flatten = bool(flatten)
        self.include_padding_indicator = bool(include_padding_indicator)
        self.padding_indicator_name = str(padding_indicator_name)
        self.pad_values = {**_DEFAULT_PAD_VALUES, **dict(pad_values or {})}
        self.strict_feat_pad = bool(strict_feat_pad)
        self.truncate = bool(truncate)
        self.normalization_path = Path(normalization_path) if normalization_path else None
        self.id_column = id_column
        self.group_column = group_column
        self.require_explicit_normalization = bool(require_explicit_normalization)
        if self.require_explicit_normalization and (not self.group_column or not self.id_column):
            raise ValueError("Explicit research normalization requires a group column")
        if self.registration is not None:
            if (not self.require_explicit_normalization or self.fields != _DEFAULT_FIELDS
                    or self.pad_values != _DEFAULT_PAD_VALUES or self.id_column != 'Index'
                    or self.group_column != 'Group_ID' or self.label_column != 'LABEL'
                    or self.benign_string != 'benign' or self.task_mode != 'multiclass'
                    or self.feat_pad_column != 'FEAT_PAD' or not self.strict_feat_pad
                    or self.include_padding_indicator):
                raise ConfigurationError('Configuration differs from the registered curated dataset schema')
            if prepare_split and self.normalization_path is not None:
                raise ConfigurationError('Preparation cannot use caller normalization')
            if not prepare_split:
                expected = self.registration.normalization_path('flat' if self.flatten else 'sequence')
                if self.normalization_path is not None and self.normalization_path.resolve() != expected:
                    raise ConfigurationError('Explicit normalization differs from registered split statistics')
                self.normalization_path = expected
        self.class_mapping: dict[str, int] = {}
        self.classes: tuple[str, ...] = ()
        self.label_mode: str = ""
        self.label_encoder: LabelEncoder | None = None

        if self.task_mode not in {"auto", "binary", "multiclass"}:
            raise ValueError("task_mode must be one of: auto, binary, multiclass")
        if not self.path.exists():
            raise FileNotFoundError(f"Parquet dataset does not exist: {self.path}")
        if self.path.suffix.lower() not in {".parquet", ".pq"}:
            raise ValueError(f"SequenceParquetDataset requires a Parquet file, got {self.path.suffix!r}")
        if not self.fields:
            raise ValueError("fields must contain at least one sequence feature")

        if self.require_explicit_normalization:
            # This opt-in schema requires explicit IDs/groups and padding metadata.
            columns = list(dict.fromkeys((*self.fields, self.label_column, self.id_column,
                                          self.group_column, self.feat_pad_column)))
            frame = pd.read_parquet(self.path, columns=columns)
        else:
            frame = pd.read_parquet(self.path)
        missing = [field for field in self.fields if field not in frame.columns]
        if missing:
            raise ValueError(f"Missing required sequence feature columns: {missing}")
        if self.label_column not in frame.columns:
            raise ValueError(f"Missing label column {self.label_column!r}")

        if self.id_column and self.id_column in frame.columns:
            self.sample_ids = tuple(str(value) for value in frame[self.id_column].tolist())
        else:
            self.sample_ids = tuple(str(value) for value in frame.index.tolist())

        if group_column is not None:
            if group_column not in frame.columns:
                raise ValueError(f"Unknown group_column {group_column!r}")
            self.group_ids = tuple(str(value) for value in frame[group_column].tolist())
        self.lengths = np.empty(len(frame), dtype=np.int64)
        self.truncated_flow_count = 0
        self.discarded_packet_positions = 0
        self.original_real_packet_counts_summary: dict[str, int] = {}
        self._canonical, self.valid_mask = self._pad_sequences(frame)
        # Registered clean parity is verified against the curated source when requested.
        # Do not silently filter or repair the accepted physical rows.
        # Keep shape metadata separately so _canonical can be released after the
        # workflow creates its one retained normalized evaluation matrix.
        self._canonical_shape = tuple(int(value) for value in self._canonical.shape)
        self._labels = self._load_labels(frame[self.label_column])
        self._raw_cache: np.ndarray | None = None
        self._normalized_cache: np.ndarray | None = None
        if self.registration is not None:
            # Expose read-only views of the loaded snapshot without copying the
            # full feature population. Derived arrays must allocate separately.
            for name in ('_canonical', 'valid_mask', 'lengths'):
                array = getattr(self, name)
                array.setflags(write=False)
                setattr(self, name, array.view())
            if prepare_split:
                self.registration.prepare_artifacts(self, self._labels)
                self.normalization_path = self.registration.normalization_path('flat' if self.flatten else 'sequence')
            self.registered_split, self._registered_stats, self.partition_indices = self.registration.bind(self, self._labels)
            self.normalization = self._registered_stats
            self.train_indices = self.partition_indices['train']
            self.raw_traffic = RawSourceView(CuratedSource(self, self.registration))
        else:
            self.normalization = self._load_normalization(self.normalization_path) if self.normalization_path else None

    def committed_split_manifest(self):
        """Reject in-memory membership substitution before any provenance consumer."""
        layout = 'flat' if self.flatten else 'sequence'
        if manifest_hash(self.registered_split) != self.registration.manifest_digest(layout):
            raise ConfigurationError('Registered split identity mismatch')
        return self.registered_split

    def registered_normalization(self) -> NormalizationStats:
        """Reject caller substitution of the registered training-only statistics."""
        if self._registered_stats is None or self.normalization is not self._registered_stats:
            raise ConfigurationError('Registered normalization identity mismatch')
        return self._registered_stats

    def close(self) -> None:
        if self.raw_traffic is not None:
            self.raw_traffic.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @property
    def feature_names(self) -> tuple[str, ...]:
        names = list(self.fields)
        if self.include_padding_indicator:
            names.append(self.padding_indicator_name)
        return tuple(names)

    @property
    def sequence_shape(self) -> tuple[int, int]:
        return int(self._canonical_shape[1]), int(self._canonical_shape[2])

    @property
    def tensor_shape(self) -> tuple[int, ...]:
        if self.flatten:
            return (len(self), self._canonical_shape[1] * len(self.feature_names))
        return (len(self), self._canonical_shape[1], len(self.feature_names))

    def raw_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return cached physical features (read-only for registered data) and copied labels."""
        if self._raw_cache is None:
            if self._canonical is None:
                raise RuntimeError(
                    "Raw feature storage has been released. Create normalized data before calling release_raw_features()."
                )
            features = self._canonical
            if self.include_padding_indicator:
                pad_channel = 1.0 - self.valid_mask.astype(np.float64)[..., None]
                features = np.concatenate([features, pad_channel], axis=-1)
            if self.flatten:
                self._raw_cache = features.reshape(features.shape[0], -1).astype(np.float64, copy=False)
            else:
                self._raw_cache = features.astype(np.float64, copy=False)
        return self._raw_cache, self._labels.copy()

    def release_raw_features(self) -> None:
        """Release canonical/raw/normalized feature matrices after evaluation setup.

        Labels, sample IDs, lengths, valid_mask and shape metadata remain available.
        After calling this method, raw_arrays()/normalized_arrays()/__getitem__ are
        intentionally unavailable because their backing feature storage is gone.
        """
        self._raw_cache = None
        self._normalized_cache = None
        self._canonical = None

    def fit_normalization(
        self,
        x: np.ndarray,
        *,
        valid_mask: np.ndarray | None = None,
    ) -> NormalizationStats:
        """Fit per-feature statistics while excluding padded packet positions."""
        if self.registration is not None:
            raise ConfigurationError('Registered training-only statistics cannot be refitted')
        self.normalization = self._compute_normalization(x, valid_mask=valid_mask)
        self._normalized_cache = None
        return self.normalization

    def _compute_normalization(self, x, *, valid_mask=None) -> NormalizationStats:
        x_array = np.asarray(x, dtype=np.float64)
        n_samples = x_array.shape[0]
        sequence_length = self.sequence_shape[0]
        feature_count = len(self.feature_names)

        if self.flatten:
            if x_array.ndim != 2:
                raise ValueError(f"Expected a 2-D flattened tensor, got {x_array.shape}")
            expected = sequence_length * feature_count
            if x_array.shape[1] != expected:
                raise ValueError(f"Expected flattened width {expected}, got {x_array.shape[1]}")
            x_sequence = x_array.reshape(n_samples, sequence_length, feature_count)
        else:
            if x_array.ndim != 3:
                raise ValueError(f"Expected a 3-D sequence tensor, got {x_array.shape}")
            if x_array.shape[1:] != (sequence_length, feature_count):
                raise ValueError(
                    f"Expected sequence shape {(sequence_length, feature_count)}, got {x_array.shape[1:]}"
                )
            x_sequence = x_array

        if self.require_explicit_normalization and (valid_mask is None or n_samples >= len(self)):
            raise ValueError("Explicit research normalization requires training membership and its valid_mask")
        mask_source = self.valid_mask if valid_mask is None else np.asarray(valid_mask)
        if self.registration is not None and mask_source.dtype != np.bool_:
            raise ValueError('Registered normalization requires Boolean packet occupancy')
        mask_source = mask_source.astype(bool, copy=False)
        if mask_source.shape != (n_samples, sequence_length):
            raise ValueError(
                f"valid_mask shape {mask_source.shape} does not match data shape {(n_samples, sequence_length)}"
            )
        if self.registration is not None and (not mask_source.any(axis=1).all() or
                np.any(mask_source[:, 1:] & ~mask_source[:, :-1])):
            raise ValueError('Registered normalization requires nonempty prefix occupancy')
        valid = mask_source[..., None]

        means = np.zeros(feature_count, dtype=np.float64)
        stds = np.ones(feature_count, dtype=np.float64)
        for feature_idx in range(feature_count):
            values = x_sequence[..., feature_idx][valid[..., 0]]
            if values.size:
                means[feature_idx] = float(values.mean())
                stds[feature_idx] = max(float(values.std()), 1e-12)

        if self.flatten:
            mean = np.tile(means, sequence_length)
            std = np.tile(stds, sequence_length)
        else:
            mean, std = means, stds

        return NormalizationStats(
            mean=mean,
            std=std,
            feature_names=self.feature_names,
            version="sequence-parquet-2.0",
        )

    def normalized_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if self.registration is not None:
            stats = self.registered_normalization()
            if self._normalized_cache is None:
                raw, _ = self.raw_arrays()
                self._normalized_cache = encode_normalized32(raw, self.feature_names, stats.mean, stats.std)
            return self._normalized_cache, self._labels.copy()
        if self._normalized_cache is None:
            raw, labels = self.raw_arrays()
            if self.normalization is None:
                if self.require_explicit_normalization:
                    raise RuntimeError("Fit normalization on the explicit training partition before access")
                self.fit_normalization(raw)
            assert self.normalization is not None
            self._normalized_cache = self.normalization.normalize(raw).astype(np.float32)
            return self._normalized_cache, labels
        return self._normalized_cache, self._labels.copy()

    def __len__(self) -> int:
        return int(len(self._labels))

    def __getitem__(self, idx: int):  # type: ignore[override]
        x, y = self.normalized_arrays()
        return torch.as_tensor(x[idx], dtype=torch.float32), torch.as_tensor(y[idx], dtype=torch.long)

    def state_dict(self) -> dict[str, Any]:
        return {
            **({"require_explicit_normalization": True} if self.require_explicit_normalization else {}),
            "path": str(self.path),
            "fields": list(self.fields),
            "label_column": self.label_column,
            "benign_string": self.benign_string,
            "task_mode": self.task_mode,
            "label_mode": self.label_mode,
            "classes": list(self.classes),
            "class_mapping": dict(self.class_mapping),
            "sequence_length": int(self.sequence_shape[0]),
            "sequence_policy": self.sequence_policy,
            "clean_physical_validation_policy": "clean_source_wire_domain_v1",
            "truncate": self.truncate,
            "strict_feat_pad": self.strict_feat_pad,
            "feat_pad_column": self.feat_pad_column,
            "feature_names": list(self.feature_names),
            "normalization_fitted_on": "train_partition_only" if self.normalization is not None else None,
            "truncated_flow_count": self.truncated_flow_count,
            "discarded_packet_positions": self.discarded_packet_positions,
            "feature_count": int(self.sequence_shape[1]),
            "flatten": self.flatten,
            "include_padding_indicator": self.include_padding_indicator,
            "padding_indicator_name": self.padding_indicator_name,
            "id_column": self.id_column,
            "pad_values": dict(self.pad_values),
            "normalization": None
            if self.normalization is None
            else {
                "mean": self.normalization.mean.tolist(),
                "std": self.normalization.std.tolist(),
                "feature_names": list(self.normalization.feature_names),
                "version": self.normalization.version,
            },
        }

    def _load_labels(self, series: pd.Series) -> np.ndarray:
        if series.isna().any():
            raise ValueError(f"Label column {self.label_column!r} contains missing values")

        # Numeric strings are numeric *labels*, not arbitrary categorical class
        # names. Decimal parses exact tokens before any conversion to np.int64:
        # pandas.to_numpy(dtype=int64) would silently truncate 1.9 and can
        # overflow large floating values. No float32 or guessed tolerance enters.
        parsed: list[Decimal | None] = []
        for value in series.tolist():
            token = str(value).strip()
            try:
                parsed.append(Decimal(token))
            except (InvalidOperation, ValueError):
                parsed.append(None)
        is_numeric = any(value is not None for value in parsed)
        if is_numeric:
            if any(value is None or not value.is_finite() for value in parsed):
                raise ValueError("Mixed/invalid numeric labels; expected finite integer values")
            assert all(value is not None for value in parsed)
            if any(value != value.to_integral_value() for value in parsed):
                raise ValueError("Fractional numeric labels cannot be truncated to integers")
            lower, upper = np.iinfo(np.int64).min, np.iinfo(np.int64).max
            if any(value < lower or value > upper for value in parsed):
                raise ValueError("Numeric labels exceed the signed int64 range")
            numeric_values = np.fromiter((int(value) for value in parsed), dtype=np.int64)
            unique = sorted(set(numeric_values.tolist()))
            inferred_binary = set(unique).issubset({0, 1})
            mode = "binary" if self.task_mode == "auto" and inferred_binary else self.task_mode
            if mode == "binary":
                self._validate_binary_numeric(numeric_values)
                self.label_mode = "binary"
                self.classes = ("0", "1")
                self.class_mapping = {"0": 0, "1": 1}
                return numeric_values
            if mode == "multiclass" or (self.task_mode == "auto" and not inferred_binary):
                if 0 not in unique:
                    raise ValueError("Multi-class numeric labels require benign class value 0")
                ordered = [0] + [value for value in unique if value != 0]
                mapping = {str(value): idx for idx, value in enumerate(ordered)}
                labels = np.asarray([mapping[str(value)] for value in numeric_values], dtype=np.int64)
                self.label_mode = "multiclass"
                self.classes = tuple(str(value) for value in ordered)
                self.class_mapping = mapping
                return labels
            raise ValueError(f"Unsupported label mode {self.task_mode!r}")

        values = series.astype(str).str.strip().to_numpy(dtype=object)
        if any(not value for value in values):
            raise ValueError("String labels cannot be empty")

        encoder = LabelEncoder()
        encoder.fit(values)
        encoder_classes = [str(value) for value in encoder.classes_.tolist()]
        if self.benign_string not in encoder_classes:
            raise ValueError(
                f"benign_string={self.benign_string!r} was not found in {self.label_column!r}. "
                "Benign must be explicitly present for AD/AC evaluation."
            )

        ordered = [self.benign_string] + sorted(
            value for value in encoder_classes if value != self.benign_string
        )
        mapping = {value: idx for idx, value in enumerate(ordered)}
        labels = np.asarray([mapping[str(value)] for value in values], dtype=np.int64)

        self.label_encoder = encoder
        self.label_mode = "binary" if len(ordered) == 2 else "multiclass"
        self.classes = tuple(ordered)
        self.class_mapping = dict(mapping)
        return labels

    @staticmethod
    def _validate_binary_numeric(values: np.ndarray) -> None:
        unique = set(np.unique(values).tolist())
        if not unique.issubset({0, 1}):
            raise ValueError(f"Binary labels must be 0/1; observed values: {sorted(unique)}")

    def _pad_sequences(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        parsed: dict[str, list[list[float]]] = {field: [] for field in self.fields}
        row_observed_lengths: list[int] = []
        declared_lengths: list[int | None] = []

        if self.require_explicit_normalization:
            # Materialize only the fixed20 prefix, but still parse/validate every stored value.
            # This avoids retaining all Python float lists until a second full pass.
            canonical = np.empty((len(frame), 20, len(self.fields)), dtype=np.float64)
            valid_mask = np.zeros((len(frame), 20), dtype=bool)
            for j, field in enumerate(self.fields):
                canonical[..., j] = float(self.pad_values.get(field, 0.0))

        for row_position, (row_index, row) in enumerate(frame.iterrows()):
            row_lengths: list[int] = []
            registered_values = []
            for feature_position, field in enumerate(self.fields):
                sequence = self._coerce_sequence(row[field], field=field, row_index=row_index,
                                                 registered=self.registration is not None)
                if self.registration is not None:
                    registered_values.append(sequence)
                if self.require_explicit_normalization:
                    prefix = sequence[:20]
                    canonical[row_position, :len(prefix), feature_position] = prefix
                else:
                    parsed[field].append(sequence)
                row_lengths.append(len(sequence))
            if len(set(row_lengths)) != 1:
                raise ValueError(
                    f"Inconsistent packet-array lengths at row {row_index}: "
                    f"{dict(zip(self.fields, row_lengths))}"
                )
            observed = row_lengths[0]
            if self.registration is not None:
                if not 1 <= observed <= 100:
                    raise ValueError(f'Registered stored packet count outside 1..100 at row {row_index}')
                try:
                    validate_clean_measurements(np.asarray(registered_values, dtype=np.float64).T)
                except ValueError as exc:
                    raise ValueError(f'Registered row {row_index}: {exc}') from exc
            row_observed_lengths.append(observed)
            if self.require_explicit_normalization:
                self.lengths[row_position] = min(observed, 20)
                valid_mask[row_position, :min(observed, 20)] = True
            if self.feat_pad_column in frame.columns:
                feat_pad = row[self.feat_pad_column]
                if pd.isna(feat_pad):
                    if self.strict_feat_pad:
                        raise ValueError(f"Missing {self.feat_pad_column} at row {row_index}")
                    declared_lengths.append(None)
                else:
                    if self.registration is not None and (isinstance(feat_pad, (bool, np.bool_)) or
                            not isinstance(feat_pad, (int, float, np.integer, np.floating))):
                        raise ValueError(f'Malformed registered FEAT_PAD at row {row_index}')
                    number = float(feat_pad)
                    if not np.isfinite(number) or number < 0 or number != np.rint(number):
                        raise ValueError(f"{self.feat_pad_column} must be an exact nonnegative integer at row {row_index}")
                    declared_width = observed + int(number)
                    if self.registration is not None and declared_width != 100:
                        raise ValueError(f'Registered FEAT_PAD source width must be 100 at row {row_index}')
                    declared_lengths.append(declared_width)
            else:
                declared_lengths.append(None)

        target_length = 20  # Never infer target topology from train, val or test.
        declarations = [n for n in declared_lengths if n is not None]
        if self.strict_feat_pad and declarations and len(set(declarations)) > 1:
            raise ValueError(
                f"Inconsistent {self.feat_pad_column} source sequence widths: "
                f"{sorted(set(declarations))}. The source padding declaration is not a packet count."
            )
        self.truncated_flow_count = int(sum(n > target_length for n in row_observed_lengths))
        self.discarded_packet_positions = int(sum(max(0, n - target_length) for n in row_observed_lengths))
        self.original_real_packet_counts_summary = {
            "zero": int(sum(n == 0 for n in row_observed_lengths)),
            "short": int(sum(0 < n < target_length for n in row_observed_lengths)),
            "exact": int(sum(n == target_length for n in row_observed_lengths)),
            "truncated": self.truncated_flow_count,
        }

        if self.require_explicit_normalization:
            return canonical, valid_mask

        canonical = np.empty((len(frame), target_length, len(self.fields)), dtype=np.float64)
        valid_mask = np.zeros((len(frame), target_length), dtype=bool)

        for row_idx in range(len(frame)):
            observed = row_observed_lengths[row_idx]
            declared = declared_lengths[row_idx]
            if observed > target_length and not self.truncate:
                raise ValueError(
                    f"Row {row_idx} has {observed} packets, exceeding configured max_length={target_length}"
                )
            valid_length = min(observed, target_length)
            valid_mask[row_idx, :valid_length] = True
            self.lengths[row_idx] = valid_length

            for feature_idx, field in enumerate(self.fields):
                values = parsed[field][row_idx]
                if len(values) > target_length:
                    values = values[:target_length]
                pad_value = float(self.pad_values.get(field, 0.0))
                padded = np.full(target_length, pad_value, dtype=np.float64)
                if values:
                    padded[: len(values)] = np.asarray(values, dtype=np.float64)
                canonical[row_idx, :, feature_idx] = padded

        return canonical, valid_mask

    @staticmethod
    def _coerce_sequence(value: Any, *, field: str, row_index: Any,
                         registered: bool = False) -> list[float]:
        if registered:
            # Registered Parquet contains actual numeric sequence elements, not
            # null columns, scalar substitutes, strings or Boolean measurements.
            if (not isinstance(value, (list, tuple, np.ndarray)) or
                    (isinstance(value, np.ndarray) and value.ndim != 1) or
                    any(isinstance(v, (bool, np.bool_)) or
                        not isinstance(v, (int, float, np.integer, np.floating)) for v in value)):
                raise ValueError(f'Malformed registered packet array {field!r} at row {row_index}')
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return []
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return []
            try:
                value = ast.literal_eval(text)
            except (SyntaxError, ValueError) as exc:
                raise ValueError(f"Cannot parse sequence field {field!r} at row {row_index}") from exc
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if not isinstance(value, (list, tuple)):
            scalar = float(value)
            if not np.isfinite(scalar):
                raise ValueError(f"Non-finite packet measurement in {field!r} at row {row_index}")
            return [scalar]
        try:
            numbers = [float(item) for item in value]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Non-numeric sequence value in field {field!r} at row {row_index}") from exc
        if not all(np.isfinite(numbers)):
            raise ValueError(f"Non-finite packet measurement in {field!r} at row {row_index}")
        return numbers

    @staticmethod
    def _load_normalization(path: Path | None) -> NormalizationStats | None:
        if path is None:
            return None
        if not path.exists():
            raise FileNotFoundError(f"Normalization file does not exist: {path}")
        suffix = path.suffix.lower()
        if suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
        elif suffix == ".npz":
            with np.load(path, allow_pickle=False) as data:
                payload = {
                    "mean": data["mean"].tolist(),
                    "std": data["std"].tolist(),
                    "feature_names": [str(value) for value in data["feature_names"].tolist()],
                    "version": str(data["version"].tolist()) if "version" in data else "1.0",
                }
        else:
            raise ValueError("normalization_path must point to .json or .npz")
        return NormalizationStats(
            mean=np.asarray(payload["mean"], dtype=np.float64),
            std=np.clip(np.asarray(payload["std"], dtype=np.float64), 1e-12, None),
            feature_names=tuple(str(value) for value in payload["feature_names"]),
            version=str(payload.get("version", "1.0")),
        )
