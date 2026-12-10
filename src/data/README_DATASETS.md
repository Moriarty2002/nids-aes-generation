# **README\_DATASETS**

This document defines the architecture, requirements, and invariants for datasets and problem-space adapters within the NIDS benchmarking framework. It serves as a guide for integrating new datasets while ensuring rigorous separation between raw data representations and machine learning features.

# **1\. Core Architecture & Philosophy**

The framework relies on a strict distinction between the problem space (raw packet captures and network topologies) and the feature space (mathematical representations fed into NIDS models). Datasets are responsible for parsing physical reality and safely traversing this boundary.

All registered datasets inherit from `BaseDataset` (see `data/base.py`).

## **Dual-Representation Mandate**

* **Raw (Problem Space):** The authoritative, immutable truth of network interactions. For curated CICIoMT2024, this is complete selected PCAP occurrence membership.  
* **Normalized (Feature Space):** The Float32 machine learning input derived exclusively from the raw space, shifted and scaled using fixed `NormalizationStats`.

**Crucially, physical adversarial changes (like those made by `ProblemSpaceAttack`) occur *before* the dataset transitions data into normalized features.**

## 2. Source and native representation contracts

The shared source is immutable physical records, stable sample identity, ordered membership, occupancy and provenance. Native representation is method-specific. DeepRed and Mirage use classic PCAP paths or `PcapFlow` records; TANTRA and the diagnostic dummy use `mapping-v1` TCP packet dictionaries. The latter schema has direction (explicitly designated endpoint, not inferred from canonical DIR), timestamp seconds, immutable byte payload, unsigned TCP seq/ack and flag string. Derived wire fields are forbidden in mapping-v1. Neither a feature row nor a target-flow slice supplies whole-context authority.

For registered CICIoMT2024, `Collection` opens pinned curated files in binary read mode, its locator arrays as read-only memory maps and SQLite as immutable/query-only. `RawSourceView` resolves ordered stable IDs to `SelectedFlow`, which streams complete membership (including suffixes) and compares the first20 canonical window to the registered physical64 row. `SelectedFlow.clean_input(method, endpoint=..., scratch_dir=...)` is bounded clean-format inspection only. It never writes a capture. Its independent frozen-sort scratch is an exclusive temporary directory under an explicit external directory (Linux default `TMPDIR` or `/tmp`); a resolved directory inside the registered root is rejected before creation. Whole-context authority remains HOLD. Existing source receipt and independent evidence APIs consume complete classic-PCAP bytes/records with record headers, clocks and provenance; mapping-only and path-only results remain physical HOLD. The verifier caps are 32 MiB/20,000 records, not truncation permissions. No new writer or candidate-to-model route is supplied.

Registered Parquet checks the full stored numeric arrays and First100 declaration without inferring protocol applicability. It rejects missing/scalar/nonfinite measurements, invalid occupied DIR, contradictory WIN/FLG pairs, and malformed lengths. Paired -1 is a permitted numeric sentinel, not proof of non-TCP protocol; protocol applicability is only checked against decoded registered records. Occupied TCP zeros and historical IPv6/ARP TTL zero are retained. Clean-window snapshots are byte-backed immutable arrays. The loaded population uses read-only views without an additional full-population copy; this is ordinary API protection, not an arbitrary-Python or concurrent-filesystem authentication boundary.

Both `SelectedFlow.canonical_window()` and the independent `ciciomt_evidence.source_view.canonical_window()` construct the same immutable `CanonicalWindow`. Its constructor checks the common `validate_clean_window` consistency contract and computes forward32 itself from supplied statistics; callers cannot supply an unrelated normalized array. The source-ledger helper rejects nonnumeric tokens and ragged masks rather than coercing them into measurements. Neither derives protocol from numeric sentinels. Statistics and applicability provenance must still be established by the caller and independent audit. The independent physical audit and numerical qualification remain separate authorities. The retired IPv4 packet-prefix dataset and aggregate extractor no longer provide a competing clean validation contract. `RuleSet.default()`, the generic gatekeeper, feature-space clipping/finalization and operational calibration eligibility retain their narrower active profile bounds; they are not substitutes for registered clean-reference validation. Legitimate occupied non-TCP WIN/FLG=-1, TCP FLG=256, and captured PL=1510 are valid canonical observations even when those operational profiles reject them. Protocol applicability is never inferred from these numbers. Production numerical compatibility remains HOLD.

The shared `capture.external_scratch` check is used by the selected-capture and registered independent review entry points. Both review wrappers accept `scratch_dir`; all frozen sorts receive the resolved external path. Defaults use the absolute existing `TMPDIR` or `/tmp`, never `tempfile`'s cached or probed directory. A scratch path inside any known registered root in the review batch or the configured `CICIOMT2024_ROOT` is held before sorting. The low-level frozen comparison requires an explicit path; callers without registered descriptors must supply storage outside their independently known source roots. No concurrent-filesystem or unknown-root certification is implied.

## 3. BaseDataset contract

`raw_arrays()` returns authoritative float64 physical features and labels; `normalized_arrays()` uses registered training-only statistics and the shared forward32 encoder for curated data. `sample_ids`, `group_ids`, `valid_mask` and ordered feature names bind the existing provenance interface. `raw_traffic` on the registered curated adapter is a lazy `RawSourceView`, not a list of native inputs. Other maintained CSV dataset contracts remain unchanged.

## 4. Representation constraints

Do not infer ownership from relative flow direction, inverse-normalize float32 into physical truth, or turn feature-level feasibility into physical candidate admission. Preserve full selected-flow membership and separate occupancy from applicability. No candidate conversion, training or scoring is authorized by source alignment.

## 5. Benchmark provenance and canonical normalization

Benchmark adapters MUST expose unique, stable `sample_ids`, a verifiable source `path`, and physical arrays that have **never** been quantized to float32. For captures with correlated flows, expose `group_ids` (for example a capture/session identifier) to enforce non-overlapping group splits. ID/group columns must not be model features. The manifest binds train/validation/test membership to source bytes, ordered IDs, labels, and feature schema.

Normalization is fitted exclusively on the manifest's training subset. The shared `encode_normalized32` converts authoritative float64 physical coordinates with stored float32 statistics using float64 intermediate arithmetic and one final float32 cast. Decoding a normalized float32 tensor cannot recreate physical authority. Evaluation selects only held-out test IDs.


## 6. Exact fixed-20 padding and capture grouping caveat

The active CICIoMT2024 adapter fixes `T=20` with first-real-packet prefix
truncation, preserving physical float64 source and explicit boolean packet
occupancy. The configured padding sentinels (`PL=0`, `IAT=0`, `DIR=-1`,
`WIN=-1`, `FLG=-1`, `TTL=0`) define padding where `valid_mask=False`; some values also occur in occupied packets (notably non-TCP WIN/FLG). The independent gatekeeper
rejects noncanonical padding and non-prefix occupancy. An optional appended
`FEAT_PAD_MASK` is 0.0 for real packets and 1.0 for padding; it cannot be
modified into a contradictory model feature. The accepted prospective dataset commits FEAT_PAD and conversation groups. Historical feature-only files do not acquire that linkage.
Do not invent grouping columns or certify capture-independent splits from
sample-ID isolation or equal RNG seeds.


## Versioned experiment storage

Training and evaluation artifacts now use the same explicit `experiment_dir` and
seed-specific immutable checkpoint registry. See `src/EXPERIMENT_RUNS.md`.
This storage change does not alter the dataset physical representation,
model mathematics, admission constraints, or reported benchmark denominators.

## Auditable research partitions and class support

`core/provenance.py` now stores the **actual** first (test) and second
(validation) splitting algorithms, the requested fractions, a research/smoke
policy identifier and per-class train/validation/test counts in the immutable
manifest. `budget=research` requires nonempty support for all declared classes
in all three partitions. An unstratifiable ordinary research split or grouped
split with incomplete class coverage fails rather than silently substituting a
random row split. Smoke may use a *recorded* `random_fallback` for small tests,
but must retain every training class. Group splitting is never bypassed to
satisfy class coverage. Verified group identifiers, where actually supplied,
must not overlap between partitions. Sample-ID separation does not certify
capture/session independence.

The test partition is identified by the trained target's split manifest, not
resampled independently by attack evaluators. Research evaluation uses its
full partition; a smaller smoke selection is explicitly diagnostic. Exact
source, transformation, label and group identities remain bound by existing
checkpoint and manifest hashes, including the first-20-real-packets policy.

## Registered curated source

Use `dataset=ciciomt2024` with an absolute `CICIOMT2024_ROOT`, and a configured `seed_roles.split` (null follows the worker seed; 1–5 are the default qualified seeds). For model-free library access instantiate `SequenceParquetDataset` with the configuration params and explicit `flatten`. The independent registration binds dataset, Parquet, collection, selection registry, index, both layouts' split manifests and training-only statistics. Qualified memberships are reused byte-for-byte; additional seeds use the same audited splitter once, outside experimental workflows. `dataset.raw_traffic.select(indices)` returns an ordered view; `by_id(id)` resolves a selected sample, and `iter_records()` streams all occurrences across shards, including suffix beyond first100. Complete consumption verifies extent and count. `canonical_window()` independently derives and compares physical64/occupancy and forward32 first20, using the verified repository-local decoder. Close the dataset or source view with a context manager; all subsets share one handle. The first access hashes the index/selection files, and each required shard is verified before random reads. This is bounded-memory, not bounded total verification I/O. The original source archives are not read.

Before releasing the population feature cache, an ordered selected view can bind its existing physical64 rows, Boolean occupancy and stable IDs with `bind_reference`. Only per-row digests are retained by the view. `canonical_window()` then re-extracts the selected source and checks that commitment after release.

`SelectedFlow.clean_input(method, endpoint=...)` prepares a bounded clean-format representation and its occurrence/experiment evidence. The endpoint must be separately stipulated; it is not proof of ownership. Classic-PCAP capture limits and exact original header/record correspondence are enforced. The mapping view is not a physical candidate. `native_input(method)` remains the denied operational interface. The independent `build_source_view` interface requires explicitly pinned statistics; current evaluator evidence review requires registered source descriptors for fixture clean/no-op checks, with committed split and training-only normalization. Neither the clean view nor bounded evidence review establishes complete production context authority or real admission. Actual training, native generation, scoring, production numerical compatibility and P7 remain held. Eager feature loading remains `HOLD_RESOURCE_CAPACITY`.


### Additional split seeds (model-free preparation)

Additional nonnegative integer seeds must leave room for `seed + 1` in the
splitter's uint32 domain. They use the existing audited two-step group shuffle
(20% test, 20% of the remainder validation) with disjoint conversation groups,
complete class support, exact population partitioning and approved size/group
support checks. A rejected seed is not silently retried or replaced. Seeds 1–5
always reuse the independently qualified artifacts; the accepted data and its
manifests are never changed.

For a separately authorized preparation, use the existing library adapter with
the curated schema configuration, `split_seed=<seed>`, `flatten=False`,
`split_artifact_root=<absolute external directory>` and `prepare_split=True`.
This requires materializing the feature rows and may require final-machine
resources; it is not part of bounded laptop qualification. The adapter verifies
accepted identity against the frozen seed-1 manifest, creates membership once,
fits statistics on training occupancy only using the existing fitter, and writes
both layout manifests and statistics. The last file is `receipt.json`, containing
dataset identity, library versions, membership and artifact SHA-256 commitments.
Its SHA-256 is available as `dataset.registration.receipt_sha256`. Record that
hash in the experiment configuration shared by both branches. A partially
written or existing directory cannot be overwritten by preparation. This is a
new seed-specific artifact, **not** an independently qualified production release.

For consumption use `prepare_split=False` (default), the same external root and
`split_receipts={"<seed>": "<receipt SHA-256>"}`. For Hydra, supply the root and
mapping through `dataset.params.split_artifact_root` and
`dataset.params.split_receipts` (one entry per extra seed); all experimental
branches must use identical receipt commitments. Existing seed roles remain
configurable. The common provenance functions return/verify the committed
membership, and registered data exposes only its committed normalization.
No attack or model operation is released by preparing or consuming a receipt.
