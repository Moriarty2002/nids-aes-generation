# Versioned experiment runs (scientific checkpoint contract)

One experiment is a persistent, reproducible collection of **independently trained**
seed-specific targets, authorized surrogates, optional clean-reference detectors,
and offline generators. All artifacts and individually timestamped command executions
reside beneath `experiment_dir`, normally `runs/experiment_<UTC>_<unique-id>/`.
There is **no** runtime `artifact_root`, automatic latest-run search, or fallback
to another seed's weights.

## Normal repeated-split protocol

`seeds: [1,2,3,4,5]` with null `seed_roles` means five coherent scientific
replicates, not 25 cross-product combinations. For every seed, its train,
validation, test memberships, frozen target, independently fitted surrogate, and
attack noise all use that replicate's seed. Attacks within the same replicate
share its target checkpoint and held-out sample identities. Optional explicit
role overrides retain specialized fixed-target attack-randomness experiments.
Changing the split without retraining matching classifiers is not permitted.

## Registered fixed-holdout protocol

Use the default `dataset=ciciomt2024` with absolute `CICIOMT2024_ROOT`.
Seeds 1–5 have committed group-disjoint train/validation/test membership and
training-only normalization in both layouts. Additional seeds require an explicit
external split receipt. A fixed registered split, for example seed 1, may be
shared across independently fitted target and surrogate artifacts; their actual
worker fitting seeds and artifact roles must be recorded separately.

This is a local grouped holdout of the accepted derivative corpus, not the official
CICIoMT2024 test protocol or proof of independent capture acquisitions. Training,
model operations and evaluation remain held. Eager resource capacity remains held.
The commands below are descriptive examples only, not authorization.

## Directory layout

```
runs/experiment_20261105_180000_ab12cd34/
  experiment_manifest.json                 # compact registry of sha256 identities
  splits/seed1.json                        # canonical membership and physical policy
  checkpoints/
    targets/lstm/none/seed1/nids.pt
    surrogates/jmila_surrogate/none/seed1/nids.pt
    targets/lstm/none/seed1/detector.pt     # only when fitted
    generators/transformer_gan/<variant>/seed1.pt
  executions/
    train_nids_lstm_.../resolved_config.json
    evaluate_attack_lstm_pgd_.../per_seed/...
```

The path is just a locator: the manifest records SHA-256 hashes; the training
checkpoint separately verifies source, transformation, normalization, class
mapping, model-state fingerprint, split membership and exact model topology.
Detector artifacts remain bound to the final target state. Generator artifacts
also check training membership, authorized surrogate and algorithm provenance.
Files use relative *registry* paths, so a complete experiment can be relocated
if its selected `experiment_dir` is updated. Referenced external dataset bytes
must still be available and hash-identical.

## Command sequence

The initial training command may use `experiment_dir=null` to create a unique
experiment under `runs/`. Its terminal JSON prints the selected directory.
All later commands must specify **exactly** that directory. Alternatively,
provide an unused explicit `experiment_dir` from the beginning:

```bash
EXPERIMENT=/absolute/path/runs/experiment_20261105_example
python src/main.py action=train_nids model=jmila_surrogate \
  'seeds=[1,2,3,4,5]' experiment_dir="$EXPERIMENT"
python src/main.py action=train_nids model=lstm \
  'seeds=[1,2,3,4,5]' experiment_dir="$EXPERIMENT"
python src/main.py action=evaluate_attack model=lstm attack=pgd \
  'seeds=[1,2,3,4,5]' experiment_dir="$EXPERIMENT"
python src/main.py action=evaluate_attack model=lstm attack=nids_constrained_pointwise \
  'seeds=[1,2,3,4,5]' experiment_dir="$EXPERIMENT"
```

Install/configure Hydra and the dataset reader and select the **same** real
source and physical schema in every command. Train offline generators with
`action=train_attack` before evaluating them. The complete matrix script
`src/scripts/run_matrix_benchmark.sh` creates or explicitly selects one
experiment directory for its dependency-ordered operations.

For smoke tests use `budget=smoke`; publication experiments require
method-specific `budget=research`, audited data provenance, fair matched
populations and uncertainty intervals. The new layout itself does not certify
published SOTA attack fidelity, capture independence or raw-PCAP constraints.

## Immutability, errors and migration

Finished model directories are committed from a same-filesystem temporary
staging directory and never overwritten. Generators use single-writer claims,
plugin atomic checkpoints and hash registration. Missing, changed, incomplete,
or unregistered checkpoints fail before target evaluation. Different targets or
split identities cannot silently share a seed record. Every execution has a
unique log directory and a success/failure registry entry. Use **a new
experiment directory** to retrain a previously published seed/architecture.

The old independent `artifact_root` paths are not valid inputs to the new
resolver. Existing checkpoint bytes need not be retrained *solely* for a path
change, but the framework intentionally provides no unsafe automatic import.
Historical results must remain with their old source revision; verified manual
migration of artifacts and provenance into a new manifest requires a separate
validated import tool. Never copy a file into a new experiment and claim it is
registered or scientifically comparable without verifying its original state.

The placeholder raw-capture extractors have been retired. Ordinary problem-space evaluation remains **held**; registered canonical clean inspection and independent offline evidence review are model-free.

A partially failed matrix may leave successfully committed, immutable seed
artifacts. Do not rerun the entire training matrix over those paths: run only
the missing seed/model cells or create a fresh experiment. The execution record
retains the failure and no incomplete artifact is trusted.

## Metric/split policy changes and experiment versions

A new `experiment_dir` is required for research training after introduction of
`support_aware_multiclass_v1` and `audited_class_coverage_v1`: the registry
binds the source revision and the training checkpoint binds the newly audited
split manifest and research budget. There is no silent conversion of a smoke
checkpoint or an old unaudited research split into a compatible artifact.
Retrain targets and authorized surrogates as necessary; detectors and offline
attack generators tied to changed fitted states or manifests must also be
refitted. Training with the same seed and unchanged data does not authorize
checkpoint reuse across experiment versions. Unchanged historical predictions
may be reanalyzed as separately versioned *descriptive* artifacts, not silently
relabeled research-certified results. See `evaluator/README_EVALUATION.md`.

## F2 learned-method revision (2026-11-11)

Fresh F2 generator identities are A2PM v5, NIDSGAN v2, TDTCE v3 and AMD-GAN v7.
Retrain with the current native YAML; no old generator state migration is provided.
Target/surrogate split/class/schema/normalizer identity remains authoritative.

AMD-GAN uses `evaluate_distribution_stress` for separate TSTR and packet Scenario
A–D diagnostics. Its per-record `generate` operation is unsupported. The owner
13-class named recipe, count scaling and report meanings are documented in
`attacks/README_ATTACKS.md`. Full research counts and training durations have not
been run for controlled acceptance. Transformer-GAN remains an excluded custom
placeholder. See archived method acceptance reports for method-local G1 evidence;
this does not certify overall G1 completion or genuine-data G2 efficacy.
