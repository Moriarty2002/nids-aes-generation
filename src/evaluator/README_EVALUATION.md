# **README\_EVALUATION**

This document outlines the architecture, invariants, and execution flows for the evaluation engine within the NIDS benchmarking framework. It ensures strict independence between attack generation, physical constraint validation, and target evaluation.

# **1\. The Evaluation Engine Lifecycle**

The EvaluationEngine (evaluator/engine.py) orchestrates the evaluation of generated traffic without leaking target-model gradients, state, or information back to the attack plugin. It strictly enforces the dual-representation mandate.

## **Flow of Execution**

1. **Clean Target Inference:** The engine predicts on the clean normalized target input before any attacks run.  
2. **Adversarial Generation:** The `BaseAttack` (`FeatureSpaceAttack` or `ProblemSpaceAttack`) generates adversarial traffic using a potentially normalized surrogate model, *never* the target directly.  
3. **Dual-Representation Output:** The attack MUST yield an `AttackResult` containing BOTH the perturbed target-normalized float32 vectors (`adversarial`) AND the exact unnormalized float64 bytes/features (`authoritative_physical`).  
4. **Target Restoration:** For feature-space attacks, the framework in-place restores victim packets, immutable features (like `DIR` and `FLG`), and padding from the clean source physical reference to the generated adversarial physical reference.  
5. **Physical-Space Gatekeeper Validation:** The `UniversalConstraintGatekeeper` validates the physical feasibility of the attack.  
   * It expects the `authoritative_physical` Float64 candidate, NOT the ML-normalized vectors.  
   * It implicitly validates that passing `authoritative_physical` through `encode_normalized32` yields bit-exact equivalence to the target-space `adversarial` Float32 candidate.  
6. **Detector Scoring (Optional):** If a secondary defense detector is configured, it scores both the clean and adversarial normalized arrays.  
7. **Final Scoring:** The target model predicts on the validated, conditionally-restored adversarial inputs, producing metrics strictly segregated from the attack's internal `success_mask`.

# **2\. Evaluation Metrics**

Metrics are compiled and output as dictionaries (with seeds correctly separated) before being JSON serialized.

* **Attack Success Rate (ASR):** Only computed over samples where the *baseline* model was originally correct, AND the *adversarial* label matches the targeted/benign label. Evasion from a non-target malicious class to another non-target malicious class does *not* constitute success.  
* **Realizability Rate:** The percentage of generated adversarial samples accepted by the `UniversalConstraintGatekeeper`.  
* **Queries:** The number of forward passes against the local surrogate model per sample. (Target model queries are strictly prohibited during generation).

# **3\. Orchestration & Multiprocessing (`workflow.py` / `main.py`)**

The pipeline runs across distinct modes (`action`):

* `train_nids`: Trains the base model cleanly using standard or adversarial training loops.  
* `evaluate_attack`: Spawns the `EvaluationEngine` workflow loop.

All random seeds are fixed and globally synchronized across workers using `orchestrator/runner.py`. Output directories explicitly contain frozen hydra configurations and output `summary.json`.

# **4\. agent\_directives**

The following directives MUST be strictly followed by any LLM or AI agent evaluating models or implementing attack algorithms in this repository:

1. **Target Oracle Prohibition:** When implementing an attack's generator, you MUST NOT instantiate or query the evaluation Target Model. All optimization must occur on the passed `surrogate` (if enabled) or remain zero-query/black-box.  
2. **Gatekeeper Bypasses Forbidden:** You MUST NOT tamper with the `UniversalConstraintGatekeeper`. You MUST NOT disable `strict_constraints` inside the engine unless specifically directed by the top-level benchmark configuration.  
3. **True Positive Rate Preservation:** ASR MUST only be counted on flows that were initially predicted correctly by the clean baseline. Evasion metrics must not be inflated by adding samples the model would have misclassified anyway.  
4. **Physical Float64 Authority:** Your attack's `authoritative_physical` return value MUST be the pristine `Float64` tensor of physical reality. You MUST NOT apply the model's normalizer backward to fake this tensor. The gatekeeper will reject inputs that lack byte-for-byte encoding alignment.


# 5. Scientific protocol v2: held-out and realizable outcomes

Final evaluation MUST load the target checkpoint's split manifest and select only the identified test partition; no attack optimizer, discriminator, normalization fit, or detector fit may consume test samples. The evaluation engine keeps float64 physical truth and verifies the exact float32 model encoding by bit pattern.

In the default `strict_constraints: true` mode, invalid adversarial candidates receive neither target inference nor adversarial detector scoring. Primary `asr` is **feasible evasion successes divided by every eligible initially-correct non-target attempt**, including rejected attempts as failures. `asr_conditional_on_feasibility` has a different denominator and is undefined when none are feasible. In diagnostic non-strict mode, `asr_unconstrained_diagnostic` is reported separately; it is not a physically realizable ASR. Detector AUROC is a matched clean/feasible-adversarial comparison.

Transfer attack generation can bind only an independently fitted surrogate. Model-independent generation binds no model. White-box target access is not enabled in this protocol. Ordinary problem-space generation and scoring are held before model access. The retired placeholder extractor route is absent. Independent model-free evidence review retains occurrence/context, authorization and numerical checks; a native mutator's intrinsic claim does not establish physical acceptance.


## 6. Independent final hard budget and canonical occupancy admission

For hard-bounded feature attacks, **physical feasibility**, **bit-exact
physical-to-model float32 synchronization**, **canonical padded prefix
occupancy**, and **final attack-budget compliance** are separate necessary
conditions. Finalization may alter the mathematical epsilon after lattice
snapping or protection restoration; `UniversalConstraintGatekeeper` checks
`FinalAttackBudget` after those steps, in the optimization domain defined by
its independently authorized surrogate/attack normalization. `linf` and global
`l2` have different semantics. The checker forward-encodes physical float64;
it never reconstructs pristine physical values from normalized float32.

A Boolean `(N,T)` occupancy mask must be a contiguous real-packet prefix.
Every `False` position must match the exact per-feature physical padding
sentinels, including signed zeros. The optional materialized occupancy
indicator has 0.0 on real rows and 1.0 on padded rows. Both flattened
`(N,T*F)` and sequence `(N,T,F)` paths are checked. This requirement also
protects flattened classifiers that do not consume `valid_mask` directly.
No adversarial target or detector call is made for independently rejected
candidates in strict mode. Full-test defended classification, accepted-only
paired classification, feasible ASR and conditional ASR retain their distinct
populations and denominators.

Undefined numerical rates remain `NaN` in Python arrays/statistical processing;
JSON outputs (`workflow/io.py`, `main.py`, `scripts/paired_compare.py`) encode
them as standards-compliant `null` with their existing eligible/accepted
counts, not a spurious rate of zero. Paired evaluation requires identical
protocol-version fields so older runs without these stricter admission rules
cannot be silently mixed with new results.

## Oracle-query ledger and repeated experiments

`EvaluationEngine` meters surrogate generation independently of final-model
clean, scored adversarial, and detector operations. All metrics expose
`*_calls` and `*_records` with gradients in a separate category. A batched
model call of B examples costs one call and B record evaluations. No rejected
adversarial candidate is sent to the target/detector in strict mode. This
query-accounting contract is part of the paired-report protocol; older runs
without its version cannot be compared as if budgets were equal.

Use `seed_roles.split`, `seed_roles.target`, and `seed_roles.surrogate` to bind
fixed trained artifacts across repeated attack seeds (`seeds: [...]`).
`seed_roles.attack: null` derives a distinct attack seed from each worker.
`evaluation.sample_selection_seed` ensures `max_samples` selects exactly the
same ordered test IDs across attack replicates. Detector artifacts remain
bound to the exact frozen target model and training split.

Do not interpret five attack seeds against one target as five independently
trained target models. For target-variance uncertainty use multiple target
checkpoints with repeated attack replicates per target, and aggregate using a
proper hierarchical / clustered analysis. Comparable-budget IDs still require
manual methodology-based verification, not merely numeric equality.


## Versioned experiment storage

Training and evaluation artifacts now use the same explicit `experiment_dir` and
seed-specific immutable checkpoint registry. See `src/EXPERIMENT_RUNS.md`.
This storage change does not alter the dataset physical representation,
model mathematics, admission constraints, or reported benchmark denominators.

## Research metric protocol: support-aware multiclass v1

`classification_metric_policy_version: support_aware_multiclass_v1` distinguishes
**ground-truth support** from erroneous predictions of absent classes. This
correctly handles a classifier predicting class 12 even when no class-12
record occurs in a particular evaluation population; it is not evidence of a
class-ID mapping error when class 12 belongs to the checkpoint's schema.
Predictions outside that schema are errors, not metrics to ignore.

Every full-test and accepted-subset population has its **own** ground-truth
support, prediction counts, true-positive counts, undefined-per-class recalls,
one-vs-rest FPRs, schema-completeness and predicted-only class identifiers in
`class_support_by_population` of each seed's evaluation JSON. Flat numeric
support counts are also exposed in `metrics`. Undefined numeric quantities
remain `NaN` internally and `null` in JSON. In particular:

- `balanced_accuracy`, `dr`, `gmean`, and `f1_macro` use **only classes present
  in that metric population's ground truth**. A supported class with no correct
  predictions contributes a genuine zero. An unsupported class does not.
- `f1_macro_observed_support` explicitly names this convention.
  `f1_macro_full_schema`, `dr_full_schema`, and `gmean_full_schema` are **undefined**
  unless every declared class has positive true-label support. Reported
  complete-schema values must never be inferred from accepted-only subsets.
- `far` remains *macro one-vs-rest* false-positive rate across classes with a
  nonempty negative group; it is not necessarily the NIDS benign false-alarm
  rate. `benign_false_alarm_rate` separately measures false alerts on true
  benign records (class 0), and is undefined without benign support.
- A zero eligible ASR denominator is undefined. An eligible population with
  zero successful evasions has ASR **exactly zero**. Rejected candidates remain
  failures in the engine's original strict feasible-ASR denominator.
- No detector, target, packet-feasibility, physical-distance, or oracle-query
  protocol is modified by these metric definitions.

For research (`budget=research`), `evaluation.max_samples` must be `null`:
all IDs in the checkpoint's test manifest are evaluated. The split must carry
an audited research policy with successful stratification (or verified group
membership) and positive train/validation/test support for every declared
class. The precise split algorithm and all support counts are recorded in
`split_manifest.json`; an impossible stratified/group split is an explicit
error, not a random fallback. Smoke diagnostics keep their documented
fallback but must still have all training classes. Research evaluation rejects
smoke-trained target/surrogate checkpoints. A short smoke execution cannot be
relabelled as a complete research result by changing the budget flag.

For fair attack comparisons, all attacks within a seed must share target
checkpoint, exact held-out IDs, class schema, threat definition, target
isolation, and a methodologically validated comparable budget. For defenses,
show both clean full-test and defended outcomes, since eligible ASR populations
may differ. Repeated splits of the same corpus are **dependent observations**:
the paired-report CLI retains descriptive across-seed deltas but deliberately
withholds a nominal 95% Student-t CI across potentially overlapping splits.
Conditional within-seed cluster intervals require at least two declared groups
and independently verified real capture/session group semantics before they
can support research inference. No group identity is invented.

A change in any of these metric definitions increments the paired-report
protocol. Prior results must not be silently pooled. Missing class support in
an accepted-only subset is expected and is not itself a split failure.

The real CICIoMT2024 `FEAT_PAD` conventions, capture grouping, Hydra/Parquet
runtime and research-budget attack fidelity still require independent
validation against genuine source records. The historical placeholder preprocessing route has been retired; the canonical clean/reference and independent offline evidence interfaces remain model-free.

## Research-integrity update: inferential statistics and diagnostic strictness

See the preserved scientific-integrity report in the historical research archive. All normal runs use strict admission.
An explicit `evaluation.strict_constraints=false` is still available for
NON-STRICT DIAGNOSTIC scoring and is visibly labeled as non-SOTA evidence.

Ordinary multi-seed summaries report mean, SD and finite replicate n, but not
an unsupported Student-t interval or signed-rank significance over overlapping
repeated corpus splits. The low-level Student-t and paired Wilcoxon methods are
retained for at least five externally documented *independent acquisitions*,
with distinct verifiable source hashes and matching pairs. Inferential outputs
are expressly conditional on their source-independent acquisition evidence.
The optional paired CLI evidence manifest is documented in
the historical scientific-integrity report. No experimental seed integer or identical
checkpoint alone certifies statistical independence.


## Focused comparison and statistical inference (2026-11-06 patch)

`src/scripts/paired_compare.py LEFT RIGHT --mode attack` retains strict attack
pairing: same target weights, clean predictions, selected held-out IDs, class
schema, authorized surrogate, threat model and declared comparable budget.

`--mode defense` is a **lightweight defense-impact comparison**, not a new
training workflow. It permits different frozen target weights and different
clean predictions, but requires the same target architecture **and model
hyperparameters**, split/test IDs, physical/class schema, evaluation attack,
authorized surrogate, access policy, mathematical budget and protocol. It
reports both arms' clean and full-test constraint-gated accuracy, their paired
changes, and the separate eligible/accepted denominators and feasible ASR for
each defense. This accounts for different initially correct malicious records.
Detector AUROC remains a distinct detection statistic; it is **not** imputed
as defended classification accuracy. Comparing PGD-AT against TRADES requires
independently fitted checkpoints on the *same seed's training split*; it does
not reuse one defense's adversarial predictions as the other's.

An explicitly non-strict comparison is a **descriptive diagnostic**, even if
its scored mask contains rejected candidates. Only accepted outcomes contribute
to the displayed feasible-ASR count; non-strict results never produce a
certified SOTA p-value. Strict comparisons still reject any scored/accepted
mask disagreement.

Default repeated-split inference remains descriptive: means, standard
deviations, counts and paired differences are reported with undefined p-values
and CIs. Independently acquired sources (with source SHA-256 matching *every*
result row, separate collection units and external evidence) can use the
existing conditional paired Wilcoxon and Student-t summaries. Having different
seed integers or file hashes alone does not prove capture independence.

The optional `--resampled-splits-dir EXPERIMENT/splits` enables the **approximate
Nadeau--Bengio corrected repeated-holdout t-test**, for a different question:
paired outcomes across >=5 random, *ungrouped*, overlapping train/test
partitions of the **same corpus**. The reporter verifies the registered split
file bytes, same full corpus membership, source transformation, fixed train/test
sizes, distinct test selections, and exact full-test IDs. Strict research
runs only. Its standard error uses

`SE = SD(differences) * sqrt(1/n_splits + n_test/n_train)`.

This correction addresses covariance from overlapping training/test samples
approximately, not arbitrary capture dependence; its CI/p-value is labeled
conditional on an IID source-corpus and random-holdout design. It cannot certify
out-of-distribution IoMT captures, grouped splits, class heterogeneity, or
multiple-testing families. Other repeated-split designs must remain descriptive
until a justified inferential procedure is implemented. Independent-acquisition
and corrected-holdout inference modes are mutually exclusive; the default is
neither. For many pairwise defense/attack hypotheses, apply a prespecified
Holm/Bonferroni correction across the entire comparison family, not just within
one isolated two-run report. The existing low-level `holm_adjust()` is available.

Paper context: E. A. Winanto & M. Y. Idris, *Adversarial Robustness of Deep
Learning-Based Intrusion Detection Systems* (IEEE Access, 2026), section VII-H.
It recommends repeated runs, paired statistical tests, CIs and effect sizes,
but does not establish independence of overlapping resamples. This framework
explicitly records what inference each experiment supports.

## Read-only automatic native-configuration comparison (2026-11-06)

After successful, registered **research** (`strict_constraints=true`, full held-out test)
evaluations in one explicit `experiment_dir`, run:

```bash
PYTHONPATH=src python src/scripts/native_recipe_report.py \
  --experiment-dir /abs/runs/experiment_X --discover --mode all \
  --seeds 1 2 3 4 5 --out /abs/runs/reports/experiment_X/native_comparison.json
```

For an explicitly selected attack reference, add `--reference pgd`; for an
ambiguous defense baseline use explicit `--run clean=RUN ... --run trades=RUN`
and `--mode defense --reference clean`. Existing explicit `--run pgd=RUN
--run fgsm=RUN` and `summarize_native_runs()` remain supported for completed
registered executions. Run discovery never searches outside the supplied
experiment, selects uncompleted/smoke results, or silently chooses a duplicate
execution. If two completed logical arms conflict, supply explicit `--run`.

The output JSON contains `attack_groups`, `defense_groups`, `skipped_groups`,
`inference` (descriptive, `p_value=null`, `ci95=null`), and per-seed source/
checkpoint/role/strict-policy identity. Each group records the explicit
reference, per-arm per-seed outcomes, complete evaluator scalar metrics,
per-population class support when available, ASR and acceptance numerators/
denominators, native mathematical budgets, query and gradient operations,
physical distances and costs, descriptive mean/sample SD/n, and finite
matched-seed deltas. The reporter additionally writes `attack_per_seed.csv`,
`attack_summary.csv`, `defense_per_seed.csv`, `defense_summary.csv` for modes
that exist, and `comparison_summary.md`. CSVs contain a declared subset of
fields; JSON is definitive. Outputs must live **outside** the experiment tree.

Attack comparisons require identical frozen targets **within each worker
seed**, but native attack budgets and query allowances may differ. Defense
comparisons hold the attack and split fixed while allowing separate trained
targets; each target retains its own eligible ASR denominator. Mahalanobis
`detection_auroc` is an auxiliary detector score, not classifier blocking,
corrected classification accuracy, or an attack mitigation decision. The
report does not invoke any model, retrain, reevaluate, run new statistical
inference or certify primary-paper SOTA fidelity. Overlapping seeds are
**not** independent acquisition units.

The optional shell hook `AUTO_COMPARE=1 BUDGET_PROFILE=research` runs
`--discover --mode attack` **after** the existing matrix succeeds; its default
is off. It accepts `AUTO_COMPARE_REFERENCE=pgd` and writes a sibling `reports/`
directory. It does not run on smoke, train defenses, or invalidate completed
science executions if reporting is unavailable.

Editing this source tree changes immutable source revision identity: an old
experiment is not silently migratable to a newly trained workflow version.
Read-only analysis of the old registered outputs need not change old model
weights, but a future fresh research campaign must create its own registered
experiment and train/register its artifacts under the new source revision.
Hydra, Parquet, CUDA, full multi-seed real captures, and primary-attack
paper fidelity require separate empirical verification.

## Reporting completion: full-test operational binary NIDS metrics (2026-11-07)

`src/scripts/native_recipe_report.py` remains **read-only** and retains its
registered, completed **strict research** admission rules, existing CLI,
`summarize_native_runs()`/`summarize_comparisons()` JSON contracts, and the
four `attack|defense_{per_seed|summary}.csv` names. The reporter accepts a
relocated intact experiment, but never trains, infers, scores rejected attacks,
loads checkpoints, or modifies recorded experiment artifacts. Put `--out`
outside the immutable `experiment_dir`. For example:

```bash
PYTHONPATH=src python src/scripts/native_recipe_report.py \
  --experiment-dir /abs/runs/experiment_X --discover --mode all \
  --reference pgd --seeds 1 2 3 4 5 \
  --out /abs/runs/reports/experiment_X/native_comparison.json
```

An explicitly supplied `--reference` MUST name at least one **emitted**
compatible comparison arm; a typo raises an error with available labels.
With `--mode all` and several groups, the specified reference is applied to
its matching groups and other groups can use only their documented,
unambiguous PGD/clean-no-detector defaults. Ambiguous baselines fail;
nothing silently uses the first/latest run or an arm in a skipped group.
Markdown now shows finite matched-seed signed deltas, mean ± **sample** SD,
actual finite `n`, eligible and accepted support, clean/gated accuracy/MCC/
macro-F1, independent surrogate **inference records vs gradient-forward
records**, and successful physical float64 L0/L2/Linf when saved. The legacy
`mean_l*` aliases describe the **accepted** population, not the successful
subset. Native norm/epsilon/query/training limits remain per-arm and are **not**
made equal. Comparisons are among **recipes**, not intrinsically equal-resource
algorithm strengths. CSV/JSON still expose full recorded query/provenance fields.

The reporting layer additionally derives eight fields, **without re-evaluation**,
from existing matched `true_labels`, `clean_predictions`, and
`constraint_gated_defended_predictions` for the **entire held-out test**:

- `full_test_malicious_support` and `full_test_benign_support` (integer counts);
- `full_test_clean_malicious_detection_rate` and
  `full_test_clean_malicious_false_negative_rate`;
- `full_test_constraint_gated_defended_malicious_detection_rate` and
  `full_test_constraint_gated_defended_malicious_false_negative_rate`;
- `full_test_clean_to_gated_accuracy_drop` and
  `full_test_clean_to_gated_mcc_drop`.

The producer stores the configured **benign class** as
`protocol.target_label` (from `evaluation.benign_label`, ordinarily `0`);
this is NOT the arbitrary targeted objective of a plugin. The reporter checks
this recorded benign-label/config contract. For true malicious samples
(`y_true != benign`), **binary malicious DR** is the fraction predicted as
*any* non-benign class; binary **FNR** is the fraction predicted benign.
Both have `full_test_malicious_support` as denominator. A true family `1`
predicted as family `2` is a binary malicious detection but an **incorrect
multiclass family prediction** and **not** a successful benign evasion.
Do not confuse binary DR with existing class-family macro `dr`, benign
false-alarm rate (`full_test_*_benign_false_alarm_rate`), conditional ASR,
or feasible benign-evasion ASR. Missing class support yields JSON `null`
(and blank CSV), not 0. The full-test benign FAR is likewise undefined if
there is no genuinely benign ground truth in the relevant population.

Accuracy gap is **clean accuracy minus full-test constraint-gated attacked
accuracy**; MCC gap is **saved clean MCC minus saved gated MCC** and remains
`null` if either input is missing/nonfinite (MCC is never recomputed here).
Positive values signify a decrease. These are full-test matched classification
**policies**: independently rejected adversarial candidates keep the frozen
model's clean prediction. They are **not** all-perturbations adversarial
classification and do not imply certified robustness. Keep the evaluator's
`full_test_clean`, `full_test_constraint_gated_defended`,
`accepted_subset_clean` and `accepted_subset_adversarial` distinct. Support,
ASR, and query ledgers continue to use their original definitions and saved
metric-policy version. The new scalar fields appear under
`derived_operational_metrics`, as additive per-seed keys, in machine-readable
JSON, the existing CSV rows and finite-seed aggregation. Descriptive paired
operational deltas are exposed for matched defense **arms**, whose trained
targets may differ and therefore have *distinct* initially-correct ASR
eligibility denominators. Do not interpret across-target ΔASR as a common
record-level success rate.

Mahalanobis `detection_auroc` discriminates **matched accepted**
clean/adversarial detector scores. It has **no threshold, interception,
blocking or classifier relabeling** in this framework; a detector-only
comparison cannot claim improved classifier accuracy or ASR as a deployed
defense. An optional empirical `TPR@clean-FPR<=5%` diagnostic was **deferred**:
it would be a matched-accepted score-contrast ROC point, *not* an operational
benign deployment false-alarm measurement. No classifier ROC/PR-AUC or ECE can
be derived from these saved hard labels. The existing `adveoc` is a weighted
error-rate **proxy** (`c_fp*FPR + c_fn*FNR`), **not** the Winanto–Idris
IEEE Access (2026) Eq. (12) deployment-prior/compute-cost expected value;
priors and actual inference/deployment cost have not been measured.

Inferential results remain **descriptive**, with `p_value=null`, `ci95=null`,
finite-seed `n` and sample SD unless independently acquired unit evidence and
an appropriate predeclared statistical design are supplied. Repeated random
splits from the same corpus do not independently justify Student-t, Wilcoxon,
McNemar or multiplicity testing. Genuine CICIoMT2024 Parquet/Hydra/CUDA,
independent captures, primary-study attack fidelity and full research-budget
five-seed runs require separate empirical validation; synthetic tests cannot
certify SOTA effectiveness or real-PCAP protocol feasibility.

**Migration:** only reporter/tests/documentation change; existing target,
surrogate, generator and detector weights **need no mathematical retraining**
for these descriptive additions, and completed registered results can be
reported read-only. However a modified `src/` tree changes the immutable
workflow source fingerprint. New training/evaluation commands must begin
with a **new versioned experiment and registered artifacts** under that
revision; do not bypass registry/source checks or write into prior experiments.

## Truthful terminal progress and per-seed logs (2026-11-09)

Set `progress=auto` (default), `progress=on`, or `progress=off` in `src/main.py`
Hydra overrides, or `PROGRESS=auto|on|off` in `run_matrix_benchmark.sh`.
With progress enabled, **only the parent process renders the terminal**:
interactive terminals use one reusable `tqdm` stage bar per active seed plus
an explicitly labeled *completed seed jobs* counter; redirected/non-TTY
execution uses compact phase-entry and approximately 30-second milestone
lines with no ANSI animation. Workers write full timestamped stage, epoch and
failure details to `executions/<execution-id>/logs/seed_<seed>.log`, with the
parent's log in `logs/orchestrator.log`. `progress=off` disables status snapshots
and the live renderer, **not file logging or scientific measurements**.

The replaceable `logs/progress_seed_<seed>.json` snapshots are **observational
only**, not registered research results or model checkpoints. They report real
completed **training optimizer minibatches**, **validation minibatches**,
**clean inference flows** and **fully generated, independently gated and
permissibly scored evaluation flows**. The stage counters reset on phase
changes; they do *not* estimate end-to-end runtime. Dataset loading, sklearn
`.fit()`, detector fitting, model/checkpoint publication, and offline generator
training without a universal callback have **unknown totals**. Their display is elapsed stage activity, with no
made-up percent. Early stopping ends training with its actual completed epoch.
Status write/read errors may suppress only the UI, never invalidate a scientific
execution. The parent names the failed seed and corresponding log path.

The shell matrix now prints actual *command* counts and labels (surrogate,
target, offline generator, evaluation). A command fraction is **not** an
estimate of training wall-clock progress. The existing optional `AUTO_COMPARE`
report remains post-research and read-only; its failure does not invalidate
completed evaluation artifacts. The older `paired_compare.py` remains an
optional equal-budget diagnostic, **not the publication-native comparison
path**; its zero-eligible strict scored-mask admission check remains a known
limitation. Use the registered `native_recipe_report.py` for the documented
native-configuration descriptive research analysis.

The CICIoMT2024 evaluation entrypoint additionally rejects a configured
`evaluation.benign_label` other than the adapter's encoded benign class 0
before any frozen-target scoring. No classifier labeling or metric equations
have been changed. Progress callbacks cannot receive a target, surrogate or
packet arrays and do not invoke any model or detector. This revision changes
the immutable source fingerprint: new training/evaluation work requires a new
versioned `experiment_dir` and newly registered artifacts even though existing
weights do not *mathematically* require retraining for observability alone.
Real Hydra/PyArrow ingestion, CUDA throughput and full research-budget efficacy
remain outside synthetic progress test certification.


## Registered multi-layer Lee detector (canonical v3)

The legacy single-layer `mahalanobis` detector remains a separate score/AUROC
baseline. To use `mahalanobis_multilayer_val_calibrated`, first register an
independently fitted target and surrogate with the same train/validation/test
split, then run `action=calibrate_detector detector=lee_multilayer` in the
fresh versioned experiment. The canonical profile requires
`accepted_pairs_v2`, `hard_linf_budget_aware_v1`,
`all_registered_classes_descriptive_v1`, and source-normalized epsilon `.01`.
The producer is targeted-benign FGSM on the explicit registered surrogate;
ordinary evaluation `attack` configuration does not select it.

Full clean TRAIN admission and per-class VAL structural support precede model
work. Every registered VAL ID is attempted once, including invalid rows and
failed attempts, with per-ID source inference/gradient and plugin-query costs.
Only independent clean/gate admissions with numerical physical64, source32,
and target32 changes enter the ordered accepted set A. The same A IDs, native
labels, and masks supply clean negatives and adversarial positives. Rejected
rows and unchanged clean fallbacks cannot be adversarial positives. Membership
does not depend on classifier evasion or detector scores. Benign-class pairs
are construction controls. All registered classes need a usable pair; that is
descriptive coverage, not statistical adequacy.

After A is fixed, the workflow fits clean-TRAIN Gaussian layer models and the
original logistic combination on A alone. Full T/V/H identities, full V versus
A hashes, content/mask evidence, both model/normalizer identities, policies and
complete costs bind immutable schema-v3 publication at the existing `detector.pt`.
The core, registry publisher, evaluator and preflight validate the same contract.
V2 states and old/partial configurations are invalid after source revision:
retrain and recalibrate in a fresh experiment; no migration or variant fallback.
The workflow writes `lee_calibration_receipt.json` under its existing output
directory, including refusal diagnostics and costs when no state is published.
The evaluator rejects missing/mismatched detector checkpoints before scoring.
Optional score-time gradient preprocessing uses the classifier for **defense
scoring only**, with packet ownership and immutable masks; it does not mutate
authoritative float64 physical truth or provide attacker feedback. The
`score_batch_size` is a true bounded scoring batch. Report detector AUROC and
query/gradient costs separately, never as classifier blocking or an ASR gain.
This registered adaptation is not an empirical proof of parity with the
original paper's attack-calibration distribution or preprocessing magnitude.

Calibration selects no TEST feature rows; TEST supplies membership/provenance
only. The existing dataset loader still materializes its corpus, as disclosed
in the accepted E5C design. The owner's local clean-source and global revision
verification bypasses remain **NON-RESEARCH**. Canonical Lee applies its own
strict admission/revision checks. Synthetic lifecycle tests establish bounded
functionality only; independent review and an approved data/protocol remain
required before genuine-data research.


## Three-stage budget attribution (G2-P1)

`budget_stage_diagnostics` is source-side, query-free telemetry for every attempted
row, including rejected and no-op records. O measures the actual optimizer output
after intrinsic projection; C measures its physical conversion before clipping,
rounding or restoration; F measures the exact physical gate input after evaluator
restoration. All stages use the authorized source normalizer, every coordinate
and the independent final-budget comparator semantics. The target normalizer
does not define this geometry.

Receipts record `attempted_count`, `optimizer_out_of_budget_count` (O),
`conversion_introduced_budget_overrun_count` (~O & C),
`finalizer_introduced_budget_overrun_count` (~C & F),
`final_out_of_budget_count` (F),
`optimizer_overrun_persisted_to_final_count` (O & F), and
`finalizer_resolved_budget_overrun_count` (C & ~F). These transitions overlap;
they are not an additive partition of gate failures. Finalization attribution
covers clipping/restoration as well as rounding. Flat numeric metrics use the
`budget_stage_` prefix. Existing gate-rule counts and feasible-ASR denominators
remain independent.

Unbounded/no-hard-budget treatments report `applicable=false` without zero
violation counts. Missing raw telemetry reports `available=false` with a reason.
Hard-Linf finalization fails closed on any final overrun; ordinary continuous and
lattice candidates are left for independent rejection. No model calls or retained
full-dataset physical arrays are added.

## CICIoMT2024 bounded model-free evidence review

`EvaluationEngine.review_ciciomt_attempts` reviews separately planned attempts,
observed result slots and an independent evidence registry. For an already
observed native `AttackResult` batch, `review_ciciomt_result_batch` accepts the
explicit ordered attempt IDs, native result and per-attempt metadata envelopes.
It checks raw slot and boolean feasibility alignment before calling the same
review path. Malformed intake is rejected explicitly; missing planned results
are retained as HOLD rows in the attempt ledger.

The canonical source view is derived from the verified whole source and exact
native slice, not from Parquet alignment or attack-generated features. The
candidate is independently reconstructed from whole-capture evidence, with
complete occurrence lineage and chronological target selection. The accepted
NP01–NP06 checker verifies both source representation and selected candidate;
legacy benchmark compatibility remains a separate decision.

Both static entry points require a `registered_sources` mapping from planned attempt IDs to selected flow descriptors. The registered flow resolves the committed training-only statistics, verifies the full selected slice and clean window, and binds original occurrences to independently designated fixture context. A registered configuration validation failure holds only that attempt and retains its reason; all planned records remain in the ledger. Registered clean/no-op verification is bounded; changed prospective candidates remain held. Low-level fabricated capture controls use explicit test-only statistics pins, not previous checkpoint statistics.

Both entry points accept an optional `scratch_dir`. The existing external scratch check is shared with selected clean capture preparation, checks every registered root in the batch and the configured `CICIOMT2024_ROOT` (if present), and passes the resolved directory to selected, independent source and independent no-op comparisons. Invalid scratch retains HOLD attempt rows without sorter writes. The default is an existing absolute `TMPDIR` or `/tmp`, not an implicit `tempfile` location. Source and no-op representation helpers apply common clean-window consistency before forward32; independent byte and numerical evidence requirements remain unchanged. The generic operational gatekeeper and clipping are still not registered clean-reference validators.

These static entry points never invoke native generators or models. A positive
`ELIGIBLE_BUT_UNSCORED` decision refers only to a controlled fixture. The ordinary
CICIoMT2024 workflows remain fail closed, with `REAL_ADMISSION_HOLD` and
`CNN_SCORING_NOT_AUTHORIZED`; there is no scoring-release token. Registered clean-data views do not authorize any model operation, production native execution or real admission. The bounded clean-format preparation API is separate from the operational evaluator.
