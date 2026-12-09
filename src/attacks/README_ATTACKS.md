# README\_ATTACKS

This document defines the strict requirements, architectural constraints, and implementation blueprints for all adversarial attacks developed within the NIDS benchmarking framework.

It is designed for both human contributors and AI agents to ensure that every attack complies with the framework's rigorous boundaries regarding physical feasibility, target isolation, and fail-closed logic.

## 1\. Core Architecture & Threat Model

The framework fundamentally categorizes attacks into two distinct threat models, governed by two base classes in `attacks/base.py`. **All attacks must inherit from one of these two classes.**

### A. ProblemSpaceAttack (Raw PCAP/Offline Manipulation)

* **Definition:** Operates directly on the raw, un-extracted network traffic (typically Python dictionaries mapping to packet bytes, sequence numbers, etc.).  
* **Goal:** To intercept and repackage network payloads/headers natively *before* any ML feature extraction occurs.  
* **Key Invariant:** Because problem-space attacks can inject or drop packets, they break 1:1 positional alignment with the clean baseline. Therefore, these attacks **MUST** intrinsically verify their own topological safety and explicitly return an `intrinsic_feasible_mask`.  
* **Example:** `MirageProblemSpaceAttack` (see `mirage.py`).

### B. FeatureSpaceAttack (Normalized Mathematical Perturbation)

* **Definition:** By default operates on normalized Float32 ML features. An opt-in `operates_on_physical_features = True` generator receives the authentic pre-normalization Float64 feature tensor and must emit Float64 candidates. Both modes use the same inherited physical finalizer and canonical model Float32 encoder.  
* **Goal:** To apply gradient-based (e.g., PGD, I-FGSM) or generative (e.g., GAN, VAE) perturbations to the feature array.  
* **Key Invariant:** The base class automatically wraps the concrete `generate` method with `_discrete_projector_wrapped`. This interceptor restores immutable features (like victim direction `DIR`), enforces physical clipping bounds, and handles quantization *after* generation.  
* **Example:** `PGDAttack` (see `pgd.py`).

## 2\. The AttackResult Interface

Every attack, regardless of its space, must return an instance of `AttackResult`.

* **adversarial:** The final mutated data. For feature-space, this is the normalized tensor. For problem-space, this is usually `None` (as data is passed via `raw_adversarial`).  
* **raw\_adversarial:** The mutated raw flows (used exclusively by `ProblemSpaceAttack`).  
* **queries:** Optional 1-D nonnegative integer *per-record surrogate inference evaluations* during generation, including initial scores. It does **not** include gradient-bearing forwards or frozen-target calls. The independent evaluator meters all observed surrogate inference/gradient forwards and target inference, with call counts **and** evaluated-example counts. When attribution is exact, the plugin sum is checked against independently observed surrogate inference records; unavailable per-record attribution is not fabricated. The target is never an attack oracle.  
* **intrinsic\_feasible\_mask:** A 1D boolean array indicating whether the physical modification succeeded without violating constraints. **Mandatory for `ProblemSpaceAttack`**; if not supplied, the framework will fail-closed.  
* **success\_mask:** The attack's *internal* belief of success against its authorized local surrogate. (Note: The independent evaluation engine computes the final authoritative metric).

## 3\. Configuration Standards (.yaml)

To prevent configuration drift, all new attack YAML files must adhere to the following schema structure.

### Standard Parameter Grouping

* **name:** The exact registered name (e.g., `name: mirage`).  
* **variant:** A string dynamically concatenating the key hyperparameters to unique output paths (e.g., `variant: "eps${.epsilon}_steps${.steps}"`).  
* **checkpoint** (Required for offline generators): Use one seed-specific stable path, e.g. `${experiment_dir}/checkpoints/generators/${attack.name}/${attack.variant}/seed{seed}.pt`, identically for training and evaluation. Timestamped `experiment_dir/executions/<execution-id>` is for logs, not authoritative generator artifacts. Missing or provenance-incompatible checkpoints fail closed and require retraining.
* **training** (Optional): If the attack requires an offline training phase (e.g., GANs, DQNs), isolate those parameters here (e.g., `epochs`, `learning_rate`, `batch_size`).  
* **Parameters:** Core hyperparameters controlling the attack logic should be at the root or grouped under `params`.

### Standard Feature-Space Inclusions

Feature-space attacks MUST include the following keys referencing dataset constants:

```
physical_finalizer: lattice
clip_ranges: ${dataset.clip_ranges}
immutable_features: ${dataset.immutable_features}
```

## 4\. \<agent\_directives\>

The following directives MUST be strictly followed by any LLM or AI agent generating, modifying, or debugging attack code in this repository:

1. **Class Inheritance:** You MUST inherit from `FeatureSpaceAttack` for mathematical tensor manipulation and `ProblemSpaceAttack` for raw dictionary/byte manipulation. Do NOT inherit directly from `BaseAttack`.  
2. **Problem-Space Feasibility:** When implementing a `ProblemSpaceAttack`, your `generate_raw` method MUST construct and return an `AttackResult` where `intrinsic_feasible_mask` is a 1D numpy boolean array of length batch\_size.  
3. **No In-Place Dataset Modification:** You MUST clone or copy raw inputs before modifying them. For `mapping-v1` dictionaries, create new dictionaries for modified packets.  
4. **Target Leakage Prohibition:** You MUST NOT query or bind the target model during attack training or generation. Offline training must use the authorized classifier training partition (the shared split manifest) and, when a model is needed, an independent local surrogate.  
5. **No Independent Feature Re-extraction:** In `ProblemSpaceAttack`, do NOT attempt to re-extract features (like `packet_len` or `total_length`) internally and pass them to the ML model. The evaluation engine will independently invoke the Preprocessor on your raw mutated bytes.  
6. **Feature-Space Signature:** When implementing `FeatureSpaceAttack`, your `generate` method MUST accept `**kwargs` and pass `kwargs.get("target_label")` or `kwargs.get("valid_mask")` where appropriate to respect external overrides.  
7. **Yaml Discipline:** Ensure any generated `.yaml` configuration strictly defines a `variant` string, declares the `physical_finalizer` selector if it is a feature-space attack, and overrides checkpoints to prevent searching for non-existing checkpoints.
## 5. Training provenance and physical generator mode

All offline generators must obtain training membership from the target or permitted surrogate's `split_manifest.json` and the checkpoint-associated `training_provenance.json` metadata. A generator must never invent its own split from the complete corpus. The target test set is never available for attack training or hyperparameter search.

If `FeatureSpaceAttack.operates_on_physical_features` is true, its concrete `generate()` receives unquantized float64 physical features and must return float64 candidates. It MUST NOT apply clipping, immutable/padding restoration, discrete projection, or classifier normalization itself: the base interceptor performs those operations and emits aligned `AttackResult.adversarial` (float32) and `AttackResult.authoritative_physical` (float64). Normalized gradient attacks continue to receive float32 by default.


## 6. Post-finalization hard budgets (scientific admission v1)

Attack classes with a mathematically enforced `epsilon` **must explicitly declare**
`hard_budget_norm` (`linf` for PGD, BIM, FGSM, TRADES, TDTCE;
`l2` for NIDS-GAN). CW, DeepFool, AMD-GAN, Transformer-GAN and other
methods lacking a hard epsilon constraint are **not** assigned an invented
budget. A new epsilon-bearing plugin without a declared norm fails preflight.

`FeatureSpaceAttack` alone performs physical clipping, integer lattice snapping,
unchanged-coordinate recovery from pristine float64, and immutable/victim/padding
restoration. Those operations can push a candidate beyond its optimized epsilon.
The **independent** `constraints.budget` oracle therefore forward-encodes the
final authoritative float64 candidate and pristine float64 reference into the
**authorized attack/surrogate normalized float32 domain**, then checks the
final per-record Linf or global L2 budget. It never inverse-normalizes float32
as physical truth or substitutes mixed-unit physical distances for epsilon.
With continuous/lattice finalization, a final overrun is an infeasible attempt
and counts as a failure in feasible ASR; it is never silently rescaled. The
explicit hard-Linf search chooses budget-feasible points before admission and
raises if its final output overruns. No budget-relaxing tolerance is introduced. Report the attack's normalization identity, norm,
epsilon, candidate acceptance counts, and comparable-budget rationale.

### Canonical FGSM physical final proposal (E5E)

`attack=fgsm` is the single shipped FGSM profile, using the fixed identity
`physical_finalizer: auto` (internal numerical version `hard_linf_budget_aware_v1`) at epsilon `0.01`.
The original sign-gradient/targeted objective and surrogate probes are unchanged.
This disclosed NIDS adaptation chooses directional integer wire values and IAT
binary64 endpoints using the actual source forward encoding and exact hard-Linf
bound; it is not an author-paper projection. It requires the fixed-20 CICIoMT
schema, authoritative prefix mask/physical64 source, declared independent bounds,
DIR/FLG protection, and canonical source-normalized input bits.

Registered native FGSM defaults to this adapter. Explicit `continuous` and `lattice`
are separately labelled finalization ablations; obsolete controls/profile requests fail.
An omitted identity marker still selects canonical FGSM and strict source/target
normalizer validation. Physical configuration, normalization, clean float64 data
and occupancy must validate before any surrogate forward. Constructor-only and
`generate.__wrapped__` equation probes do not define another registered method.
The receipt separates invalid source, physical no-op,
source-encoded no-op, and source-effective proposal; none asserts admission or
evasion. Its `normalization_sha256` hashes validated mean then std as contiguous
little-endian float64 bytes (F or 20F), the statistics used in canonical arithmetic.
This is separate from the existing checkpoint float32-normalizer identity.
The external gate/budget comparator, both protection layers, attempted population
and costs remain authoritative. Lee calibration/support policies are unchanged.
Other attack families retain their own finalization and budget contracts.

### Explicit G2-U1 evaluation treatments

`attack.budget_mode: native | unbounded` defaults to `native`. For example,
`attack=pgd attack.budget_mode=unbounded` selects an explicitly experimental
radius-free NIDS adaptation. The top-level `budget=smoke|research` remains a
resource/split policy. Epsilon zero is never an unbounded sentinel.

Unbounded removes an explicit hard per-record Lp admission radius and the
generation radius where applicable. It preserves physical64 authority, canonical
forward float32 encoding, packet ownership/masks/padding, immutable DIR/FLG,
legal domains, objectives, finite steps, query caps and feasible-ASR denominators.
The independent physical gate remains mandatory. Invalid clean sources refuse;
this does not repair the owner's disabled dataset-admission/source-verifier HOLD.

| Method | Explicit unbounded treatment |
| --- | --- |
| FGSM | Same finite epsilon sign step; standard physical finalizer and no final Linf. Native keeps `hard_linf_budget_aware_v1` unchanged. Quantization/encoding can make the final physical proposal exceed the finite step's normalized radius. |
| BIM / PGD | No epsilon projection; same finite signed updates, masks and optional box. PGD uses clean initialization rather than an invented radius-free random law. |
| Constrained Pointwise | Same continuous-uniform-then-round initialization over declared finite legal intervals instead of epsilon intersections; same legality, decision cap and refinement. Missing support refuses. |
| NIDS-GAN | No final hard L2 admission; the original soft epsilon hinge, class intervals and all trained losses remain. |
| TDTCE | No decoded inference epsilon clamp or final hard Linf; training/diffusion/checkpoint weights remain. |
| CW / DeepFool / JSMA / A2PM | `native_no_hard_lp_norm`: identical generation under fixed inputs/seeds. Distance objectives, L0/search limits and class patterns remain. |
| AMD-GAN / TRADES | Unbounded not applicable: distributional stress / defense primitive. |
| Transformer-GAN / problem-space profiles | Unbounded blocked: placeholder / unauthorized problem-space scope. |

These are different threat models, not equal-budget or original-paper-equivalent
results. The native-recipe report rejects unbounded runs; paired comparison
rejects different requested/effective modes even if their comparable-budget IDs
match. The fixed Lee v3 calibration producer remains native FGSM at `.01`.

Train generators with `budget_mode=native`; unbounded `train_attack` refuses.
For NIDS-GAN, TDTCE and A2PM only, validated evaluation mode is excluded from
the training-configuration identity because this switch changes no fitted
parameter. Both views reload the same immutable generator; all other source,
seed, split, class, normalizer, architecture and training parameters still match.
No mode-based checkpoint migration or fallback is performed.

Evaluation protocol receipts include `budget_mode_requested`,
`budget_mode_effective`, the named scientific treatment and final budget.
Matched outcomes additionally retain per-record actual normalized L0/L1/L2/Linf
and physical/encoded no-op flags. These use actual final physical64 and pristine
physical64 forward-encoded with source statistics, subtracted in float64 across
all coordinates. Summary populations are attempted, accepted, rejected,
physical-no-op and source-encoded-no-op; no-op populations can overlap acceptance.
No population is filtered by target success. Existing inference, gradient-forward
and target cost ledgers remain separate and retain rejected attempts.

The active fixed-20 packet schema requires canonical physical padding sentinels,
a contiguous real prefix, and an exact optional `FEAT_PAD_MASK` occupancy channel.
These are checked independently before adversarial inference; masked positions
are never hidden model inputs carrying arbitrary attacker values.

## 7. Oracle accounting and isolation v2

The evaluator independently measures **model invocations** (`*_calls`) and
**evaluated example records** (`*_records`) in distinct phases: surrogate
generation, target clean prediction, target post-admission scored prediction,
clean detector feature extraction, and scored adversarial detector extraction.
For differentiable PyTorch surrogates, forwards with an input requiring
autograd are reported separately as `surrogate_generation_gradient_forward_*`.
These are not comparable to black-box score queries without an explicit
scientific cost model. Surrogate inference record counts include model scores
obtained for initialization, objective diagnostics, and generator validation.
`all_attempts_total_queries` denotes **metered surrogate inference records**,
never the target's evaluation calls or gradients; per-sample plugin claims are
kept under `*_plugin_reported_*` and stored in matched outcome records. The Pointwise `max_queries` budget includes the initial clean-surrogate
decision and every evaluated initialization/refinement proposal.

Every query-based or gradient-based attack must bind a separately authorized
surrogate. The evaluator refuses identical wrappers, shared underlying model
objects, and byte-identical learned model states even when checkpoint paths
or wrapper instances differ. The normal workflow also rejects identical
checkpoint paths and equal finished-state digests; the target is inaccessible
to the attack API and guarded against accidental calls during generation.
This does not constitute a security sandbox against arbitrary malicious plugin
code executing in the same Python process; separate-process capability
isolation is required for that stronger adversarial guarantee.

Scoped metering counts model-wrapper/`nn.Module` operations in the supplied
plugins; calls that intentionally bypass both instrumented wrapper methods
and PyTorch module invocation cannot be measured. Such bypasses are forbidden
by the research plugin protocol and require source audit before publication.
Historical query values have incompatible semantics and must be regenerated.

## Sequence surrogate gradient contract (research-integrity update)

FGSM, BIM, C&W-L2 and DeepFool must use
`PyTorchModelWrapper.forward_differentiable(x, valid_mask=...)` for **every**
surrogate forward, including final success checks. Attackers never obtain
frozen-target logits or gradients. The packet occupancy mask comes from the
canonical preprocessing batch; numerical padding values cannot substitute for
it. Existing final physical/float32 synchronization and budget validation are
unchanged.


## NIDS-GAN offline generator repair (2026-11-06)

`NIDSGANAttack.train()` resolves the already-registered **authorized surrogate**
through `ExperimentStore` rather than using a removed checkpoint resolver.
It canonicalizes the dataset to the surrogate's topology (flat or `(20,F)`),
while preserving exact physical source IDs, split provenance and float64
physical truth. The generator and trained surrogate then share the same
canonical layout at evaluation. Only training-partition records are encoded
into float32 for generator optimization; no new target access is introduced.

The trainer prepares the compact `artifact_provenance` before the dataset's
physical cache and labels are released, then atomically publishes its
seed-specific generator checkpoint. All sequence-surrogate loss forwards use
`forward_differentiable(..., valid_mask=batch_valid)`; the mask is never
reconstructed from numeric padding. F2 retains the WGAN-GP loss and raw masked L2 hinge, restores TRAIN class-range
clipping and retires the additional radial projection. Feature protection and
the independent post-finalization L2 acceptance gate remain authoritative. Historical incomplete or incorrectly trained NIDS-GAN artifacts
must be refitted, not implicitly migrated.

## Method identity and primary-source evidence (9 November 2026)

The companion **[`PRIMARY_METHOD_FIDELITY.csv`](PRIMARY_METHOD_FIDELITY.csv)** is a
static, human-reviewed inventory of **all active attack YAMLs** and the
training/detection baselines. Each row includes the canonical primary reference
or known author source, its objective and original-data evidence (or explicitly
`not_verified`), the actual local YAML settings in a JSON cell, the source of
claimed parameter choices, authorized frozen-target/surrogate differences,
missing evidence, and a permitted fidelity label. It does **not** participate
in runtime, change resolved configurations, or represent original-paper
hyperparameter certification. For each future research release, freeze the
actual Hydra-resolved YAML alongside the existing immutable experiment record.

| Method group | Permitted characterization | Important non-equivalence |
|---|---|---|
| FGSM, BIM, PGD | `paper_core_native_adaptation` | Authorized surrogate-gradient **transfer**, not target white-box; native heterogeneous ε |
| C&W, DeepFool, JSMA | `paper_core_native_adaptation` | F1 source mechanisms verified on controlled fixtures: finite-box C&W tanh with disclosed unbounded relaxation, untargeted nearest-boundary DeepFool, pair-only JSMA. Independent surrogate and packet masks replace source access/domain. |
| A2PM | `paper_core_native_adaptation` | Ordered class patterns and author draw/stopping rules on physical float64 packets; frozen TRAIN fit and mandatory protection replace online adaptation; author example settings are not optima |
| AMD-GAN | `paper_core_native_adaptation`, distributional role | Class specialists, source densification, separate TSTR and packet Scenario A–D; no per-record evasion or original volumetric efficacy claim |
| NIDS-GAN | `paper_core_native_adaptation` | Source CE/Wasserstein/L2 hinge and class-range enforcement; authorized surrogate, finite TRAIN-only stopping and independent final L2 acceptance |
| Transformer-GAN | `CUSTOM_PLACEHOLDER` | Approved token generator with discriminator BCE + reconstruction MSE; excluded from original-method admission and original Model2 claims |
| TDTCE | `paper_core_native_adaptation` | Stochastic VAE, six GRU-conditioned AdaLN-G blocks, RMS output, DDPM and five record-summed losses; ordered packet topology and independent surrogate replace image geometry/SVGP |
| TRADES attack profile | `paper_core_native_adaptation` | Inner KL-based training augmentation, not an independent native benign-evasion algorithm ranking on par with PGD |
| DeepRed, Mirage | `SOURCE_ADAPTED / G1_ALGORITHM_ADAPTED` | Controlled paper-mechanism goldens and registered in-memory fitting/reload; original task, action encoding/trainer details and flow/C2/raw equivalence remain limited; excluded from primary original-evasion ranking |
| Problem-space dummy | `diagnostic_only` | Synthetic fixture; never a SOTA attack |
| Tantra | `paper_details_unverified` | Existing implementation retained outside F1; no source-faithful ranking admission or algorithm certification |

**Active six-column schema:** `PL, IAT, DIR, WIN, FLG, TTL`, in that
packet-local order, with immutable `DIR, FLG`. `IAT` is authoritative float64
continuous time. `PL, WIN, TTL` are **integer-valued numeric wire fields**:
A2PM's observed class-pattern combinations and AMD-GAN's Gumbel/codebook
heads treat their *observed integral states* as discrete tokens, not as freely
editable nominal categories. In AMD-GAN, DIR/FLG categorical heads are
**conditioning context only**, not physical edit permission. Any change is
restored/checked by the existing float64 finalizer and independent gatekeeper.
The A2PM YAML indices already correspond to this schema; its misleading former
comment did not mean its actual `[2,4]` lock configuration was reversed.
Reordered columns require explicitly remapped index selections, and unknown
columns fail preflight rather than receiving guessed physical types. No inverse
model-float32 encoding is used as authoritative physical truth.

**Original method references and what is actually supported:**
The former random-coordinate `square` implementation has been removed from
runtime/configuration, not relabeled as the original image Square method.
[A2PM official 1.2.0 example](https://a2pm.readthedocs.io/en/latest/intro.html)
contains interval `probability: 0.6`, combination `probability: 0.4` and a
trainable pattern sequence; it does not establish a CICIoMT optimum.
[AMD-GAN JISA paper](https://doi.org/10.1016/j.jisa.2026.104584)
addresses class imbalance and class-specific red teaming in heterogeneous NIDS;
its source data/target/access do not certify packet-level volumetric or on-wire efficacy.
Author Table 2 confirms the 15k/25k/30k **per-minibatch update** regimes,
which are source-aligned together with prefit noisy-copy densification. Registered
TSTR and A–D packet populations are separate diagnostics, not original flow-volume
results. Transformer-GAN output/loss semantics remain unresolved. TDTCE retains
explicit packet-topology and source-notation interpretations; no YAML is `paper_exact`.

Publication terminology for these experiments is **“controlled comparison of
NIDS-adapted methods with declared native budgets.”** The strict gatekeeper,
final hard budgets where declared, per-family feasible-ASR denominators,
query-record/call/gradient meters, and frozen target remain independently
validated elsewhere in this source tree. Five aligned seeds on overlapping
captures alone do not establish independent sampling units or justify
inferential p-values. Detector scores do not block/relabel traffic.


## Primary-method publication admission (10 November 2026)

`PRIMARY_METHOD_FIDELITY.csv` is the static evidence inventory used by the
read-only native reporter. The `publication_role` column is **not** an attack
performance score. `primary_evasion` permits a recognized constrained source
mechanism in a native-recipe comparison; it does not certify paper-exact
hyperparameters, original dataset or empirical SOTA superiority.
`adapted_evasion` is retained descriptively, but not ranked as an original
method when core proposals/objectives or task differ. `distributional_stress`
(AMD-GAN original TSTR/volumetric study), `defense_only` (TRADES inner attack),
and `diagnostic` (dummy) are *not* original per-flow evasion rankings.

A2PM's interval ratios and probabilities are author examples, not a NIDS-tuned
optimum; native patience=0 is an explicit local choice. The local Transformer-GAN uses the paper-described
NIDS Model2 attention/MLP dimensions but **does not reproduce unverified
classifier-feedback/MSE training semantics**. The TDTCE five losses are
present, while source target-query SVGP is prohibited. NIDSGAN research YAML now uses the published study's 800-epoch
training duration; the earlier 30-epoch local native recipe is historical.
Its paper data, surrogate/target access and full training recipe remain distinct.
The obsolete Square plugin/configuration is retired. Mirage and
DeepRed remain offline/limited-protocol adaptations. The user-provided Transformer-GAN, TDTCE, Mirage and AMD-GAN PDFs and
A2PM, AMD-GAN, TDTCE and DeepRed author ZIPs were inspected for this revision.
Their presence alone does not certify the local source as author-code equivalent,
or establish a valid real-PCAP-to-CICIoMT mapping.

## Source-grounded Transformer-GAN Model2 distinctions (Laudanna et al.)

Primary source: *Transformer or Autoencoder? Who is the ultimate adversary for
attack detectors?*, International Journal of Information Security (2025),
section 4.2/Table 6 and section 4.6 (supplied PDF, pp. 8–12). The NIDS
**Model2** has Transformer generator and discriminator with **two attention
heads, 32-unit feed-forward block**, GlobalAveragePooling1D, and the listed
Dense output stages. Section 4.6 describes BCE discriminator and an MSE
training objective for the generator; classifier-aligned discriminator feedback
is described in section 4.2, without an executable specification for all stages.

| Method component | Supplied paper, Model2 | Current packet-space adaptation |
|---|---|---|
| Attention | 2 heads / MLP 32 (Table 6) | Configured 2 heads / FFN 32; local `model_dim`, layers and token input |
| Pooling/output | G GlobalAveragePooling1D + Dense(input), Dense(32), Dense(2); D pooled Dense(1) | G **per-token** linear F-feature output to preserve packet order and mask; D masked temporal mean |
| Generator loss | Section 4.6 says MSE | BCE fool-discriminator + masked reconstruction MSE, **not** paper exact |
| Stopping feedback | Original black-box classifier feedback and detection-rate validation | Authorized independently trained surrogate, train/validation-only; no target or test oracle |
| Source data | NSL-KDD feature records | CICIoMT2024 fixed first 20 packet tokens and independent physical finalizer |

The `feedforward_dim` is part of the generator artifact `variant` to avoid
checkpoint collisions. Different FFN widths must be **retrained**, never
loaded into the wrong architecture. No claim of paper-exact output or objective
fidelity, and no evidence that a native setting is a published optimum.

## F2 A2PM ordered physical patterns

Format v5 stores per-class ordered interval/combination tuples with the registered
surrogate, split, class, schema, normalizer and training-ID identity. Fit with
`train_attack` before `evaluate_attack`; older formats fail closed without migration.
`params.patterns` is the default ordered sequence; `params.class_patterns` maps
registered class names (or explicit IDs) to replacement sequences or `null`.

Interval probability/ratio/direction draws follow the author's feature/row order;
integer features round in physical float64. Combination locks use the current
candidate, including changes from preceding patterns. Mandatory protected fields
add conditional locks. Missing legal combinations are no-ops; unknown classes
fail. Patience counts transformation iterations, including unchanged proposals;
zero disables stopping. Each active record's prediction is metered with its mask.
Controlled tabular fixtures match author draws; protected packet rows and different
input topologies do not promise global author RNG identity. Forward encoding is
the only float32 conversion; original physical truth is never inverse-recovered.

### Network-constrained decision attack

`nids_constrained_pointwise` implements Brockmann et al. (LCN 2025)
constrained randomized initialization followed by Pointwise changed-coordinate
removal and per-coordinate binary refinement. It is **not** image Square. All
decisions query the independently trained surrogate, every query is metered,
and candidates obey the active packet mask and source physical constraints.
The physical finalizer and independent gatekeeper still decide final admission.
The continuous initializer is uniform within the intersection of the native
normalized ε envelope and physical bounds, following the paper's range-sampling
principle. Its packet-feature subset, integer lattice and query caps are
benchmark-specific choices, not Brockmann paper-default wire permissions or
a fidelity certification.

The separately registered `nids_constrained_pointwise` implementation is a
**surrogate-decision transfer adaptation** of the Brockmann et al. constrained
initialization + Pointwise *minimization* pipeline. Pointwise never runs without
a surrogate-successful starting example. The uniform continuous proposal, packet-coordinate subset,
normalization-domain epsilon, and default query budget are declared **native
settings**, not verbatim original flow-feature parameters. The unrelated legacy `square` runtime is removed; old reports remain
historical version-specific evidence and must never be renamed. The shell's default native attack matrix now uses the honestly named
Pointwise method instead of `square`.


## Source-alignment release boundaries (10 November 2026)

**Publication admission is not an ASR ranking.** The automatic report retains
all declared native-recipe results but admits only independently verified
per-flow methods to its paper-original selection. `transformer_gan` remains a
functioning **CUSTOM PLACEHOLDER** and cannot be advertised as original
Laudanna Model2; the primary code leaves its loss/output semantics unresolved.
`amd_gan` remains a distributional-stress study method, not a published
per-flow benign-evasion attack; standalone `trades` is a training component.

**TDTCE** format 3 uses stochastic VAE, DDPM, six GRU-conditioned Gaussian-gated
blocks and the Fig3 RMS output head. Five losses sum coordinates per nonempty
record; the Eq13 covariance uses clean TRAIN records and masks centered residuals
before the quadratic form. Time/source-class conditioning stays consistent.
Four adjacent packet tokens replace image patches and one GRU condition step
uses local hidden width. Eq8 uses a disclosed clean-reference interpretation.
No original image geometry, target-query SVGP or raw mapping equivalence is claimed.

**NIDSGAN** source Table 3 reports 800 epochs on its original datasets;
`attack/nids_gan.yaml` declares that duration for research, with a separately
explicit one-epoch smoke cap. Other YAML settings retain their declared
origins and are not claimed to be optimal on CICIoMT2024. Previous 30-epoch
generator results are historical native-recipe experiments.

**AMD-GAN** uses Table-2 regimes and prefit original-plus-noisy-copy populations.
The per-record evasion entry point now fails closed. Its registered TSTR and fixed
real-TRAIN packet diagnostic study A–D populations separately, with exact supports
and per-class/macro metrics. No feasible-ASR or original flow-volume claim applies.

**Lee multi-layer** has bounded, source-adapted F4 acceptance for registered
clean-TRAIN Gaussian fitting, independent-surrogate VAL calibration, publication,
reload and held-out scoring with separate detector costs. Ridge, pooling,
logistic settings and virtual preprocessing remain declared NIDS adaptations.
The single-layer Mahalanobis baseline remains a separate diagnostic. Both
produce detector scores/AUROC, not classifier blocking.

## Registered source-role studies (2026-11-11)

The `amd_gan` plugin is an offline class-wise WGAN-GP distribution generator.
After independent surrogate and registered specialist fitting, run
`action=evaluate_distribution_stress attack=amd_gan` in the same experiment.
The default owner-approved recipe requires these 13 registered names:
`benign`, `mitm-arpspoof`, `dos-mqtt-conn`, `dos-mqtt-publ`, `dos-mqtt-malf`,
`infog-scan-os`, `infog-scan-host`, `infog-scan-port`, `infog-scan-vuln`,
`dos-icmp`, `dos-tcp-syn`, `dos-tcp`, `dos-udp`. Raw labels must already have the
owner's merge mapping; this action does not preprocess or relabel the dataset.

| Scenario | Physical packet counts (local recipe) |
|---|---|
| A | 1,000 per each of 13 classes |
| B | 5,000 benign + 50,000 dos-mqtt-conn |
| C | 5,000 benign + 20,000 each TCP/IP denial class |
| D | 1,000 benign + 5,000 per each of 12 attack classes |

`distribution_stress.count_scale` defaults to `.001` for smoke and `1` for research;
scaled positive counts round half-up with minimum one and effective counts are
reported. `distribution_stress.populations` can explicitly supply other named
count dictionaries. Missing classes/specialists fail before diagnostic scoring;
binary profiles cannot silently run the native 13-class recipe.
`distribution_stress.samples_per_class` controls only the separate TSTR fit;
`classifier_trees` configures both diagnostic forests. A fixed real-TRAIN packet
forest scores real TEST and generated populations with no feedback to generators.
The sequence evaluation target remains identity-only. Reports retain per-class
supports/confusion tables, observed-support macro precision/recall/F1 and deltas
against real TEST and Scenario A. These are packet diagnostics, not flow-volume
certification or per-record feasible ASR.

The owner-authorized offline `offline_pcap_study` dataset and
`preprocessing.offline_packet_pcap.OfflinePcapPacketPrefix` can train and
evaluate registered Mirage TCP-ACK-block or DeepRed IPv4/UDP fixture studies.
The study manifest enumerates actual labeled PCAP paths and the attacker IPv4;
all referenced capture bytes are bound to the source identity. The bridge
strictly supports classic single-flow IPv4 packets with a declared six-field
packet representation. Unsupported formats/protocol actions fail closed. It is
**not** the authoritative CICIoMT2024 feature extractor, and no raw-PCAP
research equivalence or actual on-wire attack success is certified.

DeepRed's training uses only registered train IDs and the independently
pretrained surrogate's training-partition predictions. New registered generator
states bind that surrogate, the source split, and the experiment revision.
Mirage's DQN training likewise uses registered source packets. The evaluator
alone decides final target scores after physical feasibility screening.

The historical coordinate-search `square` plugin has been removed, and
`nids_constrained_pointwise` is a separate, source-grounded constrained
random-start plus Pointwise decision-query attack. Pointwise is not a
renaming of Square; every generation oracle decision uses the surrogate.
The original-author problem-space raw-PCAP and GAN fidelity gaps are
recorded in the release acceptance matrix, not silently granted.


## F1 source mechanisms (2026-11-11)

PGD forwards exact occupancy during every probe, optimization and final score.
C&W candidate acceptance and per-record constant search use the requested
confidence-adjusted logit decision, retaining the lowest-L2 qualifying candidate.
JSMA follows Papernot's pair-only iteration bound and removes saturated
coordinates, allowing an unsaturated pair to be selected again. Positive and
negative direction searches and symmetric binary-head scores are declared NIDS
adaptations; derivatives remain pre-softmax, not loss gradients.
TRADES inner optimization uses the paper's .001 Gaussian initialization and
KL(clean || adversarial), including Bernoulli probabilities for one-logit heads.
F4 independently accepted the outer clean CE plus live-branch KL gradients and
author three-forward order under declared NIDS training adaptations. Pointwise keeps its source
initialization/removal/refinement mechanism and slices sequence masks per oracle
record. Native budgets are local settings, not paper-optimal NIDS values.

Tantra is retained outside F1 at the owner's request. Its native configuration
is inventoried with unverified source status and excluded from source-faithful
rankings; no mathematical or raw-I/O certification is implied.

## F2 acceptance boundary (2026-11-11)

See the archived method acceptance and primary-source reports for failure-first
evidence and registered synthetic acceptance. A2PM/NIDSGAN/TDTCE are admitted
source-supported packet adaptations in descriptive original-mechanism views.
Transformer-GAN remains the sole approved custom placeholder; AMD-GAN and Tantra
remain excluded for their declared roles. Admission never certifies paper-exact
geometry, equal budgets, genuine-data efficacy or SOTA. F3's bounded algorithm
adaptations and F4's training/detector corrections are now independently accepted
at their controlled gates. F5 integration remains subject to independent release
review; genuine-data G2 and raw/C2 realization remain pending.

## Shared physical finalization (G2-P1)

`physical_finalizer` accepts exactly `auto`, `continuous`, `lattice`, or
`hard_linf_budget_aware`. It acts after the unchanged optimizer and performs no
model queries. Continuous finalization retains physical clipping and protected
restoration; lattice additionally rounds PL/WIN/TTL. The shared hard-Linf search
intersects legal wire support, declared physical ranges, normalized optimizer
bounds and the registered source-normalized radius. Invalid clean records are
not repaired; ineffective changes restore pristine physical bits. The independent
gatekeeper still owns admission and post-finalization budgets.

`auto` resolves direct native FGSM to the hard-Linf policy and unbounded FGSM to
lattice. Direct TRADES retains lattice; other directly constructed feature-space
methods retain continuous finalization. Shipped PGD, TDTCE, NIDS-GAN, AMD-GAN and
Transformer-GAN profiles explicitly select lattice. Shipped TRADES selects
continuous. BIM and constrained Pointwise retain continuous defaults. These are
physical-finalization treatments, not additional published attack algorithms.

Hard-Linf selection requires a compatible native hard-Linf evasion method. L2,
radius-free, unbounded, distributional, defense, placeholder and problem-space
requests fail explicitly. Method-specific controlled lifecycle evidence, rather
than a norm attribute alone, determines optional Pointwise/TDTCE support. The
review package records controlled MLP/CNN lifecycle evidence for FGSM, BIM, PGD,
Pointwise and TDTCE; independent scientific review remains pending.

Receipts distinguish requested/effective finalizer and numerical version. Existing
unique execution directories distinguish evaluation ablations. Reusable generators
exclude evaluation-only finalization from training identity, while retaining all
training settings. Removed projection controls have no aliases or migration. Lee
v3 uses its fixed native FGSM producer; its producer identity now names
`physical_finalizer` and `physical_finalizer_version`. Old receipts require fresh
calibration. Gaussian, logistic, matched-pair predicates and costs are unchanged.

## Registered curated raw-source contract

The shared `RawSourceView` gives ordered stable-ID clean flow descriptors, not universal mapping-v1 packets. DeepRed and Mirage retain their native classic-PCAP contracts; TANTRA and DummyPCAPMutator retain mapping-v1. The model-free `SelectedFlow.clean_input` interface checks existing clean bytes against the native format and retains independent original occurrence links. It does not call generation or establish operational authority. The independent evidence path reviews fixture `AttackResult` observations without native execution, including registered clean/no-op bindings. All production native execution and candidate admission remain held; target-slice parity cannot certify protected context or mapping-to-physical correspondence. TANTRA's private fallback split is unavailable on the prospective dataset, which exposes registered train indices; its legacy checkpoint template is not the common generator registry convention and remains held. No algorithm, native configuration, budget or intrinsic feasibility rule has been changed.
