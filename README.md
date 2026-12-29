# NIDS Adversarial Benchmark Framework

A modular, extensible PyTorch benchmarking framework for evaluating published adversarial attacks and NIDS adaptations against machine learning and deep learning-based Network Intrusion Detection Systems (NIDS).

---

## Table of Contents
- [NIDS Adversarial Benchmark Framework](#nids-adversarial-benchmark-framework)
  - [Table of Contents](#table-of-contents)
  - [1. Motivation \& Design Philosophy](#1-motivation--design-philosophy)
    - [Framework Goal](#framework-goal)
    - [Execution Mechanics](#execution-mechanics)
  - [2. System Architecture](#2-system-architecture)
    - [2.1 End-to-End Pipeline Flow](#21-end-to-end-pipeline-flow)
    - [2.2 Core Subsystems](#22-core-subsystems)
      - [1. Configuration \& Run Isolation (`src/main.py`, `src/configs/`)](#1-configuration--run-isolation-srcmainpy-srcconfigs)
      - [2. Multi-Process Orchestrator (`src/orchestrator/`)](#2-multi-process-orchestrator-srcorchestrator)
      - [3. Polymorphic Model Engine \& Sklearn Support (`src/models/`)](#3-polymorphic-model-engine--sklearn-support-srcmodels)
      - [4. Dual-Mode Task Engine: AD vs. AC (`src/data/`, `src/workflow/`)](#4-dual-mode-task-engine-ad-vs-ac-srcdata-srcworkflow)
      - [5. Threat Models \& Attack Engines (`src/attacks/`)](#5-threat-models--attack-engines-srcattacks)
      - [6. Universal Constraint Gatekeeper (`src/constraints/`)](#6-universal-constraint-gatekeeper-srcconstraints)
      - [7. Evaluation Engine \& Bounded Memory Management (`src/evaluator/`)](#7-evaluation-engine--bounded-memory-management-srcevaluator)
      - [8. Crash-Resilient Reporting Engine (`src/evaluator/logger.py`)](#8-crash-resilient-reporting-engine-srcevaluatorloggerpy)
    - [2.3 Framework Directory Layout](#23-framework-directory-layout)
  - [3. Installation \& Setup](#3-installation--setup)
  - [4. CLI \& Configuration Reference](#4-cli--configuration-reference)
    - [Core Global Parameters](#core-global-parameters)
    - [Task Modes (AD vs. AC)](#task-modes-ad-vs-ac)
    - [Component Configuration](#component-configuration)
    - [Defense \& Training Flags (`model.training.*`)](#defense--training-flags-modeltraining)
    - [Inference-Time Detector Flags (`detector.*`)](#inference-time-detector-flags-detector)
    - [Evaluation \& Memory Safety Flags (`evaluation.*`)](#evaluation--memory-safety-flags-evaluation)
  - [5. Operational Workflows](#5-operational-workflows)
    - [5.1 Target NIDS Training (Clean, AT, TRADES, \& Empirical AT)](#51-target-nids-training-clean-at-trades--empirical-at)
      - [Standard Training (Clean Baseline)](#standard-training-clean-baseline)
      - [PyTorch Adversarial Training (PGD-AT \& TRADES)](#pytorch-adversarial-training-pgd-at--trades)
      - [Empirical Adversarial Training for Sklearn Targets (EAT)](#empirical-adversarial-training-for-sklearn-targets-eat)
      - [Inference-Time Detector Fitting](#inference-time-detector-fitting)
    - [5.2 Attack Model Training (Generative / Surrogates)](#52-attack-model-training-generative--surrogates)
    - [5.3 Adversarial Evaluation \& Detection](#53-adversarial-evaluation--detection)
      - [Evaluating Evasion \& Enabling the Detector](#evaluating-evasion--enabling-the-detector)
      - [Large-Dataset Memory Safety \& Subsampling](#large-dataset-memory-safety--subsampling)
    - [5.4 Fast Smoke Testing](#54-fast-smoke-testing)
  - [6. Evaluation Metrics \& Statistical Protocol](#6-evaluation-metrics--statistical-protocol)
    - [Imbalance-Aware Defense Metrics](#imbalance-aware-defense-metrics)
    - [Attacker Performance Metrics](#attacker-performance-metrics)
    - [Statistical Protocol](#statistical-protocol)
  - [7. Extending the Framework (Developer Guide)](#7-extending-the-framework-developer-guide)
    - [Adding a New Attack](#adding-a-new-attack)
    - [Adding a Custom Constraint](#adding-a-custom-constraint)
    - [Adding a New Inference-Time Detector](#adding-a-new-inference-time-detector)
  - [8. Credits \& Acknowledgements](#8-credits--acknowledgements)

---

## 1. Motivation & Design Philosophy

### Framework Goal
A significant portion of adversarial machine learning literature suffers from reproducibility and comparability issues: researchers evaluate attacks against different target models, non-standardized feature spaces, or single-seed runs without physical protocol constraint checks or defensive baselines.

This framework addresses these shortcomings by providing a standardized, multi-seed evaluation harness. It decouples dataset handling, model wrappers, threat models, physical protocol gatekeeping, and metric reporting to support reproducible comparisons. **Its Dual Authoritative Representation architecture** separates physical packet values (`float64`) from normalized model inputs (`float32`) to avoid representation drift. Physical feasibility is checked independently of attack generation.

### Execution Mechanics

The framework employs a two-tier execution lifecycle (parent orchestrator $\rightarrow$ worker seeds):

1. [`src/main.py`](./src/main.py) resolves Hydra configurations, initializes logging and experiment directories, discovers registered components, and manages seed execution.
2. [`src/orchestrator/runner.py`](./src/orchestrator/runner.py) spawns isolated worker processes, assigning role-specific seeds and GPU/CPU devices.
3. `src/workflow/` runs registered target/surrogate training, offline generator training, attack evaluation, optional detector calibration, and distributional stress evaluation.
4. Workers load registered data and checkpoints, apply canonical normalization, check independent physical constraints, and write seed-local evidence.
5. The main process aggregates the supported metrics and paired summaries. Statistical significance is reported when the comparison design provides a sound basis for it.

---

## 2. System Architecture

Python callers import model interfaces from `models.base` and concrete wrappers from `models.wrapper`.
Shared services live in `runtime`, with `ExperimentStore` in `runtime.experiment`.
Import `FeatureNormalization` from `core.normalization` and the calibrated detector loader from `workflow.lee_registration`.
Workflow entry points live in their training, calibration, or evaluation modules.

### 2.1 End-to-End Pipeline Flow

The execution graph strictly separates adversarial generation, physical protocol validation, and victim model scoring:

```text
[Hydra CLI / Config] ── experiment_dir + resolved parameters
        │
        ▼
[src/main.py] ── Registered experiment, split and checkpoint identities
        │
        ▼
[ProcessPoolExecutor (spawn)] ── Isolated worker seeds and devices
        │
        ├── TRAIN: fit target and independent surrogate on TRAIN
        ├── VALIDATION: authorized calibration / selection
        └── EVALUATION: registered held-out records
                │
                ▼
        [Physical Source (float64) + Real-Packet Mask]
                │
                ▼
        [Canonical Float32 Encoding / Clean Target Prediction]
                │
                ▼
        [Surrogate-Only Attack Optimization]
          ├── Native hard budgets or documented unbounded variants
          ├── Continuous / lattice / shared hard-Linf physical finalization
          └── Problem-space packet and flow adaptations
                │
                ▼
        [Independent Physical Gatekeeper]
          ├── Physical domains, integrality, protected packets, padding
          ├── Exact physical-to-float32 synchronization and final budgets
          └── Accepted/rejected and budget-stage diagnostics
                │
                ▼
        [Feasible Target / Optional Detector Scoring]
                │
                ▼
        [Per-Seed Reports + Source / Model / Split Provenance]
                │
                ▼
[Cross-Seed Summaries] ── Aligned populations and appropriate paired analysis
```

---

### 2.2 Core Subsystems

#### 1. Configuration & Run Isolation (`src/main.py`, `src/configs/`)
* **Hydra I/O Control:** Default Hydra directory generation is suppressed (`output_subdir: null`). The framework creates an immutable, registered `experiment_dir` with a separate directory for each command execution.
* **Deterministic Single-Evaluation Path:** Output directories follow a unified convention:
  `runs/experiment_<UTC timestamp>_<unique-id>/` (with `checkpoints/`, `splits/` and `executions/` beneath it).

#### 2. Multi-Process Orchestrator (`src/orchestrator/`)
* **Process Isolation:** Worker seeds execute in isolated Python processes via `spawn` to prevent CUDA memory fragmentation and global state bleeding.
* **Device Partitioning (`src/orchestrator/device.py`):** Automatically assigns seeds across physical GPUs (`gpu_partitions: [cuda:0, cuda:1]`) or CPU cores.
* **Telemetry Decoupling (`src/orchestrator/runner.py`):** The parent process manages the main progress bar (`tqdm`), while individual workers log to dedicated seed-specific log files.

#### 3. Polymorphic Model Engine & Sklearn Support (`src/models/`)
* **Unified Model Abstract (`ModelWrapper`):** Both PyTorch neural backbones (`PyTorchModelWrapper`) and scikit-learn estimators (`SklearnModelWrapper`, e.g., Random Forest) share a unified interface.
* **Empirical Adversarial Training (EAT):** Non-differentiable targets cannot provide input gradients $\nabla_x \mathcal{L}$. The `empirical_at` training configuration fits an independent differentiable source model, generates physically checked TRAIN augmentation and refits the scikit-learn estimator on the augmented population.
* **Dynamic Tensor Reshaping:** Automatically reshapes inputs based on architecture type:
  * Dense models (MLP, Random Forest) receive 2-D flattened vectors `(N, T*F)`.
  * Spatial/Recurrent models (1D-CNN, LSTM, Transformer) receive 3-D sequence tensors `(N, T, F)`.

#### 4. Dual-Mode Task Engine: AD vs. AC (`src/data/`, `src/workflow/`)
* **Anomaly Detection (AD):** Activates when binary numeric labels (`0`, `1`) are detected (`0 = Benign`, `1 = Malicious`).
* **Attack Classification (AC):** Activates when multi-class labels are present. The framework maps `benign_string` to class index `0` and attack classes to `1..K`.
* **Targeted Evasion:** Evaluation uses the registered benign class (`target_label = 0`) for supported targeted methods. A prediction that changes from one malicious class to another is not counted as benign evasion. Each attack retains its own optimization direction.
* **Physical Source Authority:** The packet-sequence adapter retains 20-packet physical `float64` values and a Boolean real-packet mask before canonical model normalization.

#### 5. Threat Models & Attack Engines (`src/attacks/`)
* **Feature-Space Pipeline (`src/attacks/feature_space/`):** Includes gradient-based FGSM, BIM, PGD, C&W, DeepFool and JSMA, along with constrained Pointwise and separately trained generator-based methods such as A2PM, NIDS-GAN and TDTCE. TRADES is also used as a defense-training primitive.
* **TRADES Inner-Loop Plugin (`TRADESAttack`):** Uses TRADES' inner KL-divergence maximization loop to explore prediction boundary instability. This creates transfer-capable adversarial samples for robustifying non differentiable models during EAT.
* **Autograd Isolation:** Iterative gradient attacks enforce strict tensor detaching (`logits.detach()`, `loss.detach()`, `grad.detach()`), zeroing, and `del` calls per step to prevent autograd graph memory leaks. Non-gradient forward passes execute inside `with torch.no_grad():`.
* **Physical Finalization:** `FeatureSpaceAttack` separates the optimizer from physical `float64` finalization. Compatible hard-Linf attacks can use the shared `hard_linf_budget_aware` option, while `continuous` and `lattice` provide the other finalization choices. The `auto` setting selects the default for the chosen method. Immutable coordinates and protected packets remain fixed.
* **Problem-Space Pipeline (`src/attacks/problem_space/`):** Contains packet-level and flow-level attack adaptations with their own training procedures, editable traffic properties and operational constraints.

#### 6. Universal Constraint Gatekeeper (`src/constraints/`)
* **Independent Acceptance:** Sits downstream of attack generation. Declared constraints can guide proposals, but the gatekeeper independently decides whether the final physical candidate is feasible.
* **Absolute Physical Truth:** Rejects drift-tolerance hacks. Validates exact constraints (e.g., `< 0.0`) on `float64` tensors where zero is mathematically exact.
* **Canonical Encoding Verification:** The gatekeeper verifies that the physical `float64` candidate forward-encodes to the exact `float32` model input and applies registered normalization and final-budget checks.
* **Realizability Telemetry:** Records the fraction of gate-accepted proposals and rule-specific violations. With `evaluation.strict_constraints: true`, rejected adversarial candidates are not target-scored, but remain failed attempts in feasible-ASR accounting.

#### 7. Evaluation Engine & Bounded Memory Management (`src/evaluator/`)
* **Bounded Batch Processing:** All prediction passes, detector scoring, and distance calculations execute in configurable batch chunks to prevent OOM errors (e.g., `evaluation.batch_size=256`).
* **Float64 Lifecycle Management:** To prevent memory bloat, `workflow.py` aggressively manages massive `float64` datasets, actively destroying arrays via `del` immediately after EAT or DAR projections conclude.
* **Dataset Subsampling (`evaluation.max_samples`):** Supports bounded diagnostic runs with `evaluation.sample_selection_seed`. Research evaluation uses the full registered TEST membership.

#### 8. Crash-Resilient Reporting Engine (`src/evaluator/logger.py`)
* **Atomic Telemetry:** `FlushFileHandler` calls `os.fsync()` after writes to preserve logs in the event of job interruption.
* **Prediction Archives:** Saves ground-truth labels, clean predictions, adversarial predictions, and detector scores to compressed archives (`seed_<seed>_preds.npz`).
* **Cross-Seed Aggregation:** Produces per-seed and aggregated metrics, prediction archives, confusion matrices and available learning curves. Statistical tests require a justified pairing and sampling design.

---

### 2.3 Framework Directory Layout

```text
nids-aes-generation/
├── README.md                         # Project overview and workflows
├── docs/                             # Parameter reference
├── requirements.txt
├── src/
│   ├── main.py                       # Hydra CLI and seed aggregation
│   ├── configs/                      # Runtime, model, attack, dataset and detector YAML
│   │   ├── attack/                   # Attack parameters and physical finalizer
│   │   ├── budget/                   # Research / diagnostic resource ceilings
│   │   ├── dataset/                  # Sequence layout and physical ranges
│   │   ├── detector/                 # Mahalanobis, neural Lee and RF ensemble configurations
│   │   ├── model/                    # Target architectures and training groups
│   │   └── surrogate_model/          # Independent source models
│   ├── core/                         # Registries, encoding, provenance and query records
│   ├── data/                         # Dataset adapters and registered split manifests
│   ├── models/                       # Neural/sklearn wrappers and trainers
│   ├── attacks/                      # Feature-space and problem-space methods
│   ├── defenses/                     # Inference-time detectors
│   ├── constraints/                  # Physical rules and independent gatekeeper
│   ├── evaluator/                    # Metrics, reporting and statistical summaries
│   ├── workflow/                     # Registered training, evaluation and calibration
│   ├── orchestrator/                 # Isolated seed workers and device allocation
│   └── tests/                        # Scientific and numerical regressions
└── runs/                             # Registered experiment outputs
```

---

## 3. Installation & Setup

**Prerequisites:** Install the dependencies listed in [`requirements.txt`](requirements.txt). CUDA is optional. Run the CLI from the repository root, where the application code and Hydra configuration live under `src/`.

```bash
# Clone repository
git clone https://github.com/Moriarty2002/nids-aes-generation.git
cd nids-aes-generation

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Inspect the CLI and available configuration groups:

```bash
python src/main.py --help
```

---

## 4. CLI & Configuration Reference

The framework uses Hydra configuration groups under `src/configs/`. Select components with options such as `model=mlp`, `attack=pgd` or `detector=lee_multilayer`, and override individual fields with dotted keys such as `attack.steps=20`. The [configuration reference](CONFIGURATION.md) and [attack parameter reference](src/attacks/ATTACK_PARAMETERS.md) explain the available settings and their defaults. These defaults provide starting configurations and should be selected according to the method and experiment being evaluated.

### Core Global Parameters
| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `action` | `str` | `evaluate_attack` | `prepare_splits` (experiment-local split preparation only), `train_nids`, `train_attack`, `evaluate_attack`, `calibrate_detector`, or `evaluate_distribution_stress` (distributional stress is outside the current per-flow benchmark). |
| `experiment_dir` | `str / null` | `null` | Registered experiment directory. Initial training can create one, and subsequent actions use its path. |
| `gpu` / `gpu_partitions` | `str / list` | `cpu` / `[cpu]` | Requested device and worker allocation. |
| `seeds` | `list[int]` | `[1,2,3,4,5]` | Worker replicates. |
| `seed_roles.*` | `int / null` | `null` | Override the split, target, surrogate, attack or detector seed independently. |
| `parallel_workers` | `int` | `5` | Maximum concurrent workers. |
| `budget` | Hydra group | `research` | Selects `research` or resource-limited `smoke` settings. This is different from the attack perturbation radius. |

### Task Modes (AD vs. AC)
* **Anomaly Detection (Binary):** The benign class is index `0` and other traffic is malicious.
* **Attack Classification (Multi-Class):** The registered class map preserves a benign class (`0`) and distinct attack classes. Predicting a different malicious class is not benign evasion.
* TRAIN is used to fit normalization, models and generators. VALIDATION is used for parameter decisions and calibration, while TEST is held out for the final evaluation protocol.

### Component Configuration
| Group | Description |
| :--- | :--- |
| `dataset` | File location, six physical packet fields, padding, real-packet mask, label mapping and physical ranges. |
| `model` / `model/training` | Target architecture, TRAIN procedure and defense-training settings. |
| `surrogate_model` | Independent pretrained attack source and checkpoint identity. |
| `attack` | Attack optimizer, `budget_mode`, `physical_finalizer`, method parameters and generator checkpoints. |
| `budget` | Research/diagnostic work ceilings, distinct from the perturbation budget. |
| `detector` | Optional single-layer Mahalanobis diagnostic, neural Lee detector or RF tree-wise ensemble. |


### Defense & Training Flags (`model.training.*`)
* `defense_mode` identifies the training procedure and the registered target checkpoint. PyTorch supports clean, PGD and TRADES training; Random Forest supports clean and empirical augmentation.
* Select `model/training=trades_at` for neural TRADES; for Random Forest select `model/training=rf_empirical_pgd_ce` or `model/training=rf_empirical_trades_kl`. The older generic scikit-learn augmentation group is `model/training=empirical_at`.
* Training epochs, batches, optimizer settings and validation early stopping are defined by the selected training group. The full parameter list is in [configuration reference](CONFIGURATION.md#model-and-training-parameters).

### Inference-Time Detector Flags (`detector.*`)
* Use `detector=none` to disable secondary detection or `detector=mahalanobis` to select clean-feature Mahalanobis scoring.
* `detector=lee_multilayer` selects the neural Lee v3 detector, which uses real PyTorch hidden activations. It does not support Random Forest.
* `detector=rf_ensemble` selects the tree-wise RF adaptation (registered name `rf_mahalanobis_ensemble_val_calibrated`). Its features are individual tree leaf class probabilities, not neural activations or averaged RF probabilities. Both calibrated detectors use clean TRAIN Gaussian fitting and a separate `calibrate_detector` action for matched VALIDATION calibration; evaluation loads the registered state.

### Evaluation & Memory Safety Flags (`evaluation.*`)
* `evaluation.batch_size=256` sets the evaluation batch size, and `evaluation.strict_constraints=true` enables strict physical feasibility checking by default.
* `evaluation.max_samples` and `evaluation.sample_selection_seed` support controlled diagnostic sampling. Full registered TEST membership is mandatory in research mode.
* `evaluation.attack_access=transfer` prohibits target feedback during adversarial generation. `evaluation.comparable_budget_id` is an explicit comparison identifier, not an automatic equivalence test.
* `attack.budget_mode: native | unbounded` selects the supported perturbation-radius treatment. The `attack.physical_finalizer: auto | continuous | lattice | hard_linf_budget_aware` setting controls physical conversion after generation. Neither setting overrides the independent gatekeeper, and unsupported combinations are rejected during configuration validation.

---

## 5. Operational Workflows

The examples below illustrate experiment configuration. Use the registered external dataset root and the same experiment directory across related actions. A fixed qualified split such as seed 1 uses the committed conversation-group-disjoint membership (nominal 64/16/20). It is not the official test protocol or proof of capture independence.

```bash
export CICIOMT2024_ROOT=/absolute/path/to/accepted/production-v2
EXPERIMENT="$(pwd)/runs/experiment_example"
```

### 5.1 Target NIDS Training (Clean, AT, TRADES, & Empirical AT)

#### Standard Training (Clean Baseline)
```bash
python src/main.py action=train_nids model=mlp dataset=ciciomt2024 \
  experiment_dir="$EXPERIMENT" \
  budget=research seed_roles.split=42 'seeds=[1,2,3,4,5]' \
  gpu=cpu
```

Train an independent surrogate within the same experiment using `model=jmila_surrogate`. It needs separate learned weights and its own checkpoint, even when both models use the same record split.

#### PyTorch Adversarial Training (PGD-AT & TRADES)
Select the training configuration before starting a fresh target experiment. For example:

```bash
python src/main.py action=train_nids model=mlp model/training=trades_at \
  experiment_dir="$EXPERIMENT" \
  budget=research seed_roles.split=42 'seeds=[1,2,3,4,5]' gpu=cpu
```

For PGD adversarial training use a supported PyTorch training configuration with `model.training.defense_mode=pgd` and explicitly defined `model.training.pgd_epsilon`, `pgd_alpha` and `pgd_steps`. Do not treat TRADES and PGD-AT as interchangeable objectives.

#### Empirical Adversarial Training for Sklearn Targets (EAT)
For Random Forest, the two distinct projected empirical training groups use an independently trained differentiable surrogate to produce malicious TRAIN augmentations. The PGD variant uses a cross-entropy inner objective, while the TRADES variant uses a KL inner objective. The shared physical projector finalizes the proposals before the independent gatekeeper admits them. The RF is fitted conventionally on clean TRAIN and admitted examples with their original labels; neither method differentiates through the forest or applies the neural outer TRADES objective.

```bash
python src/main.py action=train_nids model=random_forest model/training=rf_empirical_pgd_ce \
  experiment_dir="$EXPERIMENT" \
  budget=research seed_roles.split=42 'seeds=[1,2,3,4,5]' gpu=cpu
```

For the KL variant, replace the training group with `model/training=rf_empirical_trades_kl`. The default augmentation ratio is relative to malicious TRAIN records, not all TRAIN rows. The generic `empirical_at` group remains available but is distinct from these two projected variants. See the [training parameters](CONFIGURATION.md#model-and-training-parameters).

#### Inference-Time Detector Fitting
After registering the target and independent source models, fit the Lee multilayer detector on TRAIN statistics and matched VALIDATION pairs:

```bash
python src/main.py action=calibrate_detector model=mlp detector=lee_multilayer \
  experiment_dir="$EXPERIMENT" \
  budget=research seed_roles.split=42 'seeds=[1,2,3,4,5]' gpu=cpu
```

For Random Forest, the equivalent post-hoc action selects `rf_ensemble`. For example, with registered clean RF target seed 1 and independent surrogate seed 11 on split 1:

```bash
python src/main.py action=calibrate_detector model=random_forest detector=rf_ensemble \
  experiment_dir="$EXPERIMENT" seed_roles.split=1 seed_roles.target=1 \
  seed_roles.surrogate=11 seed_roles.detector=1 'seeds=[1]' gpu=cpu
```

For a projected RF target, include its original `model/training=rf_empirical_pgd_ce` or `model/training=rf_empirical_trades_kl` group and matching model parameters. A detector is attached to one frozen target's registered checkpoint; the target and surrogate are not retrained by this action. The detector slot beside `nids.pt` is `detector.pt`; an occupied slot cannot be overwritten. Use a distinct experiment version if another detector is needed for the same target. A missing calibrated detector causes automatic evaluation planning to hold, rather than fitting or silently bypassing it. The explicit calibration action can use an existing compatible target with an empty slot.

Both calibrated detectors use TRAIN class-conditional Gaussian statistics and matched VALIDATION pairs from an independent surrogate, with physical admission and source/target encoder effect checks. Rejected proposals are not calibration positives. RF uses a deterministic class-stratified calibration cap (256 per class by default) and reserves at least 20% of each validation class. The RF score combines per-tree nearest-class Mahalanobis confidence through a fitted logistic model; gradient preprocessing is disabled. A higher score denotes the admitted modified class, not an operational alert probability or an improvement in the RF classifier.

| RF training group | Detector disabled | `detector=rf_ensemble` |
| :--- | :--- | :--- |
| `sklearn` (clean) | Supported | Synthetic registered lifecycle verified |
| `rf_empirical_pgd_ce` | Bounded real qualification | Bounded real registered fit and reload |
| `rf_empirical_trades_kl` | Bounded real qualification | Bounded real registered fit and reload |

The real detector qualification uses eight-tree smoke targets; a 100-tree numerical test checks the per-tree feature and covariance geometry. The clean RF research-budget checkpoint and detector effectiveness on held-out adversarial observations have not been qualified by these checks.

---

### 5.2 Attack Model Training (Generative / Surrogates)
Offline generators such as A2PM, NIDS-GAN and TDTCE require separately registered TRAIN fitting before evaluation. Example:

```bash
python src/main.py action=train_attack attack=tdtce model=mlp \
  experiment_dir="$EXPERIMENT" \
  budget=research seed_roles.split=42 'seeds=[1,2,3,4,5]' gpu=cpu
```

AMD-GAN has a separate distributional-stress action (`action=evaluate_distribution_stress`) and is excluded from the current per-flow benchmark. Transformer-GAN is registered as a placeholder and is not part of attack-effectiveness comparisons.

---

### 5.3 Adversarial Evaluation & Detection

#### Evaluating Evasion & Enabling the Detector
A registered transfer attack loads the independently fitted source and frozen target from the same experiment:

```bash
python src/main.py action=evaluate_attack model=mlp attack=pgd \
  attack.budget_mode=native attack.physical_finalizer=hard_linf_budget_aware \
  experiment_dir="$EXPERIMENT" \
  budget=research seed_roles.split=42 'seeds=[1,2,3,4,5]' gpu=cpu
```

Use `detector=lee_multilayer` for compatible PyTorch targets or `detector=rf_ensemble` for RF targets after the corresponding detector is registered. The detector is scored separately from the classifier; no operational threshold or prediction override is applied. An `unbounded` attack treatment removes a supported hard perturbation radius, **not** physical domains, immutable fields, ownership, query limits or independent gatekeeping. Record the selected finalizer alongside each result.

#### Large-Dataset Memory Safety & Subsampling
For disposable diagnostics, `budget=smoke` and a fixed sample-selection seed reduce work while retaining accounting:

```bash
python src/main.py action=evaluate_attack model=mlp attack=pgd budget=smoke \
  evaluation.max_samples=128 evaluation.sample_selection_seed=0 \
  experiment_dir="$EXPERIMENT" \
  'seeds=[1]' gpu=cpu
```

Research evaluations use the complete registered TEST membership, not sample-capped smoke results.

---

### 5.4 Fast Smoke Testing
Use a separate synthetic experiment and `budget=smoke` for CPU integration tests. A synthetic dataset must still satisfy the physical packet schema and the generator's required class support. No smoke run establishes attack efficacy on the genuine CICIoMT2024 corpus.

```bash
python src/main.py action=train_nids model=mlp budget=smoke gpu=cpu \
  'seeds=[1]' dataset.params.path="$(pwd)/data/synthetic-smoke.parquet"
```

The initial training action prints the registered experiment directory. Reuse that exact `experiment_dir` for subsequent synthetic attack or detector commands.

---

## 6. Evaluation Metrics & Statistical Protocol

### Imbalance-Aware Defense Metrics
* **Matthews Correlation Coefficient (MCC):** Balanced summary of classification performance on imbalanced labels.
* **False Alarm Rate (FAR) & Detection Rate (DR):** Classifier false-positive and malicious-detection rates on the declared evaluation population.
* **Confusion Matrices:** Keep full registered class support and separate clean/attacked populations.

### Attacker Performance Metrics
* **Feasible Attack Success Rate (ASR):** Gate-accepted targeted-benign evasions divided by all initially correctly classified malicious attempts, **including rejected proposals as failures**. A malicious-to-malicious change is not benign evasion.
* **Realizability Rate (RR):** Fraction of attempted adversarial candidates accepted by the independent physical gatekeeper.
* **Conditional ASR:** Measures successes among feasible eligible attempts. Unlike primary feasible ASR, its denominator excludes rejected candidates. Undefined rates remain missing rather than being replaced with zero.
* **Final-budget diagnostics:** Report optimizer-origin, physical-conversion and finalizer-induced hard-budget violations, including violations corrected by finalization. Rejected attempts and source-query costs remain counted.
* **Detector AUROC:** Measures how well the detector separates clean and adversarial samples. Detector scores are reported separately and do not automatically change classifier predictions or ASR.

### Statistical Protocol
Registered TRAIN, VALIDATION and TEST memberships are recorded alongside independent target and surrogate checkpoint identities, attack seeds, finalization choices and generation costs. For a fixed registered group-disjoint nominal 64/16/20 split, use `data_split.test_fraction=0.2`, `data_split.validation_fraction=0.2` and `seed_roles.split=42`. The records still come from the same corpus, so running five worker seeds does not make them independent capture groups. Statistical tests and confidence intervals need a suitable sampling design and explicit assumptions about dependence. Synthetic tests and smoke runs are useful for verifying the workflow, but they do not measure genuine-data attack effectiveness.

See the [configuration reference](CONFIGURATION.md) for exact split, query and evaluation controls.

---

## 7. Extending the Framework (Developer Guide)

New components use the existing registry and interfaces. The examples below show the basic structure, while the registered implementations and tests provide further details on construction and validation.

### Adding a New Attack
Create a file under `src/attacks/feature_space/my_attack.py`:

```python
from attacks.base import FeatureSpaceAttack, AttackResult
from core.registry import register_attack
import torch

@register_attack("my_custom_attack")
class MyCustomAttack(FeatureSpaceAttack):
    def generate(self, x, y, **kwargs) -> AttackResult:
        # Implementation logic...
        # Ensure intermediate autograd tensors are detached
        return AttackResult(adversarial=x_adv.detach())
```

### Adding a Custom Constraint
Add custom protocol validation rules to `src/constraints/rules.py`:

```python
from constraints.rules import ConstraintRule, RuleViolation
import numpy as np
from dataclasses import dataclass

@dataclass(frozen=True)
class CustomWindowRule(ConstraintRule):
    name: str = "custom_window_check"
    def check(self, x: np.ndarray, feature_index: dict) -> RuleViolation | None:
        # Physical domain checks...
        return None
```

### Adding a New Inference-Time Detector
Create a detector plugin under `src/defenses/my_detector.py`:

```python
from defenses.base import BaseDetector
from core.registry import register_detector
from models.wrapper import ModelWrapper
from torch.utils.data import DataLoader
import numpy as np

@register_detector("my_custom_detector")
class CustomDetector(BaseDetector):
    def fit(self, dataloader: DataLoader, wrapper: ModelWrapper) -> "CustomDetector":
        # Extract features and fit statistics
        return self

    def score(self, x: np.ndarray, wrapper: ModelWrapper) -> np.ndarray:
        # Return anomaly scores (higher score = more anomalous)
        return np.zeros(len(x))

    def state_dict(self) -> dict:
        return {"fitted_params": ...}

    def load_state_dict(self, state: dict) -> None:
        pass
```

---

## 8. Credits & Acknowledgements

This framework builds upon concepts and foundational implementations from open-source research in adversarial machine learning:

* **Literature Reference:**
  * **Paper:** *Adversarial Robustness of Deep Learning-Based Intrusion Detection Systems: A Systematic Literature Review* - Winanto et al., IEEE Access 2026
* **TDTCE (Time-Conditioned Diffusion):**
  * **Paper:** *TDTCE: generating adversarial instances against NIDS via diffusion model* - Sui et al., The Computer Journal 2026
  * **Repository:** [https://github.com/HHLinlife/TDTCE](https://github.com/HHLinlife/TDTCE)
* **AMD-GAN**
  * **Paper:** *Adversarial red teaming and imbalance correction in heterogeneous NIDS: A class-specific adaptive GAN framework* - Lara et al., Journal of Information Security and Applications 2026
  * **Repository:** [https://github.com/antoniol00/AMD-GAN](https://github.com/antoniol00/AMD-GAN)
* **A2PM**
  * **Paper:** *Adaptative Perturbation Patterns: Realistic Adversarial Learning for Robust Intrusion Detection* - Vitorino et al., Future Internet 2022
  * **Repository:** [https://github.com/vitorinojoao/a2pm](https://github.com/vitorinojoao/a2pm)
* **Transformer-GAN**
  * **Paper:** *Transformer or Autoencoder? Who is the ultimate adversary for attack detectors?* - Laudanna et al., International Journal of Information Security 2025
* **NIDS-GAN**
  * **Paper:** *Generating Practical Adversarial Network Traffic Flows Using NIDSGAN* - Zolbayara et al., arXiv preprint 2022
* **Mirage**
  * **Paper:** *Mirage: Evading Online Network Traffic Analyzers Via Deep Reinforcement Learning* - Li et al., SSRN preprint 2025
  * **Repository:** [https://github.com/SecTeamPolaris/Mirage](https://github.com/SecTeamPolaris/Mirage)
* **DeepRED**
  * **Paper:** *DeepRed: A Deep Learning–Powered Command and Control Framework for Multi-Stage Red Teaming Against ML-based Network Intrusion Detection Systems* - Hajizadeh et al., 19th USENIX WOOT Conference on Offensive Technologies (WOOT 25). 2025
  * **Repository:** [https://github.com/Mehrdad-hajizadeh/DeepRed-C2](https://github.com/Mehrdad-hajizadeh/DeepRed-C2)
* **TRADES Adversarial Training:**
  * **Paper:** *Theoretically Principled Trade-off between Robustness and Accuracy* - Zhang et al., ICML 2019
  * **Repository:** [https://github.com/yaodongyu/TRADES](https://github.com/yaodongyu/TRADES)
* **Deep Mahalanobis Detector:**
  * The `detector=lee_multilayer` configuration fits neural hidden features. The RF adaptation `detector=rf_ensemble` substitutes actual tree leaf class-probability vectors, retains the shared class-conditional Gaussian and logistic ensemble, and omits gradient preprocessing. It is not exact neural Lee. Both calibrate on matched, physically admitted VALIDATION pairs. See [detector parameters](CONFIGURATION.md#detectors).
  * **Paper:** *A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks* - Lee et al., NeurIPS 2018
  * **Repository:** [https://github.com/pokaxpoka/deep_Mahalanobis_detector](https://github.com/pokaxpoka/deep_Mahalanobis_detector)
