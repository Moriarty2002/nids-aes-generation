# **README\_MODELS**

This document defines the architectural requirements, training constraints, and wrapper contracts for all target NIDS and surrogate models within the NIDS benchmarking framework. It ensures seamless integration with both differentiable (PyTorch) and non-differentiable (scikit-learn) models while preventing target leakage during attack generation.

# **1\. Core Architecture: The ModelWrapper**

To support diverse model types seamlessly across the evaluation pipeline, all models must be wrapped in an implementation of ModelWrapper (see wrapper.py). This abstract base class unifies the interface for inference, feature extraction, and gradient access.

## **Wrapper Capabilities**

Every wrapper explicitly advertises its capabilities via the ModelCapabilities dataclass:

* differentiable: Can the model compute gradients natively?  
* gradient\_input: Can the model provide gradients with respect to the input features?  
* probabilistic\_output: Does the model output probabilities (e.g., via predict\_proba)?  
* model\_family: Identifies the underlying framework (e.g., "pytorch", "sklearn").

## **Available Implementations**

* **PyTorchModelWrapper:** Automatically wraps nn.Module objects. It enables gradient access (get\_gradients), extracts penultimate features by hooking into the final nn.Linear layer (extract\_features), and manages device placement.  
* **SklearnModelWrapper:** Wraps scikit-learn estimators (e.g., RandomForestClassifier). Since these are non-differentiable, get\_gradients raises an exception. extract\_features is implemented to extract margins from linear models, tree margins from ensembles, or hidden layer activations from MLPs.

# **2\. Implementing New NIDS Models**

All new target or surrogate NIDS models must be registered using the @register\_nids("model\_name") decorator.

## **A. PyTorch Models (e.g., MLP, Transformer)**

* Inherit from torch.nn.Module.  
* The forward method must accept a torch.Tensor of shape (Batch, Features) or (Batch, Sequence, Features) depending on the dataset.  
* The model must output raw logits (not softmax probabilities).  
* Do not apply sigmoid or softmax in the forward method; the PyTorchModelWrapper handles probability conversion internally.  
* Ensure the final classification layer is an nn.Linear module to allow the PyTorchModelWrapper to automatically hook into it for extract\_features.

## **B. Scikit-Learn Models (e.g., Random Forest)**

* Inherit from the relevant scikit-learn class (e.g., RandomForestClassifier).  
* Add the requires\_flatten \= True attribute if the model requires a 2D input (Batch, Features) but operates on a sequential dataset (the dataset will flatten the sequence).  
* Override the fit method to explicitly enforce shape constraints and validate the input dimension against self.input\_dim.

# **3\. Training & Defense Architecture**

The framework provides a centralized train\_classifier function (trainer.py) for all PyTorch models.

## **Defense Modes**

* **none:** Standard empirical risk minimization (ERM).  
* **pgd:** Standard adversarial training. The trainer injects a PGD loop inside the training step.  
* **trades:** TRADES adversarial training, optimizing the trade-off between natural accuracy and robust KL-divergence.

## **The Perturbation Mask (PerturbationMaskFn)**

During adversarial training (pgd or trades), the inner maximization step must respect the physical constraints of the problem space (e.g., not modifying victim-owned packets or padding).

* The trainer accepts a perturbation\_mask\_fn which returns a detached binary 0/1 mask on the model's device.  
* The inner maximization loops explicitly multiply the perturbation delta by this mask at every ascent and projection step.  
* This ensures that adversarial training defenses do not inadvertently learn to rely on illegal physical perturbations.

# **4\. agent\_directives**

The following directives MUST be strictly followed by any LLM or AI agent generating, modifying, or debugging model code in this repository:

* **Target Leakage:** You MUST NOT allow an attack's offline training loop or generative process to query the train\_classifier function or the target model's get\_gradients method. If black-box evasion is required, you must instantiate and train a local surrogate model using only the provided dataset partition.  
* **PyTorch Logits:** When implementing a PyTorch NIDS, your forward method MUST return raw logits. Do not apply activation functions like softmax or sigmoid to the final output.  
* **Scikit-Learn Flattening:** When implementing a scikit-learn NIDS, you MUST set requires\_flatten \= True if the dataset produces 3D sequences (B, T, F).  
* **Gradient Fallbacks:** When implementing attacks against non-differentiable models (SklearnModelWrapper), you MUST NOT call get\_gradients. You must use black-box strategies (e.g., query-based, surrogate-based, or problem-space heuristics).  
* **Feature Extraction:** Do NOT manually implement feature extraction logic inside custom PyTorch models unless they lack a final nn.Linear layer. Rely on PyTorchModelWrapper.extract\_features(). If a custom architecture is used without nn.Linear, implement a penultimate\_features(x) method returning a batch-first tensor.


## 5. Deterministic model fitting and split provenance

`ModelWrapper.fit()` is the public fitting boundary. PyTorch loaders may shuffle under an explicit seed; sklearn estimators must receive a **non-shuffled** loader because training example order can affect seeded bootstrap algorithms. The model checkpoint includes the exact split-manifest hash, and a small training provenance sidecar permits offline generators to check that hash without loading multi-GB estimator weights. EAT may fit the classifier on clean+feasible adversarial *training* examples; Mahalanobis reference fitting must use the original clean training subset only.


## Versioned experiment storage

Training and evaluation artifacts now use the same explicit `experiment_dir` and
seed-specific immutable checkpoint registry. See `src/EXPERIMENT_RUNS.md`.
This storage change does not alter the dataset physical representation,
model mathematics, admission constraints, or reported benchmark denominators.

## Masked transfer gradients (research-integrity update)

A feature attack optimizing against a sequence surrogate must use the
wrapper's differentiable forward API with its explicit packet-validity mask,
including checks after updates. FGSM/BIM/C&W/DeepFool were corrected to follow
the same occupancy contract as PGD. A direct call to the underlying sequence
`nn.Module` without `valid_mask` is not a valid transfer optimization.

## Primary defense fidelity qualification (November 2026)

The static [attack-and-defense fidelity inventory](../attacks/PRIMARY_METHOD_FIDELITY.csv)
records the corresponding primary references and complete local YAML defaults.
PGD-AT uses masked CE inner ascent/outer descent; TRADES-AT uses natural CE
plus `beta * KL(clean || adversarial)` with an inner KL maximization.
The inventory records `default.yaml` for PGD-AT as shared baseline settings;
**PGD-AT requires the explicit `model.training.defense_mode=pgd` override**,
whereas that YAML by itself defaults to `none`.
`beta=6`, native ε and step counts are **local training recipes**, not verified
optima on CICIoMT2024. Sklearn empirical AT is authorized-surrogate generated,
independently gatekept *data augmentation*, **not** model-specific TRADES or
its theoretical guarantee. The diagnostic Mahalanobis baseline uses one fitted
feature layer; the registered Lee adaptation uses multiple layers and VAL
calibration. Their AUROC describes auxiliary score discrimination, not mitigation
by thresholded blocking. Training defenses
may have different target weights and therefore separate eligible-ASR supports;
compare exact held-out IDs and full-test clean cost. No source revision can
silently reuse a checkpoint under the immutable experiment registry.

## Multi-layer Mahalanobis: verified components and activation boundary

`defenses/multilayer_mahalanobis.py` implements Lee et al. (NeurIPS 2018)
class-specific means/tied covariance across **executed neural-layer endpoints**,
validation-fitted logistic combination, and optional per-layer signed input-gradient
confidence preprocessing (paper Algorithm 1). It is an **opt-in research component**,
not enabled by the standard `train_nids` detector configuration.

- **MLP:** genuine hidden linear outputs; **CNN:** masked-normalization outputs
  at each *actual pooled temporal resolution*; **Transformer:** executed input
  projection and encoder-block outputs; **BiLSTM:** genuine bidirectional hidden
  states for each of at least two recurrent layers. Unsupported neural topologies
  and sklearn models fail closed rather than inventing intermediate features.
- `fit(..., registered_train_ids=..., registered_split_manifest_sha256=...)`
  checks the **observed** ID stream twice against the declared authorized train
  partition. `calibrate(..., registered_validation_ids=...,
  registered_split_manifest_sha256=..., attack_source=...)` checks two actual
  validation ID streams, their exact digest and train/validation disjointness.
  The enclosing workflow must still verify the **registry's** signed canonical
  split before passing it; a manually chosen digest alone is not registry proof.
- Fitted target model state bytes are fingerprinted with the existing
  `frozen_model_state_sha256` implementation and verified at every scoring call.
  State format v2 retains layer order/dimensions, trained target identity,
  membership digests and selected preprocessing magnitude.
- With positive `preprocessing_magnitude`, scoring requires an explicit
  `score_perturbation_mask` denying immutable, victim-owned and padded features.
  The gradient step exists **only within virtual normalized detector scoring**:
  it does not edit physical float64 source packets or authorize attack-time
  target gradients. Component counters distinguish detector gradient forwards
  from plain detector inference and are integrated into evaluator telemetry.
  These observed model-forward costs do not establish deployment latency.

**Registered source-adapted detector:** after independent target/surrogate
training in the same experiment, use `action=calibrate_detector
detector=lee_multilayer`. The workflow fits clean-TRAIN Gaussians, generates
VAL calibration candidates using only the independently pretrained surrogate,
applies the independent physical gate and publishes a target-bound v2 scorer.
Controlled F4 tests cover calibration/reload, held-out AUROC, model-state
binding and separate scoring/gradient costs; the independent mask-correction
review accepts this bounded G1 route. Local endpoints, pooling, ridge,
logistic settings and score scaling remain declared adaptations.
`mahalanobis` stays a separate single-layer diagnostic. No traffic-blocking
policy, original-author numerical parity or genuine-data G2 efficacy is certified.
