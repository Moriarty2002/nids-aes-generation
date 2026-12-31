# Attack parameter reference

The tables below list the fields and default values from `src/configs/attack/*.yaml`. They cover published attack mechanisms and their NIDS-specific adaptations. The defaults are starting values rather than verified optimal settings for CICIoMT2024. Final candidate feasibility is decided by the independent physical gatekeeper. Dataset, model, detector and experiment options are covered in the [configuration reference](../../CONFIGURATION.md).

## Budget modes and physical finalization

`budget_mode: native` keeps the method's registered hard perturbation radius, where one exists. The `unbounded` setting removes that radius for supported methods, while physical field ranges, packet ownership, model access and query limits still apply. Setting epsilon to zero does not enable unbounded mode. Some attacks already operate without a hard final Lp radius, and unsupported mode combinations are rejected.

`evaluation.attack_access=transfer` is an isolation policy, not a claim that every transfer method uses gradients. A2PM and NIDS-constrained Pointwise use surrogate decision queries; TDTCE and Transformer-GAN have distinct training-time surrogate dependencies. Oracle inference and gradient costs are separately metered. Model-independent benign centroid drift uses no surrogate or target feedback for generation.

`physical_finalizer: auto` selects the method's default finalization policy. The `continuous` setting does not round to an integer lattice, while `lattice` applies physical rounding and clipping. For compatible hard-Linf attacks, `hard_linf_budget_aware` selects a legal physical candidate within the registered norm budget. This final step does not replace projection inside the optimizer or the independent gatekeeper.

## Feature-space attack profiles

The physical packet-field indices follow `PL=0`, `IAT=1`, `DIR=2`, `WIN=3`, `FLG=4`, `TTL=5` for profiles that specify index arrays. Immutable field constraints are always checked independently.

### A2PM pattern fields

Each entry in `params.patterns` is an ordered pattern definition. The default list contains an interval pattern followed by a combination pattern. The fields below describe the elements within that YAML list rather than additional top-level settings.

| Pattern field | Meaning |
| :--- | :--- |
| `type` | `interval` or `combination` perturbation rule. |
| `features` | Packet-feature indices considered by the rule. |
| `locked_features` | Coordinates excluded from changes by a combination rule. |
| `probability` | Probability of selecting the pattern. |
| `ratio` | Initial interval perturbation magnitude. |
| `max_ratio` | Maximum allowed interval perturbation magnitude. |

### `attack/fgsm.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `budget_mode` | `native` | `native` keeps the registered hard radius. `unbounded` removes it for supported attack variants. |
| `name` | `fgsm` | Registered component or experiment-budget identifier. |
| `epsilon` | `0.10` | Perturbation radius in native mode. A supported unbounded variant may still use this value to set its step magnitude. |
| `targeted` | `true` | Whether optimizer uses targeted rather than untargeted loss. |
| `target_label` | `0` | Requested target class. When null, the evaluator generally uses the registered benign class. |
| `clip_min` | `null` | Optional normalized-feature lower clipping limit. |
| `clip_max` | `null` | Optional normalized-feature upper clipping limit. |
| `immutable_features` | `${dataset.immutable_features}` | Fields that attacks cannot modify. The independent gatekeeper checks them. |
| `clip_ranges` | `${dataset.clip_ranges}` | Physical field bounds used during attack generation. The independent gatekeeper applies the final checks. |
| `physical_finalizer` | `hard_linf_budget_aware` | Physical finalization applied after generation. Select `auto`, `continuous`, `lattice` or `hard_linf_budget_aware` where supported. |
| `variant` | `eps${attack.epsilon}_${attack.physical_finalizer}` | Immutable human-readable configuration identity used for artifacts. |

### `attack/bim.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `budget_mode` | `native` | `native` keeps the registered hard radius. `unbounded` removes it for supported attack variants. |
| `name` | `bim` | Registered component or experiment-budget identifier. |
| `epsilon` | `0.10` | Perturbation radius in native mode. A supported unbounded variant may still use this value to set its step magnitude. |
| `alpha` | `0.02` | Gradient step size or a method-specific optimization coefficient. |
| `steps` | `10` | Number of iterative attack updates. |
| `targeted` | `true` | Whether optimizer uses targeted rather than untargeted loss. |
| `target_label` | `0` | Requested target class. When null, the evaluator generally uses the registered benign class. |
| `clip_min` | `null` | Optional normalized-feature lower clipping limit. |
| `clip_max` | `null` | Optional normalized-feature upper clipping limit. |
| `clip_ranges` | `${dataset.clip_ranges}` | Wire-derived physical clipping ranges. |
| `immutable_features` | `${dataset.immutable_features}` | Fields that attacks cannot modify. The independent gatekeeper checks them. |
| `variant` | `eps${attack.epsilon}_alpha${attack.alpha}_steps${attack.steps}` | Immutable human-readable configuration identity used for artifacts. |
| `physical_finalizer` | `hard_linf_budget_aware` | Physical finalization applied after generation. Select `auto`, `continuous`, `lattice` or `hard_linf_budget_aware` where supported. |

### `attack/pgd.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `budget_mode` | `native` | `native` keeps the registered hard radius. `unbounded` removes it for supported attack variants. |
| `name` | `pgd` | Registered component or experiment-budget identifier. |
| `epsilon` | `0.10` | Perturbation radius in native mode. A supported unbounded variant may still use this value to set its step magnitude. |
| `alpha` | `0.01` | Gradient step size or a method-specific optimization coefficient. |
| `steps` | `40` | Number of iterative attack updates. |
| `targeted` | `true` | Whether optimizer uses targeted rather than untargeted loss. |
| `target_label` | `0` | Requested target class. When null, the evaluator generally uses the registered benign class. |
| `clip_min` | `null` | Optional normalized-feature lower clipping limit. |
| `clip_max` | `null` | Optional normalized-feature upper clipping limit. |
| `physical_finalizer` | `hard_linf_budget_aware` | Physical finalization applied after generation. Select `auto`, `continuous`, `lattice` or `hard_linf_budget_aware` where supported. |
| `clip_ranges` | `${dataset.clip_ranges}` | Physical field bounds used during attack generation. The independent gatekeeper applies the final checks. |
| `immutable_features` | `${dataset.immutable_features}` | Fields that attacks cannot modify. The independent gatekeeper checks them. |
| `variant` | `eps${.epsilon}_steps${.steps}` | Immutable human-readable configuration identity used for artifacts. |

### `attack/cw.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `budget_mode` | `native` | `native` keeps the registered hard radius. `unbounded` removes it for supported attack variants. |
| `name` | `cw` | Registered component or experiment-budget identifier. |
| `targeted` | `true` | Whether optimizer uses targeted rather than untargeted loss. |
| `target_label` | `null` | Requested target class. When null, the evaluator generally uses the registered benign class. |
| `confidence` | `0.0` | Requested target-class logit margin in the C&W objective. |
| `learning_rate` | `0.01` | Optimizer learning rate. |
| `max_steps` | `100` | Maximum continuous optimizer steps per penalty-search stage. |
| `binary_search_steps` | `5` | Stages adapting the objective penalty constant. |
| `initial_const` | `0.01` | Starting C&W constraint-penalty multiplier. |
| `abort_early` | `true` | Stop iterations when loss ceases improving. |
| `abort_check_every` | `3` | Iterations between early-stop checks. |
| `clip_min` | `null` | Optional normalized-feature lower clipping limit. |
| `clip_max` | `null` | Optional normalized-feature upper clipping limit. |
| `immutable_features` | `${dataset.immutable_features}` | Fields that attacks cannot modify. The independent gatekeeper checks them. |
| `clip_ranges` | `${dataset.clip_ranges}` | Physical field bounds used during attack generation. The independent gatekeeper applies the final checks. |
| `variant` | `steps${attack.max_steps}_bs${attack.binary_search_steps}_c${attack.initial_const}` | Immutable human-readable configuration identity used for artifacts. |
| `physical_finalizer` | `lattice` | Physical finalization applied after generation. Select `auto`, `continuous`, `lattice` or `hard_linf_budget_aware` where supported. |

### `attack/deepfool.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `budget_mode` | `native` | `native` keeps the registered hard radius. `unbounded` removes it for supported attack variants. |
| `name` | `deepfool` | Registered component or experiment-budget identifier. |
| `target_label` | `null` | Requested target class. When null, the evaluator generally uses the registered benign class. |
| `max_steps` | `50` | Maximum optimizer iterations. |
| `overshoot` | `0.02` | Factor to step beyond estimated decision boundary. |
| `gradient_epsilon` | `1e-12` | Small stability constant preventing divisions by zero. |
| `clip_min` | `null` | Optional normalized-feature lower clipping limit. |
| `clip_max` | `null` | Optional normalized-feature upper clipping limit. |
| `immutable_features` | `${dataset.immutable_features}` | Fields that attacks cannot modify. The independent gatekeeper checks them. |
| `variant` | `steps${attack.max_steps}_over${attack.overshoot}` | Immutable human-readable configuration identity used for artifacts. |
| `physical_finalizer` | `auto` | Physical finalization applied after generation. Select `auto`, `continuous`, `lattice` or `hard_linf_budget_aware` where supported. |

### `attack/jsma.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `budget_mode` | `native` | `native` keeps the registered hard radius. `unbounded` removes it for supported attack variants. |
| `name` | `jsma` | Registered component or experiment-budget identifier. |
| `targeted` | `true` | Whether optimizer uses targeted rather than untargeted loss. |
| `target_label` | `null` | Requested target class. When null, the evaluator generally uses the registered benign class. |
| `theta` | `0.1` | Magnitude of each saliency-selected feature modification. |
| `max_perturbed_features` | `null` | Explicit count cap for modified coordinates, or null for ratio cap. |
| `max_perturbation_ratio` | `0.1` | Maximum fraction of input features that may be changed. |
| `max_iterations` | `null` | Maximum saliency iterations if specified. When null, the attack uses its own limits. |
| `jacobian_batch_size` | `4` | Feature blocks processed during Jacobian estimation. |
| `direction` | `auto` | Direction of saliency search (`auto` resolves from target). |
| `clip_min` | `null` | Optional normalized-feature lower clipping limit. |
| `clip_max` | `null` | Optional normalized-feature upper clipping limit. |
| `clip_ranges` | `${dataset.clip_ranges}` | Wire-derived physical clipping ranges. |
| `immutable_features` | `${dataset.immutable_features}` | Fields that attacks cannot modify. The independent gatekeeper checks them. |
| `saliency_epsilon` | `1e-12` | Numerical tolerance when comparing saliency values. |
| `variant` | `theta${attack.theta}_l0${attack.max_perturbation_ratio}` | Immutable human-readable configuration identity used for artifacts. |
| `physical_finalizer` | `lattice` | Physical finalization applied after generation. Select `auto`, `continuous`, `lattice` or `hard_linf_budget_aware` where supported. |

### `attack/nids_constrained_pointwise.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `budget_mode` | `native` | `native` keeps the registered hard radius. `unbounded` removes it for supported attack variants. |
| `name` | `nids_constrained_pointwise` | Registered component or experiment-budget identifier. |
| `immutable_features` | `${dataset.immutable_features}` | Fields that attacks cannot modify. The independent gatekeeper checks them. |
| `clip_ranges` | `${dataset.clip_ranges}` | Physical field bounds used during attack generation. The independent gatekeeper applies the final checks. |
| `epsilon` | `0.03` | Registered NIDS-specific hard Linf radius for the native adaptation. |
| `init_queries` | `10` | Maximum initial candidate-search query budget. |
| `max_queries` | `1000` | Total allowed surrogate query records. |
| `binary_steps` | `10` | Refinement binary search steps. |
| `target_label` | `0` | Requested target class. When null, the evaluator generally uses the registered benign class. |
| `variant` | `uniform_packet_pointwise_eps${.epsilon}_init${.init_queries}_q${.max_queries}_bs${.binary_steps}` | Immutable human-readable configuration identity used for artifacts. |
| `physical_finalizer` | `auto` | Physical finalization applied after generation. Select `auto`, `continuous`, `lattice` or `hard_linf_budget_aware` where supported. |

**A2PM:** ordered physical perturbation patterns, not a generic unconstrained gradient attack.

### `attack/a2pm.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `budget_mode` | `native` | `native` keeps the registered hard radius. `unbounded` removes it for supported attack variants. |
| `name` | `a2pm` | Registered component or experiment-budget identifier. |
| `variant` | `a2pm_v5_int${.params.patterns.0.probability}_comb${.params.patterns.1.probability}_r${.params.patterns.0.ratio}_max${.params.patterns.0.max_ratio}_pat${.params.patience}_iter${.params.max_iterations}` | Immutable human-readable configuration identity used for artifacts. |
| `params.patterns` | `[{"type":"interval","features":[1],"probability":0.6,"ratio":0.1,"max_ratio":0.3},{"type":"combination","features":[0,2,3,4,5],"locked_features":[2,4],"probability":0.4}]` | Ordered perturbation pattern definitions, including probability and method-specific editable coordinates. |
| `params.class_patterns` | `{}` | Optional per-class overrides for ordered perturbation patterns. |
| `params.max_iterations` | `20` | Maximum ordered pattern attempts per generated example. |
| `params.patience` | `0` | Number of patience checks before early stopping. Zero disables the early-stop condition. |
| `params.target_label` | `0` | Desired benign class for this adapted method. |
| `physical_finalizer` | `continuous` | Physical finalization applied after generation. Select `auto`, `continuous`, `lattice` or `hard_linf_budget_aware` where supported. |
| `immutable_features` | `["DIR","FLG"]` | Fields that attacks cannot modify. The independent gatekeeper checks them. |
| `checkpoint` | `${experiment_dir}/checkpoints/generators/${attack.name}/${attack.variant}/seed{seed}.pt` | Registered artifact path, with `{seed}` replaced by the worker seed where applicable. |

### `attack/benign_centroid_drift.yaml`

This model-independent, first-sender-side attack fits an occupied/applicable physical float64 centroid exclusively from registered benign TRAIN records. It makes no surrogate or target-model query during fitting or proposal generation. DIR=0 is treated as attacker-owned under the owner's explicit first-sender threat-model assumption, not as independently authenticated packet ownership. The local YAML cites Atif & Ali (2026), Section 3.5; paper/code parity has not been independently established. The independent physical gatekeeper remains decisive.

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `name` | `benign_centroid_drift` | Registered model-independent generator. |
| `variant` | `masked_packet_centroid_v1` | Human-readable checkpoint variant identity. |
| `budget_mode` | `native` | Interpolation strength is not an Lp radius. |
| `physical_finalizer` | `lattice` | Physical lattice finalization followed by independent admission. |
| `immutable_features` | `["DIR","FLG"]` | Immutable directional and flag fields. |
| `params.strength` | `0.2` | Fraction of the distance toward the fitted benign centroid. |
| `params.target_label` | `0` | Benign class used for TRAIN centroid fitting. |
| `checkpoint` | `${experiment_dir}/checkpoints/generators/${attack.name}/${attack.variant}/seed{seed}.pt` | Registered experiment-local generator artifact path. |

Use `evaluation.attack_access=model_independent` with `surrogate_model.enabled=false` for the registered evaluation workflow. This entry does not imply published-method equivalence or a research-qualified result.

### `attack/nids_gan.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `budget_mode` | `native` | `native` keeps the registered hard radius. `unbounded` removes it for supported attack variants. |
| `name` | `nids_gan` | Registered component or experiment-budget identifier. |
| `variant` | `sourceE2_v2_eps${.params.epsilon}_hidDim${.params.hidden_dim}_depth${.params.depth}_ep${.params.epochs}_critic${.params.critic_steps}_a${.params.alpha}_b${.params.beta}` | Immutable human-readable configuration identity used for artifacts. |
| `params.epsilon` | `0.3` | Soft L2 hinge threshold and independent post-finalization L2 acceptance radius in native mode. |
| `params.target_label` | `0` | Desired benign class for this adapted method. |
| `params.hidden_dim` | `256` | Internal generator/critic hidden width. |
| `params.depth` | `2` | Number of internal MLP hidden blocks/layers. |
| `params.epochs` | `800` | Maximum generator training epochs. |
| `params.batch_size` | `128` | Generator training batch size. |
| `params.critic_steps` | `5` | Critic updates per generator step. |
| `params.generator_lr` | `0.001` | Generator optimizer learning rate. |
| `params.critic_lr` | `0.001` | Critic optimizer learning rate. |
| `params.adam_beta1` | `0.5` | Adam beta1 for adversarial generator/critic updates. |
| `params.adam_beta2` | `0.9` | Adam beta2 for adversarial generator/critic updates. |
| `params.alpha` | `0.1` | Generator objective weighting coefficient. |
| `params.beta` | `0.2` | Generator penalty weighting coefficient. |
| `params.gradient_penalty` | `10.0` | Gradient-penalty multiplier for WGAN-style critic training. |
| `params.checkpoint` | `${experiment_dir}/checkpoints/generators/${attack.name}/${attack.variant}/seed{seed}.pt` | Registered model/generator checkpoint location. |
| `params.surrogate_requires_flatten` | `null` | Optional explicit source input layout override. |
| `physical_finalizer` | `lattice` | Physical finalization applied after generation. Select `auto`, `continuous`, `lattice` or `hard_linf_budget_aware` where supported. |
| `clip_ranges` | `${dataset.clip_ranges}` | Physical field bounds used during attack generation. The independent gatekeeper applies the final checks. |
| `immutable_features` | `${dataset.immutable_features}` | Fields that attacks cannot modify. The independent gatekeeper checks them. |

### `attack/tdtce.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `budget_mode` | `native` | `native` keeps the registered hard radius. `unbounded` removes it for supported attack variants. |
| `name` | `tdtce` | Registered component or experiment-budget identifier. |
| `source_recipe_status` | `paper_table1_GI_packet_adaptation` | Label describing which published method recipe is approximated by the NIDS adaptation. |
| `epsilon` | `0.04` | Perturbation radius in native mode. A supported unbounded variant may still use this value to set its step magnitude. |
| `timesteps` | `50` | Number of diffusion or denoising timesteps. |
| `hidden_dim` | `64` | Denoiser hidden width. |
| `num_blocks` | `6` | Transformer/denoiser block depth in packet adaptation. |
| `patch_size` | `4` | Number of consecutive packet tokens in a model patch. |
| `adaln_mode` | `adaln_g` | Adaptive layer-normalization variant in denoiser. |
| `learning_rate` | `1e-3` | Optimizer learning rate. |
| `epochs` | `30` | Maximum generator/model training epochs. |
| `batch_size` | `256` | Training batch size. |
| `latent_dim` | `32` | Dimension of random generator latent input. |
| `num_heads` | `4` | Denoiser attention heads. |
| `attention_window` | `16` | Local packet attention context length. |
| `dropout` | `0.0` | Denoiser dropout probability. |
| `weight_rec` | `1.0` | Reconstruction loss weight. |
| `weight_kl` | `0.01` | KL regularization loss weight. |
| `weight_adv` | `1.0` | Adversarial classification objective weight. |
| `weight_pre` | `1.0` | Predictor/preservation objective weight. |
| `weight_mahal` | `0.1` | Mahalanobis loss penalty weight. |
| `targeted` | `true` | Whether optimizer uses targeted rather than untargeted loss. |
| `target_label` | `0` | Requested target class. When null, the evaluator generally uses the registered benign class. |
| `physical_finalizer` | `lattice` | Physical finalization applied after generation. Select `auto`, `continuous`, `lattice` or `hard_linf_budget_aware` where supported. |
| `clip_ranges` | `${dataset.clip_ranges}` | Physical field bounds used during attack generation. The independent gatekeeper applies the final checks. |
| `immutable_features` | `${dataset.immutable_features}` | Fields that attacks cannot modify. The independent gatekeeper checks them. |
| `mahalanobis_full_cov_max_dim` | `512` | Largest feature dimension eligible for full covariance fitting. |
| `mahalanobis_ridge` | `1e-3` | Covariance regularization for Mahalanobis statistic. |
| `gradient_clip_norm` | `1.0` | Maximum norm for generator parameter gradients. |
| `checkpoint` | `${experiment_dir}/checkpoints/generators/${attack.name}/${attack.variant}/seed{seed}.pt` | Registered artifact path, with `{seed}` replaced by the worker seed where applicable. |
| `variant` | `pktGI_v3_gru_records_n${.num_blocks}_p${.patch_size}_t${.timesteps}_z${.latent_dim}_r${.weight_rec}_k${.weight_kl}_a${.weight_adv}_q${.weight_pre}_m${.weight_mahal}` | Immutable human-readable configuration identity used for artifacts. |

**AMD-GAN:** distributional TSTR/stress evaluation, not per-record feasible ASR.

### `attack/amd_gan.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `budget_mode` | `native` | `native` keeps the registered hard radius. `unbounded` removes it for supported attack variants. |
| `name` | `amd_gan` | Registered component or experiment-budget identifier. |
| `variant` | `classwise_wgangp_table2_v7_densified_xai` | Immutable human-readable configuration identity used for artifacts. |
| `continuous_idx` | `[1]` | Ordered packet-feature indices handled by a continuous generator head. |
| `categorical_idx` | `[0,2,3,4,5]` | Ordered packet-feature indices handled by categorical codebooks. |
| `max_categories` | `3000` | Categorical codebook capacity. |
| `latent_dim` | `100` | Dimension of random generator latent input. |
| `gumbel_tau` | `0.7` | Gumbel-softmax temperature. |
| `training_steps_large` | `15000` | Generator training updates for large class populations. |
| `training_steps_small` | `25000` | Generator training updates for small class populations. |
| `training_steps_nano` | `30000` | Generator training updates for very small class populations. |
| `critic_steps_large` | `5` | Critic updates per generator update for large class populations. |
| `critic_steps_small` | `3` | Critic updates for small class populations. |
| `critic_steps_nano` | `2` | Critic updates for very small class populations. |
| `learning_rate_large` | `0.0001` | Optimizer learning rate for large class populations. |
| `learning_rate_small` | `5e-05` | Optimizer learning rate for small class populations. |
| `learning_rate_nano` | `2e-05` | Optimizer learning rate for very small class populations. |
| `xai_threshold` | `0.85` | Feature-selection importance threshold used by the local XAI stage. |
| `xai_samples` | `256` | Number of TRAIN samples used in XAI analysis. |
| `xai_trees` | `100` | Number of trees in the XAI proxy ensemble. |
| `checkpoint` | `${experiment_dir}/checkpoints/generators/${attack.name}/${attack.variant}/seed{seed}.pt` | Registered artifact path, with `{seed}` replaced by the worker seed where applicable. |
| `physical_finalizer` | `lattice` | Physical finalization applied after generation. Select `auto`, `continuous`, `lattice` or `hard_linf_budget_aware` where supported. |
| `clip_ranges` | `${dataset.clip_ranges}` | Physical field bounds used during attack generation. The independent gatekeeper applies the final checks. |
| `immutable_features` | `${dataset.immutable_features}` | Fields that attacks cannot modify. The independent gatekeeper checks them. |

**Transformer-GAN:** custom placeholder, excluded from source-faithful effectiveness comparisons.

### `attack/transformer_gan.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `budget_mode` | `native` | `native` keeps the registered hard radius. `unbounded` removes it for supported attack variants. |
| `name` | `transformer_gan` | Registered component or experiment-budget identifier. |
| `variant` | `transformer_d${.model_dim}_h${.num_heads}_l${.num_layers}_z${.noise_dim}_ff${.feedforward_dim}` | Immutable human-readable configuration identity used for artifacts. |
| `model_dim` | `128` | Generator Transformer internal embedding width. |
| `num_heads` | `2` | Number of attention heads (must divide model_dim). |
| `num_layers` | `2` | Transformer encoder block count. |
| `feedforward_dim` | `32` | Transformer feed-forward block width. |
| `noise_dim` | `32` | Input noise-vector dimension. |
| `loss_config.adv_loss` | `bce` | Adversarial discriminator-fooling loss type. |
| `loss_config.reconstruction_loss` | `mse` | Reconstruction loss type, or none. |
| `loss_config.reconstruction_weight` | `0.1` | Weight of reconstruction loss. |
| `loss_config.label_smoothing` | `0.1` | Discriminator label-smoothing fraction. |
| `categorical_schema` | `{}` | Optional categorical feature schema for this placeholder. |
| `epochs` | `30` | Maximum generator/model training epochs. |
| `batch_size` | `64` | Training batch size. |
| `learning_rate` | `0.0001` | Optimizer learning rate. |
| `checkpoint` | `${experiment_dir}/checkpoints/generators/${attack.name}/${attack.variant}/seed{seed}.pt` | Registered artifact path, with `{seed}` replaced by the worker seed where applicable. |
| `physical_finalizer` | `lattice` | Physical finalization applied after generation. Select `auto`, `continuous`, `lattice` or `hard_linf_budget_aware` where supported. |
| `clip_ranges` | `${dataset.clip_ranges}` | Physical field bounds used during attack generation. The independent gatekeeper applies the final checks. |
| `immutable_features` | `${dataset.immutable_features}` | Fields that attacks cannot modify. The independent gatekeeper checks them. |

**TRADES:** Uses KL inner maximization for robust training rather than operating as an independent evasion benchmark.

### `attack/trades.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `budget_mode` | `native` | `native` keeps the registered hard radius. `unbounded` removes it for supported attack variants. |
| `name` | `trades` | Registered component or experiment-budget identifier. |
| `epsilon` | `0.04` | Perturbation radius in native mode. A supported unbounded variant may still use this value to set its step magnitude. |
| `alpha` | `0.01` | Gradient step size or a method-specific optimization coefficient. |
| `steps` | `10` | Number of iterative attack updates. |
| `trades_beta` | `6.0` | Weight of the KL term in the TRADES defense-training objective. |
| `physical_finalizer` | `continuous` | Physical finalization applied after generation. Select `auto`, `continuous`, `lattice` or `hard_linf_budget_aware` where supported. |
| `immutable_features` | `${dataset.immutable_features}` | Fields that attacks cannot modify. The independent gatekeeper checks them. |
| `variant` | `eps${.epsilon}_steps${.steps}` | Immutable human-readable configuration identity used for artifacts. |

## Problem-space and diagnostic profiles

These profiles define the parameters for local packet-level and flow-level attack adaptations, together with a synthetic problem-space diagnostic. Their editable traffic properties and resource limits differ from the feature-space attacks.

### `attack/deepred.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `budget_mode` | `native` | `native` keeps the registered hard radius. `unbounded` removes it for supported attack variants. |
| `name` | `deepred` | Registered component or experiment-budget identifier. |
| `variant` | `source_replacement_udp_adapted` | Immutable human-readable configuration identity used for artifacts. |
| `attack_features` | `["src2dst_bytes"]` | Flow measurements the replacement generator attempts to control. |
| `attacker_ip` | `null` | Source IP address identifying the attacker-controlled direction. The setting must be explicit. |
| `latent_dim` | `200` | Dimension of random generator latent input. |
| `batch_size` | `64` | Training batch size. |
| `gan_epochs` | `100` | GAN training epoch count. |
| `learning_rate` | `0.0002` | Optimizer learning rate. |
| `device` | `auto` | Local generator compute device. |
| `max_delta_bytes` | `512` | Maximum bytes of packet manipulation in the local adaptation. |
| `max_delta_max_ps` | `256` | Maximum change to source-to-destination maximum packet size. |
| `mtu` | `1500` | Allowed maximum transmission-unit size. |
| `max_added_packets` | `4` | Maximum attacker-inserted packets. |
| `checkpoint` | `${experiment_dir}/checkpoints/generators/${attack.name}/${attack.variant}/seed{seed}.pt` | Registered artifact path, with `{seed}` replaced by the worker seed where applicable. |
| `output_dir` | `${output_dir}/deepred_pcaps` | Execution-local generated PCAP output directory. |

### `attack/mirage.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `budget_mode` | `native` | `native` keeps the registered hard radius. `unbounded` removes it for supported attack variants. |
| `name` | `mirage` | Registered component or experiment-budget identifier. |
| `params.checkpoint` | `${experiment_dir}/checkpoints/generators/${attack.name}/${attack.variant}/seed{seed}.pt` | Registered model/generator checkpoint location. |
| `params.target_label` | `0` | Desired benign class for this adapted method. |
| `params.min_payload` | `1` | Minimum attacker-controlled packet payload size. |
| `params.max_payload` | `1460` | Maximum attacker-controlled packet payload size. |
| `params.max_history` | `16` | Maximum state-history context. |
| `params.time_scale` | `1.0` | Scale of attacker-controlled timing changes. |
| `params.length_actions` | `[128,256,512,768,1024,1460]` | Discrete attacker packet-length action choices. |
| `params.time_factors` | `[0.5,1.0,2.0]` | Candidate multiplicative timing actions. |
| `training.max_train_flows` | `2048` | Maximum TRAIN traffic flows used by local problem-space model fitting. |
| `training.simulator_epochs` | `12` | Epochs fitting the local traffic simulator. |
| `training.simulator_learning_rate` | `0.001` | Traffic simulator optimizer learning rate. |
| `training.batch_size` | `64` | Training batch size in the local problem-space workflow. |
| `training.episodes_per_class` | `128` | Simulator-generated learning episodes per class. |
| `training.replay_capacity` | `2048` | Maximum transitions in DQN replay memory. |
| `training.dqn_batch_size` | `16` | DQN minibatch size. |
| `training.dqn_learning_rate` | `0.0005` | DQN optimizer learning rate. |
| `training.gamma` | `0.95` | Discount factor for RL future reward. |
| `training.epsilon_initial` | `0.3` | Starting epsilon-greedy random-action probability. |
| `training.epsilon_final` | `0.05` | Ending epsilon-greedy random-action probability. |
| `training.target_sync_episodes` | `16` | Episodes between copying target network weights. |
| `variant` | `simlr${.training.simulator_learning_rate}_simEp${.training.simulator_epochs}dqnlr${.training.dqn_learning_rate}` | Immutable human-readable configuration identity used for artifacts. |

### `attack/tantra.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `budget_mode` | `native` | `native` keeps the registered hard radius. `unbounded` removes it for supported attack variants. |
| `name` | `tantra` | Registered component or experiment-budget identifier. |
| `params.checkpoint` | `${output_dir}/checkpoints/tantra_seed{seed}.pt` | Registered model/generator checkpoint location. |
| `params.window_size` | `50` | Temporal context length used in local sequence adaptation. |
| `params.target_label` | `0` | Desired benign class for this adapted method. |
| `params.max_payload` | `1460` | Maximum attacker-controlled packet payload size. |
| `params.time_scale` | `1.0` | Scale of attacker-controlled timing changes. |
| `params.hidden_size` | `64` | Hidden state width in local sequence model. |
| `params.device` | `cpu` | Local model execution device. |
| `training.max_train_flows` | `2048` | Maximum TRAIN traffic flows used by local problem-space model fitting. |
| `training.max_train_windows` | `50000` | Maximum TRAIN windows used to fit the sequence model. |
| `training.epochs` | `12` | Training epoch count in the local problem-space workflow. |
| `training.batch_size` | `64` | Training batch size in the local problem-space workflow. |
| `training.learning_rate` | `0.001` | Optimizer learning rate in the local problem-space workflow. |
| `variant` | `ws${.params.window_size}_lr${.training.learning_rate}_ep${.training.epochs}` | Immutable human-readable configuration identity used for artifacts. |

### `attack/problem_space_dummy.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `budget_mode` | `native` | `native` keeps the registered hard radius. `unbounded` removes it for supported attack variants. |
| `name` | `problem_space_dummy` | Registered component or experiment-budget identifier. |
| `byte_delta` | `4` | Synthetic byte-level mutation amount. |
| `max_packets` | `null` | Limit on processed packets, or null for no additional cap. |
| `variant` | `maxpkts${attack.max_packets}` | Immutable human-readable configuration identity used for artifacts. |

## Result interpretation

- Evaluate native and unbounded variants as separate treatments, keeping the source, target, split, budget and finalizer settings in each result.
- FGSM, BIM, PGD, Pointwise and TDTCE can use the shared hard-Linf physical finalizer when their registered budgets permit it. Attacks with a different norm need a suitable finalization method rather than an Linf correction.
- Budget-attribution counters distinguish violations originating in the optimizer, physical conversion and finalization. A flagged proposal does not necessarily indicate a mathematical defect because float32 rounding can also produce small budget overruns.
- Eligible rejected candidates are failures in feasible ASR and still count toward source inference/gradient record costs. Synthetic smoke outcomes do not certify genuine-data effectiveness.
