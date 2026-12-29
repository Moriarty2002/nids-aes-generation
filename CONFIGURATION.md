# Configuration reference

The tables describe the default values in `src/configs/`. Choose a Hydra group with options such as `model=mlp`, `attack=pgd`, `detector=lee_multilayer` or `budget=smoke`. Individual settings can be overridden with `group.field=value`. For training-specific configurations, use `model/training=trades_at` or the RF groups `model/training=rf_empirical_pgd_ce` and `model/training=rf_empirical_trades_kl` (generic scikit-learn augmentation: `model/training=empirical_at`). Hydra resolves expressions such as `${experiment_dir}` when the command runs.

The provided defaults are starting points for configuring experiments, not paper-optimized parameters or measured results. Dataset validation, registered checkpoints and a defined TRAIN/VALIDATION/TEST protocol are part of running a reproducible comparison. Attack-specific settings are described in the [attack parameter reference](src/attacks/ATTACK_PARAMETERS.md).

## Global runtime and evaluation parameters

### `config.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `defaults` | `[{"dataset":"ciciomt2024"},{"model":"mlp"},{"attack":"pgd"},{"budget":"research"},{"detector":"none"},{"surrogate_model":"jmila_surrogate"},"_self_",{"override hydra/job_logging":"disabled"},{"override hydra/hydra_logging":"disabled"}]` | Hydra group composition order, including the selected component and logging configuration. |
| `action` | `evaluate_attack` | Workflow action. Select from the registered workflow actions. |
| `gpu` | `cpu` | Requested device (e.g. `cpu` or `cuda:0`); does not override the worker pool. |
| `gpu_partitions` | `["cpu"]` | Actual device pool used to dispatch workers, independent of `gpu`. For CUDA workers override both: `gpu=cuda:0 'gpu_partitions=[cuda:0]'`. An explicitly configured CPU pool remains CPU. |
| `seeds` | `[1,2,3,4,5]` | Identifiers used for repeated worker runs. They do not represent independent data captures. |
| `parallel_workers` | `5` | Maximum concurrently spawned worker processes. |
| `progress` | `true` | Terminal reporting mode (`auto`, `on`, `off`). File logging is independent. |
| `seed_roles.split` | `null` | Fixed split seed, or worker seed when null. |
| `seed_roles.target` | `null` | Registered frozen target artifact selected for evaluation; null selects the evaluation worker seed. `train_nids` fitting uses its dispatched worker seed, not this evaluation selector. |
| `seed_roles.surrogate` | `null` | Registered independent surrogate selected for evaluation or attack provenance; null selects the evaluation worker seed. Surrogate fitting uses its dispatched worker seed. |
| `seed_roles.attack` | `null` | Attack RNG and registered generator artifact selected during evaluation; null selects the evaluation worker seed. Generator fitting uses its dispatched worker seed. |
| `seed_roles.detector` | `null` | Registered detector selected for evaluation; null selects the evaluation worker seed. Detector fitting/calibration uses its dispatched worker seed. |
| `evaluation.batch_size` | `256` | Records processed per attack/evaluation inference batch. |
| `evaluation.max_samples` | `null` | Optional sample cap for diagnostic runs. Research evaluation uses the full registered TEST partition. |
| `evaluation.sample_selection_seed` | `0` | Seed selecting consistent TEST IDs when diagnostic sample cap is used. |
| `evaluation.benign_label` | `0` | Registered label treated as benign for evasion success. |
| `evaluation.strict_multiclass` | `true` | Require benign-target evasion rather than another malicious label. |
| `evaluation.c_fp` | `1.0` | False-positive cost in cost-aware evaluation. |
| `evaluation.c_fn` | `10.0` | False-negative cost in cost-aware evaluation. |
| `evaluation.strict_constraints` | `true` | Reject infeasible candidates before target/detector adversarial scoring. |
| `evaluation.attack_access` | `transfer` | Attack access mode. `transfer` generates proposals with an independently registered surrogate. |
| `evaluation.comparable_budget_id` | `null` | Declared comparison group for manually justified matched-budget experiments. |
| `data_split.test_fraction` | `0.2` | Fraction reserved for TEST at splitting time. |
| `data_split.validation_fraction` | `0.2` | Fraction of the remaining non-TEST records reserved for VALIDATION. |
| `experiment_dir` | `null` | Registered experiment directory. Initial training can create it, and later actions reuse the same path. |
| `output_dir` | `null` | Command execution output path assigned by the framework. |
| `hydra.output_subdir` | `null` | Disable Hydra `.hydra` subdirectory when null. |
| `hydra.run.dir` | `.` | Hydra working directory for the command. |
| `hydra.job.chdir` | `false` | Whether Hydra changes the working directory before execution. |

## Datasets

The CICIoMT2024 adapter stores physical `float64` packet fields in the order `(PL, IAT, DIR, WIN, FLG, TTL)`. Each record has a fixed 20-packet sequence and a real-packet mask that distinguishes occupied positions from padding. `DIR` and `FLG` remain immutable during attack generation.

### `dataset/ciciomt2024.yaml` (registered, model-free)

Set `CICIOMT2024_ROOT` to an absolute, intact external curated root; no historical handoff path is required. `params.split_seed` resolves `${seed_roles.split}` and defaults to the worker seed when the role is null. Qualified seeds 1–5 reuse frozen split and TRAIN-only normalization artifacts byte-for-byte; additional seeds use the same strict, budget-independent group-disjoint splitter and TRAIN-only statistics, provided the required class support is achieved.

For registered workflows, the first `action=train_nids` command prepares all distinct requested split seeds in the parent process under its selected `experiment_dir` before model workers start. Optional `action=prepare_splits` performs only the same preparation. `dataset.params.split_artifact_root` and `dataset.params.split_receipts` are not valid workflow inputs. Evaluation, generator and detector consumers only load complete committed experiment-local split artifacts and fail closed otherwise. Both flat and sequence layouts bind the same ordered registered membership while retaining separately committed normalization statistics; `flatten` follows the target architecture in the ordinary factory and must be specified for direct model-free library use.

Automatic split preparation is an accepted implementation contract, not independent authorization of research-scale training, native operations, production numerical compatibility or evaluation release. Existing scientific HOLDs remain in force. See `src/EXPERIMENT_RUNS.md` and `src/data/README_DATASETS.md`.

The retained `clip_ranges` and generic `RuleSet.default()` are active method/calibration operational restrictions, not the registered clean representation contract. Canonical clean views share one checked `CanonicalWindow` constructor using `core.packet_schema.validate_clean_window` with separate decoded applicability and the existing forward32 encoder; no measurement clipping or profile-driven repair is performed. The accepted training-standard-deviation floor is a statistics policy, not measurement clipping. The generic profile still rejects occupied non-TCP WIN/FLG=-1, nine-bit FLG (e.g. 256), and captured PL above 1500 (e.g. 1510). The configured IAT ceiling is also a method bound, not canonical validity. A generic rejection establishes operational incompatibility, not an invalid clean observation. Independent numerical evidence remains required. Production numerical compatibility stays HOLD; no range is broadened.

Registered schema parameters:

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `name` | `ciciomt2024` | Named dataset configuration profile. |
| `immutable_features` | `["DIR","FLG"]` | Packet fields that attacks cannot change. The independent gatekeeper checks these fields. |
| `clip_ranges.WIN` | `[0.0,65535.0]` | Operational TCP-window bound; not a clean/reference constraint. |
| `clip_ranges.TTL` | `[0.0,255.0]` | Operational TTL interval. |
| `clip_ranges.PL` | `[0.0,1500.0]` | Operational packet-length interval (bytes), not captured-length validity. |
| `clip_ranges.IAT` | `[0.0, 1.0e6]` | Operational inter-arrival-time interval, not canonical validity. |
| `params.collection_root` | `${oc.env:CICIOMT2024_ROOT}` | Absolute accepted immutable production tree; Parquet identity comes from its pinned manifest. |
| `params.group_column` | `Group_ID` | Registered conversation grouping. |
| `params.require_explicit_normalization` | `true` | Reuse committed training-only statistics. |
| `params.id_column` | `Index` | Stable record ID column for split membership. |
| `params.fields` | `["PL","IAT","DIR","WIN","FLG","TTL"]` | Ordered packet fields used to construct sequences. |
| `params.label_column` | `LABEL` | Source column containing labels. |
| `params.benign_string` | `benign` | Source label corresponding to benign class index 0. |
| `params.task_mode` | `multiclass` | Registered nominal 13-class mapping. |
| `params.flatten` | `null` | Controls flattening of packet sequences. When null, the target model layout determines the shape. |
| `params.max_length` | `20` | Number of packet positions in fixed-size sequences. |
| `params.feat_pad_column` | `FEAT_PAD` | Column used to infer/validate real-packet occupancy. |
| `params.include_padding_indicator` | `false` | Include an explicit padding-indicator model feature. |
| `params.padding_indicator_name` | `FEAT_PAD_MASK` | Name for the optional padding-indicator feature. |
| `params.strict_feat_pad` | `true` | Require source occupancy/padding consistency. |
| `params.truncate` | `true` | Allow long source sequences to be truncated to fixed length. |
| `params.pad_values.PL` | `0.0` | Canonical PL padding sentinel for unoccupied positions. |
| `params.pad_values.IAT` | `0.0` | Canonical IAT padding sentinel for unoccupied positions. |
| `params.pad_values.DIR` | `-1.0` | Canonical DIR padding sentinel for unoccupied positions. |
| `params.pad_values.WIN` | `-1.0` | Canonical WIN padding sentinel for unoccupied positions. |
| `params.pad_values.FLG` | `-1.0` | Canonical FLG padding sentinel for unoccupied positions. |
| `params.pad_values.TTL` | `0.0` | Canonical TTL padding sentinel for unoccupied positions. |

### `dataset/ciciot2023.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `name` | `ciciot2023` | Named dataset configuration profile. |
| `params.path` | `data/ciciot2023.csv` | Dataset source path (resolved relative to Hydra working directory). |
| `params.label_column` | `label` | Source column containing labels. |
| `params.drop_columns` | `[]` | Columns excluded from secondary tabular dataset adapter. |
| `params.multiclass` | `true` | Select multiclass interpretation in secondary dataset adapter. |
| `params.normalization_path` | `null` | Optional normalization state location in secondary dataset adapter. |

## Model architectures

Select an architecture with `model=<profile>`. The framework registers model weights and checkpoints for each seed and model role. Target and surrogate checkpoints are kept separate, even when they share an architecture.

### `model/cnn.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `defaults` | `[{"training":"default"}]` | Hydra group composition order, including the selected component and logging configuration. |
| `name` | `cnn` | Registered component or experiment-budget identifier. |
| `requires_flatten` | `false` | Whether wrapper expects flattened `(N,T*F)` vectors rather than `(N,T,F)` packets. |
| `checkpoint` | `${experiment_dir}/checkpoints/targets/cnn/${model.training.defense_mode}/seed{seed}/nids.pt` | Registered checkpoint path, with `{seed}` replaced by the worker seed when applicable. |
| `params.channels` | `[64,128]` | CNN convolutional channel widths. |
| `params.dropout` | `0.2` | Dropout probability. |

### `model/jmila_surrogate.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `defaults` | `[{"training":"default"}]` | Hydra group composition order, including the selected component and logging configuration. |
| `enabled` | `true` | Activate the selected plugin when true. |
| `name` | `jmila_surrogate` | Registered component or experiment-budget identifier. |
| `num_classes` | `2` | Number of surrogate output classes. The value must agree with the registered class schema. |
| `requires_flatten` | `true` | Whether wrapper expects flattened `(N,T*F)` vectors rather than `(N,T,F)` packets. |
| `checkpoint` | `${experiment_dir}/checkpoints/surrogates/jmila_surrogate/${model.training.defense_mode}/seed{seed}/nids.pt` | Registered checkpoint path, with `{seed}` replaced by the worker seed when applicable. |
| `params.hidden_dims` | `[1024,512,256,128,64,32]` | Dense-layer widths, from input toward logits. |
| `params.dropout` | `0.3` | Dropout probability. |

### `model/lstm.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `defaults` | `[{"training":"default"}]` | Hydra group composition order, including the selected component and logging configuration. |
| `name` | `lstm` | Registered component or experiment-budget identifier. |
| `requires_flatten` | `false` | Whether wrapper expects flattened `(N,T*F)` vectors rather than `(N,T,F)` packets. |
| `checkpoint` | `${experiment_dir}/checkpoints/targets/lstm/${model.training.defense_mode}/seed{seed}/nids.pt` | Registered checkpoint path, with `{seed}` replaced by the worker seed when applicable. |
| `params.hidden_dim` | `128` | LSTM recurrent hidden width. |
| `params.layers` | `2` | Number of sequence-model recurrent/encoder layers. |
| `params.dropout` | `0.2` | Dropout probability. |

### `model/mlp.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `defaults` | `[{"training":"default"}]` | Hydra group composition order, including the selected component and logging configuration. |
| `name` | `mlp` | Registered component or experiment-budget identifier. |
| `requires_flatten` | `true` | Whether wrapper expects flattened `(N,T*F)` vectors rather than `(N,T,F)` packets. |
| `checkpoint` | `${experiment_dir}/checkpoints/targets/mlp/${model.training.defense_mode}/seed{seed}/nids.pt` | Registered checkpoint path, with `{seed}` replaced by the worker seed when applicable. |
| `params.hidden_dims` | `[256,128]` | Dense-layer widths, from input toward logits. |
| `params.dropout` | `0.2` | Dropout probability. |

### `model/random_forest.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `defaults` | `[{"training":"sklearn"}]` | Hydra group composition order, including the selected component and logging configuration. |
| `name` | `random_forest` | Registered component or experiment-budget identifier. |
| `requires_flatten` | `true` | Whether wrapper expects flattened `(N,T*F)` vectors rather than `(N,T,F)` packets. |
| `checkpoint` | `${experiment_dir}/checkpoints/targets/random_forest/${model.training.defense_mode}/seed{seed}/nids.pt` | Registered checkpoint path, with `{seed}` replaced by the worker seed when applicable. |
| `params.n_estimators` | `100` | Number of trees in the ensemble. |
| `params.max_depth` | `15` | Maximum tree depth, or null for unrestricted. |
| `params.min_samples_split` | `2` | Minimum samples required to split a tree node. |
| `params.min_samples_leaf` | `1` | Minimum examples retained at a leaf. |
| `params.n_jobs` | `-1` | Parallel scikit-learn jobs (`-1` uses available CPUs). |
| `params.random_state` | `null` | Optional scikit-learn random seed. When null, the assigned seed role is used. |

### `model/rf.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `defaults` | `[{"training":"sklearn"}]` | Hydra group composition order, including the selected component and logging configuration. |
| `name` | `random_forest` | Registered component or experiment-budget identifier. |
| `requires_flatten` | `true` | Whether wrapper expects flattened `(N,T*F)` vectors rather than `(N,T,F)` packets. |
| `checkpoint` | `null` | Registered checkpoint path, with `{seed}` replaced by the worker seed when applicable. |
| `params.n_estimators` | `100` | Number of trees in the ensemble. |
| `params.max_depth` | `15` | Maximum tree depth, or null for unrestricted. |
| `params.min_samples_split` | `2` | Minimum samples required to split a tree node. |
| `params.min_samples_leaf` | `1` | Minimum examples retained at a leaf. |
| `params.n_jobs` | `-1` | Parallel scikit-learn jobs (`-1` uses available CPUs). |
| `params.random_state` | `null` | Optional scikit-learn random seed. When null, the assigned seed role is used. |

### `model/transformer.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `defaults` | `[{"training":"default"}]` | Hydra group composition order, including the selected component and logging configuration. |
| `name` | `transformer` | Registered component or experiment-budget identifier. |
| `requires_flatten` | `false` | Whether wrapper expects flattened `(N,T*F)` vectors rather than `(N,T,F)` packets. |
| `checkpoint` | `${experiment_dir}/checkpoints/targets/transformer/${model.training.defense_mode}/seed{seed}/nids.pt` | Registered checkpoint path, with `{seed}` replaced by the worker seed when applicable. |
| `params.d_model` | `128` | Transformer embedding width. |
| `params.heads` | `4` | Transformer attention-head count. |
| `params.layers` | `2` | Number of sequence-model recurrent/encoder layers. |
| `params.dropout` | `0.1` | Dropout probability. |

## Model and training parameters

Model training group selection is distinct from attack-generation parameters. TRAIN-only normalization and fitting and VALIDATION-based early stopping remain mandatory.

### `model/training/default.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `strategy` | `pytorch` | Trainer backend (`pytorch` or `sklearn`). |
| `defense_mode` | `none` | Training mode: clean, PGD adversarial training, TRADES or empirical augmentation. |
| `epochs` | `50` | Maximum NIDS training epochs. |
| `batch_size` | `256` | Training minibatch size. |
| `lr` | `0.001` | Training optimizer learning rate. |
| `weight_decay` | `0.0001` | Optimizer L2 weight decay. |
| `early_stopping_patience` | `12` | Validation epochs without improvement before early stopping. |
| `early_stopping_min_delta` | `0.0` | Minimum validation improvement required to reset patience. |
| `early_stopping_monitor` | `val_f1` | Validation metric monitored for early stopping. |

### `model/training/empirical_at.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `defaults` | `[{"/surrogate_model@empirical_at.surrogate":"jmila_surrogate"},{"/attack@empirical_at.attack":"trades"},"_self_"]` | Hydra group composition order, including the selected component and logging configuration. |
| `strategy` | `sklearn` | Trainer backend (`pytorch` or `sklearn`). |
| `defense_mode` | `empirical_at` | Training mode: clean, PGD adversarial training, TRADES or empirical augmentation. |
| `batch_size` | `128` | Training minibatch size. |
| `empirical_at.benign_label` | `0` | Registered benign class during empirical training augmentation. |
| `empirical_at.augmentation.ratio` | `0.5` | Requested malicious TRAIN augmentations relative to the number of malicious TRAIN records (rounded up). |
| `empirical_at.augmentation.filter_realizable` | `true` | Only include physically feasible adversarial TRAIN augmentations. |
| `empirical_at.augmentation.batch_size` | `128` | Physical generation/evaluation batch size for augmentation. |
| `empirical_at.surrogate.training.epochs` | `20` | Independent source training epochs. |
| `empirical_at.surrogate.training.batch_size` | `256` | Independent source training batch size. |
| `empirical_at.surrogate.training.lr` | `0.001` | Independent source optimizer learning rate. |
| `empirical_at.surrogate.training.weight_decay` | `0.0001` | Independent source optimizer weight decay. |
| `empirical_at.surrogate.training.defense_mode` | `none` | Independent source defense-training mode. |
| `empirical_at.attack.epsilon` | `0.04` | Hard perturbation radius for empirical TRAIN augmentation. |
| `empirical_at.attack.alpha` | `0.01` | Per-step perturbation magnitude in empirical augmentation. |
| `empirical_at.attack.steps` | `10` | Inner gradient iterations in empirical augmentation. |
| `empirical_at.attack.physical_finalizer` | `lattice` | Physical finalizer applied to augmented candidates. |
| `empirical_at.attack.immutable_features` | `["DIR","FLG"]` | Protected packet fields during augmentation. |

### `model/training/rf_empirical_pgd_ce.yaml` and `model/training/rf_empirical_trades_kl.yaml`

Both groups use the same empirical augmentation and physical projector. The RF is fitted on the clean and admitted augmented TRAIN records with their original labels. The generator objective differs, not the supervised RF fitting algorithm.

| Parameter | PGD-CE default | TRADES-KL default | Meaning |
| :--- | :--- | :--- | :--- |
| `strategy` | `sklearn` | `sklearn` | RF trainer backend. |
| `defense_mode` | `rf_empirical_pgd_ce` | `rf_empirical_trades_kl` | Distinct registry/checkpoint mode. |
| `batch_size` | `128` | `128` | Training batch setting. |
| `empirical_at.benign_label` | `0` | `0` | Benign class. |
| `empirical_at.augmentation.ratio` | `0.5` | `0.5` | Requested augmentations relative to malicious TRAIN. |
| `empirical_at.augmentation.filter_realizable` | `true` | `true` | Physical admission. |
| `empirical_at.augmentation.physical_projection` | `true` | `true` | Shared hard-Linf physical projection before independent admission. |
| `empirical_at.augmentation.batch_size` | `128` | `128` | Bounded generation batch. |
| `empirical_at.surrogate` | `jmila_surrogate` | `jmila_surrogate` | Independent differentiable source. |
| `empirical_at.surrogate.training.epochs` | `20` | `20` | Surrogate training epochs. |
| `empirical_at.surrogate.training.batch_size` | `256` | `256` | Surrogate batch size. |
| `empirical_at.surrogate.training.lr` | `0.001` | `0.001` | Surrogate learning rate. |
| `empirical_at.surrogate.training.weight_decay` | `0.0001` | `0.0001` | Surrogate weight decay. |
| `empirical_at.surrogate.training.defense_mode` | `none` | `none` | Surrogate training mode. |
| `empirical_at.attack.name` | `pgd` | `trades` | Inner generator group. |
| `empirical_at.attack.epsilon` | `0.04` | `0.04` | Normalized Linf radius. |
| `empirical_at.attack.alpha` | `0.01` | `0.01` | Step size. |
| `empirical_at.attack.steps` | `10` | `10` | Inner iterations. |
| `empirical_at.attack.physical_finalizer` | `lattice` | `lattice` | Configured finalizer; the shared training projector and gate enforce physical admission. |
| `empirical_at.attack.immutable_features` | `["DIR","FLG"]` | `["DIR","FLG"]` | Immutable fields. |

The groups compose the corresponding attack YAML and independent surrogate YAML. Additional inner generator parameters are described in the [attack parameter reference](src/attacks/ATTACK_PARAMETERS.md). Neither group implements the neural outer PGD-AT or TRADES loss on the RF.

### `model/training/sklearn.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `strategy` | `sklearn` | Trainer backend (`pytorch` or `sklearn`). |
| `defense_mode` | `none` | Training mode: clean, PGD adversarial training, TRADES or empirical augmentation. |
| `batch_size` | `256` | Training minibatch size. |

### `model/training/trades_at.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `defaults` | `["default","_self_"]` | Hydra group composition order, including the selected component and logging configuration. |
| `defense_mode` | `trades` | Training mode: clean, PGD adversarial training, TRADES or empirical augmentation. |
| `trades_beta` | `6.0` | Weight of TRADES robust KL regularizer. |
| `pgd_epsilon` | `0.04` | Native adversarial training perturbation radius. |
| `pgd_alpha` | `0.01` | Adversarial training PGD step size. |
| `pgd_steps` | `10` | Adversarial training inner PGD iterations. |

## Surrogate models

An authorized transfer attack uses an independently pretrained surrogate. Neither target predictions nor target gradients are available to attack generation.

### `surrogate_model/jmila_surrogate.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `enabled` | `true` | Activate the selected plugin when true. |
| `name` | `jmila_surrogate` | Registered component or experiment-budget identifier. |
| `checkpoint` | `${experiment_dir}/checkpoints/surrogates/jmila_surrogate/none/seed{seed}/nids.pt` | Registered checkpoint path, with `{seed}` replaced by the worker seed when applicable. |
| `params.hidden_dims` | `[1024,512,256,128,64,32]` | Dense hidden layer sizes of the independent surrogate. |
| `params.dropout` | `0.3` | Surrogate dropout probability. |

## Detectors

Mahalanobis detectors fit scoring statistics rather than attack optimizers. Neural Lee and the RF tree-wise ensemble fit clean TRAIN Gaussian statistics and calibrate with physically admitted, matched VALIDATION pairs from an independently registered surrogate. The diagnostic `mahalanobis` is a separate single-layer score and does not implement this calibrated ensemble.

### `detector/lee_multilayer.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `enabled` | `true` | Activate the selected plugin when true. |
| `name` | `mahalanobis_multilayer_val_calibrated` | Registered component or experiment-budget identifier. |
| `params.covariance_ridge` | `1e-05` | Ridge regularization added before Mahalanobis covariance inversion. |
| `params.score_batch_size` | `128` | Records processed per detector-score extraction batch. |
| `params.preprocessing_magnitude` | `0.0` | Magnitude of optional original detector input preprocessing (zero disables). |
| `calibration_epsilon` | `0.01` | Fixed FGSM Linf radius used to produce matched VALIDATION calibration proposals. |
| `calibration_population_policy` | `accepted_pairs_v2` | Versioned C/D/G/P/S/Q pair admission contract. |
| `calibration_projection_policy` | `hard_linf_budget_aware_v1` | Versioned canonical FGSM physical finalization identity for calibration. |
| `calibration_support_policy` | `all_registered_classes_descriptive_v1` | Requires descriptive coverage of all registered classes. Coverage alone does not establish calibration quality. |
| `checkpoint` | `null` | Required registry resolution. |

### `detector/rf_ensemble.yaml`

RF-specific Lee adaptation (state v4), using the ordered individual tree leaf probability vectors of a fitted RandomForestClassifier with at least two trees. Neural `lee_multilayer` uses real PyTorch activations and rejects RF. The RF vectors lie on a probability simplex; the shared diagonal ridge regularizes the tied covariance.

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `enabled` | `true` | Activate detector. |
| `name` | `rf_mahalanobis_ensemble_val_calibrated` | Registered method name. |
| `params.covariance_ridge` | `1e-05` | Positive ridge before symmetric pseudoinversion. |
| `params.score_batch_size` | `128` | Bounded score batch. |
| `params.preprocessing_magnitude` | `0.0` | Required zero; RF has no input gradient. |
| `calibration_epsilon` | `0.01` | Fixed surrogate FGSM normalized Linf radius. |
| `calibration_population_policy` | `accepted_pairs_v2` | Matched independent admission contract. |
| `calibration_projection_policy` | `hard_linf_budget_aware_v1` | Physical finalization identity. |
| `calibration_support_policy` | `all_registered_classes_descriptive_v1` | Class coverage, not efficacy. |
| `calibration_per_class` | `256` | Positive per-class cap; deterministic ID selection of at most floor(0.8 × class VAL count). |
| `checkpoint` | `null` | Required registry resolution. |

Selection uses registered IDs and labels before score or candidate generation; the remaining VAL IDs are disjoint. The calibrated logistic score is higher for admitted modified observations. Changing fit-critical settings or membership requires a new compatible detector state; batch size changes scoring work only. Calibrated detectors resolve one immutable `detector.pt` beside each registered target `nids.pt`. The target training defense and checkpoint identities remain distinct. A missing registered detector blocks automatic evaluation planning; explicit `action=calibrate_detector` can attach to a frozen registered target with an empty detector slot and compatible surrogate. No operational abstention or threshold is configured.

### `detector/mahalanobis.yaml`

Single-layer diagnostic. On RF, generic feature extraction concatenates clipped tree log probabilities up to 256 nominal dimensions and averages them across trees beyond that limit. It does not preserve the separate tree-wise statistics or validation logistic calibration of `rf_ensemble`.

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `enabled` | `true` | Activate the selected plugin when true. |
| `name` | `mahalanobis` | Registered component or experiment-budget identifier. |
| `params.covariance_ridge` | `1e-05` | Ridge regularization added before Mahalanobis covariance inversion. |
| `params.score_batch_size` | `1024` | Records processed per detector-score extraction batch. |
| `checkpoint` | `null` | Read/write location of registered detector state, or null for registry resolution. |

### `detector/none.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `enabled` | `false` | Activate the selected plugin when true. |
| `name` | `mahalanobis` | Registered component or experiment-budget identifier. |
| `params.covariance_ridge` | `1e-05` | Ridge regularization added before Mahalanobis covariance inversion. |
| `params.score_batch_size` | `1024` | Records processed per detector-score extraction batch. |
| `checkpoint` | `null` | Read/write location of registered detector state, or null for registry resolution. |

## Resource ceilings

`budget=smoke` modifies work ceilings and selected attack settings for disposable diagnostics. It is unrelated to `attack.budget_mode` and does not constitute paper-matched threat budgets.

### `budget/research.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `name` | `research` | Resource ceiling profile for research runs, separate from the perturbation budget. |
| `max_test_samples` | `null` | Maximum diagnostic TEST sample count, or null for no cap. |
| `max_target_epochs` | `null` | Maximum model-training epochs for this resource profile, or null. |
| `max_target_batch_size` | `null` | Maximum training batch size for this resource profile, or null. |
| `attack_overrides` | `{}` | Attack-specific smoke shortcuts. These replace attack parameters for diagnostics only. |

### `budget/smoke.yaml`

| Parameter | Shipped value | Meaning |
| :--- | :--- | :--- |
| `name` | `smoke` | Resource ceiling profile for smoke tests, separate from the perturbation budget. |
| `max_test_samples` | `128` | Maximum diagnostic TEST sample count, or null for no cap. |
| `max_target_epochs` | `2` | Maximum model-training epochs for this resource profile, or null. |
| `max_target_batch_size` | `128` | Maximum training batch size for this resource profile, or null. |
| `attack_overrides.a2pm.params.max_iterations` | `2` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |
| `attack_overrides.pgd.steps` | `2` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |
| `attack_overrides.bim.steps` | `2` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |
| `attack_overrides.trades.steps` | `2` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |
| `attack_overrides.cw.max_steps` | `3` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |
| `attack_overrides.cw.binary_search_steps` | `1` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |
| `attack_overrides.deepfool.max_steps` | `3` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |
| `attack_overrides.jsma.max_iterations` | `3` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |
| `attack_overrides.nids_gan.params.epochs` | `1` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |
| `attack_overrides.amd_gan.training_steps_large` | `3` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |
| `attack_overrides.amd_gan.training_steps_small` | `3` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |
| `attack_overrides.amd_gan.training_steps_nano` | `3` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |
| `attack_overrides.transformer_gan.epochs` | `1` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |
| `attack_overrides.tdtce.epochs` | `1` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |
| `attack_overrides.tdtce.timesteps` | `2` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |
| `attack_overrides.deepred.surrogate_epochs` | `1` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |
| `attack_overrides.deepred.gan_epochs` | `1` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |
| `attack_overrides.mirage.training.simulator_epochs` | `1` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |
| `attack_overrides.mirage.training.episodes_per_class` | `2` | Reduced attack setting for smoke tests. The `research` profile keeps the attack configuration unchanged. |

## Reproducibility and evaluation notes

- `data_split.test_fraction: 0.2` followed by `data_split.validation_fraction: 0.2` yields nominal 64/16/20 membership. Use `seed_roles.split: 42` for one fixed aligned record-level split across workers. Leave other role seeds null for seed-specific trained weights. The split does **not** establish independent acquisition groups.
- `attack.budget_mode: native` and `attack.physical_finalizer` are independent. The exact post-finalization budget is checked against the registered surrogate normalization using canonical float32 forward encoding. The gatekeeper has final authority.
- `evaluation.strict_constraints: true` is the shipped default. In diagnostic non-strict mode, ungated target scores must never be called feasible ASR. Rejected eligible attempts count as failed feasible evasions.
- Use `action=calibrate_detector` with `detector=lee_multilayer` (PyTorch) or `detector=rf_ensemble` (RF) to fit calibration separately from classifier training. Detector scores are reported alongside classifier outcomes rather than replacing them.
- Scientific incompatibilities in model/state, representation, split, normalization, or detector fit settings require a compatible registered artifact. A harmless descriptive source revision alone does not require recalibrating an otherwise compatible detector. An occupied detector slot is never overwritten.
