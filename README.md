# BTC OHLCV Research Framework (with Unified Attention) - V12.2 (development candidate)

![BTC OHLCV Research Framework](figures/BTC_Pred%20Framework%20Architecture%20Infographic.png)

An end-to-end deep learning framework for reproducible Bitcoin price forecasting, architecture research, offline training and evaluation, real-time inference, ensemble learning, adaptive online training, reinforcement-learning-assisted forecasting, and offline and online classical and Deep RL trading simulation. The framework uses TensorFlow/Keras and one-minute OHLCV data, with a particular research emphasis on Unified Attention, including shared-projection self-attention and residual cross-attention implementations.

## V12.2 development candidate — not a stable release

V12.1 remains the stable release. This candidate introduces an optional shared reinforcement-learning learning-rate controller. All 14 operational smoke-test categories have been exercised on Apple Silicon; the full 174-test unittest suite passed on Apple M4 before the final optimizer checkpoint correction. Extended live delayed-feedback and online DQN weight-update experiments remain research validation, not completed smoke tests. Fresh online fusion now builds optimizer slots before its initial checkpoint; the added checkpoint regression requires TensorFlow validation. The existing infographic depicts V12.1.

### Reinforcement learning-rate scheduling

The controller uses tabular Q-learning to multiply the current optimizer LR by a configurable factor. Default factors are `0.25, 0.5, 1/1.2, 1, 1.2, 2, 4`. The controller has independent Q-table, exploration and pending-action state per trainable optimizer. Existing schedulers remain available. Select `reinforcement` through the existing offline `lr_scheduler` or `online_lr_scheduler` setting (or corresponding CLI option). Pure inference and mean fusion have no trainable optimizer. Classical tabular trading uses its own Q-learning step size, not a neural optimizer scheduler.

| Operation | Candidate status |
|---|---|
| Offline individual / suite forecasting | Integrated; runtime validation pending |
| Online individual / ensemble experts and learned fusion | Integrated; generation-filtered feedback and recovery require runtime validation |
| Adaptive online forecasting / ensemble | Integrated; existing RL LR multiplier bypassed when reinforcement is selected |
| Regular live learned fusion | Integrated; runtime validation pending |
| Offline / online Deep RL trading | Integrated experimentally; runtime and reward attribution validation pending |

Forecasting controller YAML fields: `rl_lr_factors`, `rl_lr_max_ratio`, `rl_lr_alpha`, `rl_lr_epsilon`. Offline lower bound uses `min_lr`; online bounds use online LR ratio settings. Offline feedback uses normalized improvement of the configured validation monitor. Online feedback uses generation-filtered matured forecast scores. Deep RL profiles independently select `lr_scheduler` and `online_lr_scheduler`, and expose `rl_lr_min_ratio` as well. Deep RL feedback currently uses a transformed mean trading reward, a noisy training-policy proxy rather than independent policy evaluation. These defaults are experimental, not validated recommendations. The controller's own alpha is fixed/configurable, not controlled by another agent (deferred research).

### Operation-specific profiles

| Profile | Intended use |
|---|---|
| `main.yaml` | Existing general defaults |
| `run08.yaml` | v1_2, four blocks, 100 epochs |
| `main_offline.yaml` | Offline reinforcement scheduler |
| `main_live_individual.yaml` | Inference |
| `main_live_online.yaml` | Online reinforcement scheduler |
| `main_live_ensemble.yaml` | Ensemble; learned fusion reinforcement scheduler |
| `main_live_ensemble_online.yaml` | Online experts and/or learned fusion |
| `main_live_adaptive.yaml` | Forecast refinement |
| `main_live_online_adaptive.yaml` | Adaptive online training |
| `main_live_ensemble_adaptive.yaml` | Adaptive ensemble training |
| `deep_rl/dqn01.yaml` through `dqn05.yaml` | Existing five Q-network architectures with experimental offline/online reinforcement scheduler settings |

Profiles are standalone YAML files. Only run08 is retained from numbered forecasting profiles. Existing experiment directories and architecture files are not deleted. Commands referencing removed profiles must be updated. The operation-specific profiles do not themselves select the CLI operation.

Example smoke-test commands (runtime verification pending):

```bash
python main.py --config main_offline --from-scratch --epochs 3 --warmup-epochs 1 --exp-name rl_lr_smoke
python main.py --config main_live_online --live-online --online-lr-scheduler reinforcement
```

Do not merge this candidate into stable main until integration, recovery, GUI and end-to-end smoke tests are complete.

## Framework at a glance

From raw market data to continuously adapting deep learning models — one integrated research pipeline.

- **Data acquisition & management** — automated historical dataset download, market data updates, immutable snapshots and dataset provenance.
- **Feature engineering & preprocessing** — five feature sets, three normalization modes, four target formulations and configurable forecast horizons.
- **Architecture research** — plug-and-play Keras architectures with automatic discovery, Unified Self-Attention, Unified Cross-Attention, residual attention architectures and configurable depth, width and activations.
- **Loss & optimization research** — nine selectable loss functions, Adam/AdamW, learning-rate scheduling, warmup, gradient clipping and early stopping.
- **Offline training & evaluation** — fresh training, model loading, continued training, offline continual learning on updated snapshots, chronological validation/testing, persistence baselines and forecast calibration.
- **Automated experimentation** — YAML profiles, CLI overrides, automated YAML-profile, feature, normalization, seed and nine-loss experiment grids with reproducible validation comparisons.
- **Automated experiment sifting** — five selectable validation ranking criteria, interactive top 25%, 50% or 75% retention and confirmed pruning exclusively within offline experiments.
- **Live forecasting** — individual model inference, automatic live calibration, timestamp-aligned predictions and interactive dashboards.
- **Ensemble intelligence** — mean and learned fusion across architectural, temporal and hybrid expert strategies.
- **Adaptive online learning** — incremental or rolling-window epoch training, with independent expert and learned-fusion adaptation and asynchronous model publication.
- **Reinforcement learning (RL)** — bounded forecast refinement, adaptive online learning-rate control, adaptive ensemble expert selection and experiment-ID recovery.
- **Classical RL trading** — tabular Q-learning with long/short/flat decisions, cost-aware historical and live paper simulation, online updates and benchmark dashboards.
- **Deep RL trading** — five configurable Double DQN architectures (Dense, LSTM, conventional attention, Unified Attention and residual Unified Attention), each available offline and online, with market-only/forecast-only/hybrid inputs, frozen forecasting experts, interactive trading interval, configured replay sizing and live online learning.
- **Checkpointing & recovery** — model registry, optimizer-state preservation, two-generation online checkpoint retention and interactive or experiment-ID-based session recovery.
- **Compute placement** — shared GPU-first TensorFlow device scopes for model construction, loading, training, evaluation and inference (including fusion, online workers and Deep RL); CPU when no logical GPU is available. Selected device is reported once per operation category per process; TensorFlow may still place unsupported operations on CPU.
- **Research observability & reproducibility** — automatic command logging, experiment artifacts, diagnostics, training curves, dataset lineage and unit tests.
- **Accessible research interfaces** — CLI, interactive Terminal Command Center and graphical Command Builder, with environment profiles for Apple Silicon, NVIDIA and CPU systems.

## Framework Execution Roadmap

After cloning the repository, install and activate the appropriate environment (see Installation). Then follow this recommended research path. The graphical Command Builder and Terminal Command Center organize operations in the same general execution order.

| Stage | Operation | Offline / Frozen Models | Online / Adaptive Learning |
|---|---|---|---|
| 01 | Download initial data | `python data/DL_BTC_Data.py` | — |
| 01 | Update historical data | `python main.py --update-data` | — |
| 01 | Inspect and prepare data | `python main.py --days 0`; `python main.py --config run08 --prepare` | — |
| 02 | Individual model training | `python main.py --config run08 --from-scratch` | — |
| 02 | Automated experiment suites | `python main.py --suite --suite-configs run08 main_offline` | — |
| 02 | Continue individual training | `python main.py --resume --model-id EXPERIMENT_ID` | — |
| 02 | Continue experiment suites | `python main.py --suite-resume` | — |
| 02 | Continual learning on updated data | Use `--resume` or `--suite-resume` and confirm the fine-tuning prompt | — |
| 03 | Evaluate, calibrate and visualize | `python main.py --evaluate validation --model-id EXPERIMENT_ID --calibrate --plot` | — |
| 03 | Rank and sift offline experiments | `python main.py --sift` | — |
| 04 | Individual forecasting | `python main.py --live` | `python main.py --live-online` |
| 04 | RL-assisted individual forecasting | — | `python main.py --live-adaptive` |
| 04 | RL-controlled individual adaptation | — | `python main.py --live-online-adaptive` |
| 05 | Ensemble forecasting | `python main.py --live-ensemble --ensemble-method mean` | `python main.py --live-ensemble --ensemble-method learned`; `python main.py --live-ensemble-online` |
| 05 | RL-assisted ensemble adaptation | — | `python main.py --live-ensemble-adaptive` |
| 06 | Classical RL trading | `python main.py --offline-trading-policy` | `python main.py --online-trading-policy` |
| 07 | Deep RL trading | `python main.py --offline-deep-trading-policy` | `python main.py --online-deep-trading-policy` |
| 08 | Standard live session recovery | `python main.py --live-recover` | — |
| 08 | Online neural session recovery | — | `python main.py --live-online-recover` |
| 08 | RL forecasting and trading recovery | — | `python main.py --live-rl-recover` |

### Execution options and research capabilities

| Capability | Supported options |
|---|---|
| Feature engineering | Basic, relative, extended, relative price and extended price |
| Normalization | None, standard and robust |
| Forecast targets | Absolute, difference, return and log return |
| Architecture research | Automatically discovered forecasting architectures and configurable YAML profiles |
| Loss research | Nine selectable loss functions |
| Automated suites | Architecture, feature, normalization, seed and loss combinations |
| Offline continuation | Individual and suite continuation, with optional fine-tuning on updated data |
| Model selection | Interactive selection of completed offline models or explicit experiment IDs |
| Ensemble strategies | Architectural, temporal and hybrid |
| Ensemble fusion | Mean and learned fusion, subject to existing training prerequisites |
| Online training | Incremental updates or rolling-window epoch training |
| Online learning scopes | Experts, fusion or both, where compatible |
| Online learning-rate scheduling | Constant, cosine restart, plateau and adaptive |
| RL forecasting | Bounded forecast refinement, adaptive learning-rate control and ensemble expert selection |
| Classical RL trading | Tabular Q-learning, offline and online |
| Deep RL trading | Five configurable Double DQN architectures, offline and online |
| Deep RL inputs | Market only, forecast only, or hybrid |
| Trading simulation | Flat, long and short positions, transaction costs, funding and drawdown controls |
| Visualization | Forecast and trading plots, optional analytics where supported, and selectable display-price providers where supported |
| Experiment management | Hierarchical experiment storage, globally unique IDs, checkpoints and dataset lineage |
| Session recovery | Interactive session selection or explicit experiment ID, with in-place recovery |
| Online trading recovery | Gap-aware reconciliation and optional execution-duration override |
| Compute placement | GPU-first TensorFlow execution with CPU fallback |

### Deep RL architecture selection

All five profiles are available in both offline and online Deep RL trading.

| Profile | Architecture |
|---|---|
| `dqn01` | Dense Double DQN |
| `dqn02` | LSTM Double DQN |
| `dqn03` | Conventional Attention Double DQN |
| `dqn04` | Unified Attention Double DQN |
| `dqn05` | Residual Unified Attention Double DQN |

Omit `--rl-config` for interactive profile selection, or supply a profile explicitly.

### Session recovery

| Recovery command | Supported sessions |
|---|---|
| `--live-recover` | Standard live individual and live ensemble forecasting |
| `--live-online-recover` | Standard online individual and online ensemble forecasting |
| `--live-rl-recover` | RL live individual, RL online individual, RL adaptive ensemble, online classical RL trading and online Deep RL trading |

Each recovery command supports interactive session selection when the experiment ID is omitted. An explicit experiment ID bypasses the selection menu.

Recovery retains the original experiment ID and directory. Stop the original process before recovering a session. Online trading recovery reconciles missed intervals without inventing trades or ordinary learning transitions across the gap. Gap reconciliation does not reconstruct intragap drawdown.

Offline training continuation remains separate from live session recovery.

### Execution guidance

Stages 01–03 establish the dataset and trained forecasting models. Stages 04–07 are alternative research branches, not mandatory sequential dependencies.

Market-only Deep RL can operate without forecasting experts. Forecast-assisted trading requires compatible trained experts. Learned ensemble fusion requires its existing training prerequisites. Suite continuation requires the matching original experiment plan.

Use validation for model selection and reserve the test partition for final evaluation. Sifting can permanently delete experiments after confirmation. Trading operations are research simulations, not exchange order execution.

The Offline / Frozen Models column includes historical training and live inference without online learning. The Online / Adaptive Learning column includes operations that update neural models or RL agents from incoming observations.

Open the graphical Command Builder with `python main_command_builder.py` or the Terminal Command Center with `python main.py --manual`.

The initial dataset download is a standalone data-module command, not a `main.py` flag.

Implementation coverage and runtime validation are separate: this roadmap describes implemented operations, not a claim that every configuration has completed extended testing.

## Learning capability matrix

| Capability | Offline | Online |
|---|:---:|:---:|
| Automated experiment sifting | ✓ | N/A |
| Individual deep learning | ✓ | ✓ |
| Deep ensemble learning | ✓ | ✓ |
| RL-assisted individual forecasting | N/A | ✓ |
| RL-assisted ensemble forecasting | N/A | ✓ |
| RL-controlled individual adaptation | N/A | ✓ |
| RL-controlled ensemble adaptation | N/A | ✓ |
| RL-based ensemble expert selection | N/A | ✓ |
| Classical RL trading policy | ✓ | ✓ |
| Deep RL trading — Dense Double DQN (`dqn01`) | ✓ | ✓ |
| Deep RL trading — LSTM Double DQN (`dqn02`) | ✓ | ✓ |
| Deep RL trading — Conventional Attention Double DQN (`dqn03`) | ✓ | ✓ |
| Deep RL trading — Unified Attention Double DQN (`dqn04`) | ✓ | ✓ |
| Deep RL trading — Residual Unified Attention Double DQN (`dqn05`) | ✓ | ✓ |

**Legend:** ✓ Implemented · N/A Intentionally outside the current architectural scope · 🚧 Coming soon (planned, not yet implemented).

Offline and online refer to historical-data and live-data workflows, respectively. Online RL-assisted forecasting can operate with either offline-trained or continuously adapting neural networks. Implementation status does not imply completed runtime validation. Trading modes are for simulation, not live order execution.

## Framework architecture and learning capabilities

The following conceptual figures illustrate the learning lifecycle, adaptation mechanisms, research infrastructure and potential extensions. They are not literal execution graphs or evidence of forecasting superiority. RL forecasting uses bounded corrections and expert selection, rather than continuous RL ensemble weighting; classical and Deep RL trading simulations are separate offline and online workflows described in Section 5. Validation remains in progress.

## Reinforcement learning quick start

See [Section 5 — Reinforcement learning](#5-reinforcement-learning) for complete usage, configuration, recovery and limitations.

| Operation | Command |
|---|---|
| RL forecast refinement | `python main.py --config run08 --live-adaptive` |
| RL online learning | `python main.py --config run08 --live-online-adaptive` |
| RL ensemble | `python main.py --config run08 --live-ensemble-adaptive` |
| Recover adaptive RL or online trading | `python main.py --live-rl-recover EXPERIMENT_ID` |
| Classical trading simulation | `python main.py --config run08 --offline-trading-policy` |
| Deep RL trading simulation | `python main.py --config run08 --offline-deep-trading-policy --rl-config dqn01` |
| Online classical paper trading | `python main.py --online-trading-policy --rl-trade-minutes 1` |
| Online Deep RL paper trading | `python main.py --online-deep-trading-policy --rl-config dqn01` |

All five profiles can be selected in either Deep RL trading operation using `--rl-config`. For example, replace `dqn01` with `dqn02` (LSTM), `dqn03` (conventional attention), `dqn04` (Unified Attention) or `dqn05` (residual Unified Attention).

Trading modes display a main price plot. Live trading and offline Deep RL offer optional analytics; offline classical RL still displays both plots automatically. All four trading modes resolve the trading interval from CLI, YAML or an interactive prompt (Enter = 1 minute). Deep RL resolves its profile and input mode from the applicable configuration or prompts when missing.

## License and intellectual property

Copyright © 2026 Zanyar Zohourianshahzadi. All rights reserved.

The **entire BTC OHLCV Research Framework (with Unified Attention)**, including its original Unified Attention implementations, architecture variants, data pipelines, training and inference mechanisms, ensemble and online learning systems, supporting infrastructure and documentation, is distributed under the custom **Non-Commercial No-Derivatives Research License (NC-ND 1.0)**, to the extent of the copyright holder’s applicable rights.

Non-commercial research, education, execution, supported configuration, training and evaluation are permitted. Unauthorized source modifications, redistribution, commercial use, real-money trading and monetization of generated models or predictions are prohibited under the license terms. Separate written authorization may be granted by the copyright holder.

See [LICENSE](LICENSE) for the complete terms. This is source-available software, not OSI-approved open-source software. Third-party materials retain their respective licenses. These terms do not claim exclusive ownership of independently developed implementations or unprotectable architectural ideas.

## Getting started

1. Clone or download the repository and enter its root directory (`BTC_Pred` in the examples).
2. Install Miniconda and create the environment for your operating system and hardware.
3. Download the initial dataset using the included Python module.
4. Develop or select an architecture, configure experiments, train and evaluate models offline.
5. Deploy registered models individually or as ensembles, optionally enable online learning, and recover interrupted sessions.

All commands below are run from the repository root with the appropriate Conda environment activated. Replace uppercase placeholders such as `MODEL_ID` with actual values.

## 1. Installation

Install [Miniconda](https://docs.anaconda.com/miniconda/) for your operating system and processor architecture. Apple Silicon users must select the native ARM64 installer, not the Intel installer. Windows NVIDIA users should install Miniconda inside their WSL2 Linux distribution and use a compatible NVIDIA driver. Python is installed automatically by Conda; no separate Python installation is required.

The environment specifications use Python 3.12, TensorFlow 2.19.1, Keras 3.16.0, NumPy 2.1.3, pandas 3.1.2, Matplotlib 3.11.2, protobuf 5.29.6, scikit-learn 1.10.0 and SciPy 1.18.1. Platform-specific system dependencies are resolved automatically. The Mac profile also uses TensorFlow Metal 1.2.0; NVIDIA profiles use TensorFlow's CUDA extra.

| Platform | Environment file | Status |
|---|---|---|
| macOS Apple Silicon | `environments/Mac-OS-26.7.3.yml` | Fresh installation reported passed |
| Ubuntu NVIDIA | `environments/Ubuntu-NVIDIA.yml` | Provided, untested |
| Ubuntu CPU | `environments/Ubuntu-CPU.yml` | Provided, untested |
| Windows NVIDIA (WSL2) | `environments/Windows-WSL2-NVIDIA.yml` | Provided, untested |
| Windows CPU | `environments/Windows-CPU.yml` | Provided, untested |

Choose **one** environment:

```bash
# macOS Apple Silicon
conda env create -f environments/Mac-OS-26.7.3.yml
conda activate Mac-OS-26.7.3

# Ubuntu NVIDIA
conda env create -f environments/Ubuntu-NVIDIA.yml
conda activate Ubuntu-NVIDIA

# Ubuntu CPU
conda env create -f environments/Ubuntu-CPU.yml
conda activate Ubuntu-CPU

# Windows NVIDIA (inside WSL2)
conda env create -f environments/Windows-WSL2-NVIDIA.yml
conda activate Windows-WSL2-NVIDIA

# Native Windows CPU
conda env create -f environments/Windows-CPU.yml
conda activate Windows-CPU
```

Verify the installation:

```bash
python --version
python -m pip check
python -c "import platform; import tensorflow as tf; print(platform.machine()); print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
python -m unittest discover -s test_utils -v
```

An empty GPU list is expected for CPU profiles. For Metal, verify `arm64` and GPU detection. If Conda reports `osx-64` on Apple Silicon, check that the native installer is being used. The environment files are dependency specifications, not exact cross-platform lockfiles.

## 2. Initial dataset installation

The repository distributes the downloader, not the large historical CSV. The source is the [Bitcoin Historical Data dataset on Kaggle](https://www.kaggle.com/datasets/mczielinski/bitcoin-historical-data).

```bash
python data/DL_BTC_Data.py
python main.py --days 0
```

The downloader uses KaggleHub, finds `btcusd_1-min_data.csv` in its cache and copies it into the module's own directory. It preserves an existing destination and uses a temporary file before publishing the CSV. No manual file movement is needed. KaggleHub is included in the environments; internet access and any required Kaggle authentication are the user's responsibility.

```text
data/
├── DL_BTC_Data.py
└── btcusd_1-min_data.csv   # generated locally
```

For subsequent updates use the framework, not the initial downloader:

```bash
python main.py --update-data
python main.py --config run08 --prepare
```

Updates create immutable snapshots; the canonical data path automatically selects the latest snapshot. Preserve the original CSV and snapshots used by experiments. Update once before a controlled experiment batch, not between trials. Pin the same snapshot with `--data PATH_TO_SNAPSHOT` if necessary.

Suggested Git exclusions (do not commit downloaded data, generated artifacts or private credentials):

```gitignore
data/*
!data/DL_BTC_Data.py
experiments/
logs/
__pycache__/
*.pyc
.DS_Store
```

These rules do not untrack previously committed files.

## 3. Offline capabilities

**Pipeline:** inspect/update data → prepare features and targets → select/develop architecture → configure → train → validate → test → register and preserve artifacts.

### 3.1. Inspect and prepare data

```bash
python main.py --days 0
python main.py --days 7
python main.py --config run08 --prepare
python main.py --days 30 --prepare --features extended_price --normalization standard
```

`--days 0` selects all history. Preparation reports dataset provenance, UTC boundaries, features, partitions and persistence baselines. Training prepares its own data; standalone preparation is a sanity check, not a required cached input.

| Setting | Choices |
|---|---|
| Features | `basic`, `relative`, `extended`, `relative_price`, `extended_price` |
| Normalization | `none`, `standard`, `robust` |
| Target | `absolute`, `difference`, `return`, `log_return` |
| Horizon | Positive integer, minutes |
| Split | Chronological train/validation/test; test is the remainder |

Normalization is fitted on training data. Completed candle timestamps and target availability must be respected to avoid leakage.

### 3.2. Develop architectures

Add a public Python module to `architectures/` with a valid identifier as its filename (underscores, not dots). Discovery is automatic. Existing examples include `attention`, `attention_unified`, `attention_residual_unified` and its `_v1_2`, `_v1_3`, `_v1_4` variants.

The required interface returns an **uncompiled** Keras model with a scalar regression output. The framework compiles it with the configured optimizer and loss.

```python
# architectures/my_architecture.py
from tensorflow import keras
from tensorflow.keras import layers


def build_model(n_features, cfg):
    inputs = keras.Input(shape=(n_features,))
    x = inputs
    for _ in range(cfg.blocks):
        x = layers.Dense(cfg.ff_dim, activation=cfg.activation)(x)
    return keras.Model(inputs, layers.Dense(1)(x))
```

Register custom layers with Keras serialization and implement their configuration as needed; verify loading in a fresh process as well as training. Follow the existing attention modules for shared projections and residual cross-attention.

```bash
python main.py --config run08 --model my_architecture --from-scratch --exp-name custom
```

### 3.3. Configure experiments

Place YAML profiles in `configs/`. A profile represents a distinct configuration, not an individual run. Reuse it for repeated trials with different experiment names. CLI overrides take precedence over YAML. Use `--config run08`, not a filename or path.

Example `configs/my_experiment.yaml` (baseline settings with two blocks):

```yaml
data_path: data/btcusd_1-min_data.csv
historical_days: 7
horizon: 5
train_fraction: 0.8
validation_fraction: 0.1
seed: 42
heads: 12
key_dim: 64
blocks: 2
ff_dim: 128
activation: elu
activation_res: relu
model: attention_residual_unified
learning_rate: 0.001
optimizer: adamw
weight_decay: 0.0001
clipnorm: 1.0
lr_scheduler: cosine
lr_patience: 10
lr_factor: 0.5
min_lr: 1.0e-06
warmup_epochs: 5
batch_size: 128
epochs: 200
patience: 50
checkpoint_monitor: val_mae
early_stopping_monitor: val_mae
lr_monitor: val_mae
shuffle: true
target: absolute
feature_set: extended_price
normalization: standard
loss: mse
```

### 3.4. Train controlled experiments

```bash
python main.py --config run08 --from-scratch --exp-name baseline
python main.py --config run08 --blocks 2 --from-scratch --exp-name depth2
python main.py --config run08 --blocks 4 --from-scratch --exp-name depth4
python main.py --config run08 --activation-res sigmoid --from-scratch --exp-name sigmoid
python main.py --config run08 --loss huber --from-scratch --exp-name huber
```

Change one factor at a time. Keep the dataset snapshot, seed, horizon, preprocessing and other settings fixed. For a quick execution check (not a performance experiment):

```bash
python main.py --config run08 --from-scratch --epochs 3 --warmup-epochs 1 --exp-name smoke
```

| Mode | Example |
|---|---|
| Interactive training | `python main.py --config run08 --train` |
| Fresh training | `python main.py --config run08 --from-scratch` |
| Load saved model | `python main.py --load --model-id MODEL_ID` |
| Continue training | `python main.py --resume --model-id MODEL_ID --epochs 20` |

Exact model IDs select saved configurations unless explicitly overridden; incompatible changes are rejected. Offline resume creates a child experiment, restoring the latest committed epoch when available; --epochs specifies additional epochs, even when fewer than the original warmup duration; the saved warmup setting is retained. Keep the original dataset and model artifacts. Use fresh training for changed objectives. Interactive resume offers fine-tuning on updated data.

### 3.5. Loss functions and optimization

Let `e = y_true - y_pred` in the model's target space. For offline forecasting experts, all nine losses are selected through `--loss` or YAML `loss`. Existing profiles without a loss field default to MSE.

| Loss identifier | Objective |
|---|---|
| `mse` | Mean squared error (default) |
| `mae` | Mean absolute error |
| `combined_squared` | Square of the sum of batch MSE and MAE |
| `combined_linear` | Sum of batch MSE and MAE |
| `huber` | Huber, delta = 0.1 |
| `log_cosh` | Log-cosh |
| `power` | Mean absolute error raised per sample to power 1.5 |
| `quantile` | Pinball loss, tau = 0.75 |
| `cauchy` | Cauchy, scale = 0.1 |

Huber and Cauchy thresholds apply to the model target scale, not USD. Quantile estimates an upper conditional quantile rather than a conditional mean. These fixed parameters are experimental, not optimized. Compare all models using common out-of-sample metrics, not raw loss values.

Optimizers: `adam`, `adamw`. Schedulers: `none`, `plateau`, `cosine`; experimental candidate option: `reinforcement`. Activations: `gelu`, `relu`, `swish`, `leaky_relu`, `elu`, `tanh`, `sigmoid`. Other controls include weight decay, gradient clipping, warmup, early stopping, batch size and seed.

### 3.6. Automated experiment suites

Compare multiple YAML profiles with a fixed loss in one suite:

```bash
python main.py --suite --suite-configs run08 main_offline main_live_online --suite-losses mae --exp-name depth_mae
```

This trains three fresh models and produces one validation ranking. Each profile retains its own architecture and training settings; explicit CLI overrides apply to every profile. Omitted grid dimensions inherit each profile individually. Duplicate profile names are deduplicated by the CLI. Do not combine `--config` with `--suite-configs`. Profiles must share the pinned dataset, historical window, horizon and split fractions; the existing validation sample/baseline comparison guard remains active. The plan records effective settings per profile, and results and plot labels identify the profile. In the graphical Command Builder, select **Multi-config suite** and enter space-separated YAML names; the top single-profile selector is ignored in this mode. Existing single-profile suites are unchanged in usage.


```bash
python main.py --config run08 --suite --suite-features relative_price extended_price --suite-normalizations standard robust --suite-seeds 42 43 44
```

Compare all nine training objectives with a fixed architecture and profile:

```bash
python main.py --config run08 --suite --suite-losses mse mae combined_squared combined_linear huber log_cosh power quantile cauchy --exp-name run02
```

Combine dimensions as needed:

```bash
python main.py --config run08 --suite --suite-features relative_price extended_price --suite-normalizations standard robust --suite-seeds 42 43 --suite-losses mse mae --exp-name full_grid
```

Checkpoint selection, early stopping and plateau LR scheduling default to `val_mae` (scaled target MAE), independently of the training loss. All three accept `val_loss`, `val_mae`, and `val_price_mae` (USD MAE reconstructed from validation predictions for every target type). Price MAE is logged every epoch and requires an additional validation inference pass. The saved `model.keras` is reloaded from the best checkpoint. On resume the parent best model is retained unless a new epoch improves the selected checkpoint metric. Global epoch counts are recorded; older parent summaries without global counts use their recorded session count. Resume restores latest.keras, optimizer, global epoch, scheduler and early stopping state from training_state.json. The original cosine schedule continues to its original endpoint and then holds min_lr; warmup is not repeated. Best checkpoint is inherited independently. Legacy models without latest state resume from the best epoch at saved LR with fresh callback counters and a warning; exact recovery is impossible. Resume requires matching optimizer, scheduler, monitor and training settings. Interrupted or failed runs with intact committed checkpoints can be resumed by explicit ID. Recovery verifies checkpoint hashes, finite model and optimizer variables, and validation predictions; failed parents remain unchanged. RNG/shuffle state is not restored, so continuation is not bitwise identical. Checkpoint hashes detect inconsistent artifacts after interruption during saving. Existing models are not modified. Suites forward all three monitors. `lr_monitor` affects plateau only.

The suite trains one fresh model per unique Cartesian combination (16 in the full-grid example). Omitted dimensions inherit the effective configuration, including `--loss` when `--suite-losses` is absent. Explicit suite dimensions appear in child experiment labels (for example `run02_huber_001`). Each child is evaluated on validation data, and results are ranked by common USD MAE, not by training loss. The graphical Command Builder accepts space-separated loss identifiers and shows the model count; the Command Center includes ready-to-run examples. Suite options require `--suite`.

Add `--suite-calibrate` for validation calibration. Suites run sequentially on a pinned dataset and compare validation results with consistent boundaries and persistence baselines. Individual training or validation subprocess failures are recorded in suite_progress.json, suite_failures.json and suite_results.csv; subsequent cases continue. Only successful cases are ranked and plotted. A suite with child failures is marked completed_with_failures; if all fail, no comparison plot is generated. Dataset integrity errors and interruptions still abort the suite. Interrupted suites do not automatically resume. Suite reports are stored as uniquely prefixed `suite_*` files in the reserved `experiments/_suites/` directory (or under the configured experiment root). No per-suite directory is created. Model discovery and experiment resolution exclude this reserved directory. Each trained model occupies one experiment folder under offline/; validation and test evaluations are stored in `experiments/offline/MODEL_ID/evaluations/SPLIT/EVALUATION_ID/`. Suite children return explicit result paths, so concurrent runs cannot be confused by directory scanning. Concurrent training still shares hardware and requires an unchanged dataset. Existing folders are not migrated.

### 3.7. Evaluate and visualize

```bash
python main.py --evaluate validation --model-id MODEL_ID
python main.py --evaluate validation --model-id MODEL_ID --calibrate --plot
python main.py --evaluate test --model-id MODEL_ID --plot
python -m framework.dashboard experiments/offline/MODEL_ID/evaluations/validation/EVAL_ID
```

Calibration is validation-only; use `--calibration-window 120 --calibration-minimum 20` to customize it. The original model dataset is selected for evaluation unless explicitly overridden; matching dataset content is required. Use validation for model selection and reserve test data for final assessment. Compare USD MAE, persistence improvement, directional accuracy and return diagnostics at identical target timestamps. If a test partition is used to train ensemble fusion, it is no longer independent final test data.

## 4. Online capabilities

**Pipeline:** registered offline experts → individual or ensemble inference → optional adaptation → matured forecast scoring → checkpoint publication → recovery.

### 4.1. Individual live inference

```bash
python main.py --live
python main.py --live --model-id MODEL_ID
python main.py --live --model-id MODEL_ID --live-limit 3 --no-live-plot
```

All four individual modes (`--live`, `--live-online`, `--live-adaptive`, `--live-online-adaptive`) offer a numbered list of completed loadable models in `experiments/offline/` when no model ID is supplied. Enter selects the first model; invalid choices are retried. Explicit IDs and recovery bypass the menu. Noninteractive runs require a model ID in CLI or YAML. Display provider and analytics are ordinary YAML settings. The model uses saved preprocessing and target scaling; display providers do not replace Bitstamp model inputs and scoring. Live calibration is automatic. The live dashboard displays actual, raw and calibrated forecasts at their proper target timestamps. `--live-limit` counts issued forecasts, not matured scores; zero means unlimited. Stop with Ctrl+C or close the figure.

### 4.2. Static ensemble inference

```bash
python main.py --config run08 --live-ensemble
python main.py --live-ensemble --ensemble-method mean --ensemble-strategy architectural --horizon 5 --ensemble-models ID1 ID2
python main.py --live-ensemble --ensemble-method learned --ensemble-strategy architectural --horizon 5 --ensemble-models ID1 ID2
```

Interactive selection covers missing method, strategy and eligible experts. Target horizon uses CLI, YAML or its ordinary default. Select expert numbers separated by spaces when prompted. At least two eligible experts are required.

| Method | Behavior |
|---|---|
| Mean | Same-horizon arithmetic price averaging; mixed horizons use implied per-minute log returns projected to the target horizon |
| Learned | Fresh fusion network initialized at the mean; learns from matured live predictions while experts remain frozen |

| Strategy | Expert selection |
|---|---|
| Architectural | Distinct architecture signatures at the same horizon |
| Temporal | Same architecture signature at different native horizons |
| Hybrid | Multiple architecture signatures and native horizons |

Architecture signatures include structure, depth, dimensions, activations and input width. Different losses alone do not make two experts architecturally distinct. Fresh live learned fusion does not require common held-out partitions or historical fusion pretraining. Its initial correction is zero; recovery restores saved fusion weights. Mixed-horizon return projection is a modeling assumption.

### 4.3. Individual online learning

```bash
python main.py --live-online --model-id MODEL_ID --online-method incremental
python main.py --live-online --model-id MODEL_ID --online-method epoch
```

Incremental training updates on newly matured samples; epoch training performs a pass over a rolling labeled window. Fresh online sessions prepare isolated datasets and preserve the original offline snapshot. Training uses completed candles, while inference uses developing candles. Experts inherit their saved loss and optimizer state; no separate online loss setting is needed.

### 4.4. Adaptive ensembles

```bash
python main.py --config run08 --live-ensemble-online
python main.py --config run08 --live-ensemble-online --ensemble-method mean --online-method incremental
python main.py --config run08 --live-ensemble-online --ensemble-method mean --online-method epoch
```

For learned ensembles, choose which components adapt:

| Scope | Experts | Fusion |
|---|---|---|
| `experts` | Adaptive | Fixed |
| `fusion` | Fixed | Adaptive |
| `both` | Adaptive | Adaptive |

```bash
python main.py --config run08 --live-ensemble-online --ensemble-method learned --online-method incremental --online-scope experts
python main.py --config run08 --live-ensemble-online --ensemble-method learned --online-method incremental --online-scope fusion
python main.py --config run08 --live-ensemble-online --ensemble-method learned --online-method incremental --online-scope both
```

Replace `incremental` with `epoch` for epoch-based adaptation. Mean ensembles and individual models support expert adaptation only. Experts may use different saved losses, subject to selection compatibility; fresh learned fusion uses YAML `fusion_loss` (MSE default), supporting all nine registered forecasting losses. Recovery retains the saved objective. Fusion adapts on recorded predictions once their targets mature, not recomputed predictions. Initial fusion sample counts may be zero. Online startup verifies each expert snapshot and selects the newest verified history (ties use row count and path). Experts retain their own preprocessing. Fresh online learned fusion uses a zero-initialized correction over horizon-weighted expert returns, with no historical fusion pretraining.

### 4.5. Online controls and asynchronous publication

| Option | Meaning |
|---|---|
| `--online-method` | `incremental` (default) or `epoch` |
| `--online-learning-rate` | Default 0.00001 |
| `--online-interval` | Minutes; incremental accepts 1, epoch defaults to 5 |
| `--online-days` | Finite online window for all-history experts; saved windows otherwise govern |
| `--online-scope` | `experts`, `fusion`, `both` where applicable |
| `--live-limit` | Forecast count; 0 unlimited |
| `--no-live-plot` | Disable live chart |

```bash
python main.py --live-online --model-id MODEL_ID --online-method epoch --online-interval 5 --online-learning-rate 0.0001
```

Serving and adaptive models are separate. A background worker trains, verifies and checkpoints the updated generation before publication; inference continues on the previous generation during training. Delayed labels, training cursors and pending observations are tracked. Invalid developing observations may be deferred or skipped. Polling is best effort, not a real-time deadline. Failed adaptation requires recovery from the last committed state; uncommitted observations can be lost on abrupt termination.

#### Online learning rate scheduling

The default `constant` preserves previous behavior. All policies retain the saved expert loss, optimizer and optimizer slots; only the global LR changes. Schedulers operate independently for each adaptive expert and, where enabled, the fusion model. Frozen models are not scheduled. Offline callback policies are not inherited.

| CLI option | Default / meaning |
|---|---|
| `--online-lr-scheduler` | `constant`, `cosine_restart`, `plateau`, `adaptive`, experimental `reinforcement` |
| `--online-lr-cycle` | 60 nonempty training generations per model |
| `--online-min-lr-ratio` | 0.1 times initial online LR |
| `--online-max-lr-ratio` | 2.0 times initial online LR (adaptive only) |
| `--online-lr-window` | 60 newly matured forecast scores minimum per evaluation block |
| `--online-lr-patience` | 3 non-improving evaluation blocks (plateau) |
| `--online-lr-factor` | 0.5; multiply to reduce, divide to increase |
| `--online-lr-threshold` | 0.05 relative change threshold |

Cosine restarts use a discrete cosine cycle, starting at the initial online LR. Plateau and adaptive use the ratio of summed absolute forecast errors to summed persistence errors from disjoint blocks of previously issued, matured live forecasts. Blocks may contain forecasts from multiple generations and are consumed only when a model trains. Zero persistence-error blocks are skipped. Plateau compares against the best observed block; adaptive compares with the previous block, increasing LR on deterioration and reducing on improvement. This is an experimental heuristic, not a proven drift detector. No candidate rollback is performed. Forecasts can overlap in time. Scheduler state, score totals and settings are checkpointed; old sessions without scheduler settings recover as constant. Online LR scheduler controls are available in every YAML profile, CLI and Command Builder. For new sessions, explicit CLI options override the selected profile, which overrides framework defaults. The Command Builder loads profile values and emits the displayed online scheduler settings explicitly. Offline training ignores these controls. Recovery restores saved session settings and rejects conflicting explicit CLI overrides; legacy sessions default to constant.

```bash
python main.py --live-online --model-id MODEL_ID --online-lr-scheduler cosine_restart
python main.py --live-online --model-id MODEL_ID --online-lr-scheduler plateau
python main.py --live-online --model-id MODEL_ID --online-lr-scheduler adaptive
python main.py --live-online-recover ONLINE_ID
```

## 4.6. Recovery

Omit the experiment ID to select a committed session interactively:

```bash
python main.py --live-recover
python main.py --live-online-recover
python main.py --live-rl-recover
```

The menus separate non-adaptive live, non-adaptive online and RL sessions, including both online trading modes. They check checkpoint metadata and required artifacts; full compatibility is verified during recovery. Stop the original process first. Explicit IDs bypass selection and remain required in noninteractive execution. Leave the recovery ID blank in the Command Builder to use the menu.

**Adaptive online session:** only the previous online experiment ID is required (not the parent offline model ID).

```bash
python main.py --live-online-recover ONLINE_ID
```

The framework restores saved mode, experts, fusion where applicable, optimizer state, objectives, training cursors and committed generation. Recovery continues in the selected existing experiment directory. The latest two committed snapshots are retained in `online_snapshots/`; `online_latest.json` identifies the current checkpoint. Do not recover the same checkpoint concurrently.

**Static live session (individual or ensemble):** mode is detected from the checkpoint.

```bash
python main.py --live-recover LIVE_ID
```

Both modes continue in the selected existing directory. Individual recovery restores model identity and calibration settings; restore the saved display provider. Ensemble recovery restores expert identities, saved fusion, pending forecasts, metrics and display settings. Stop the original process before recovery.

## 5. Reinforcement learning

### 5.1. Adaptive forecasting and online learning

These opt-in modes preserve the original live modes and model files. No exchange orders are sent.

```bash
python main.py --live-adaptive  # interactive expert selection
python main.py --live-adaptive --model-id EXPERIMENT_ID
python main.py --live-online-adaptive --model-id EXPERIMENT_ID
python main.py --live-ensemble-adaptive --ensemble-method mean
python main.py --live-rl-recover EXPERIMENT_ID
python main.py --offline-trading-policy --days 30 --rl-trade-minutes 60 --rl-episodes 20
```

The command builder exposes dedicated RL operations and **Command center preset**. Existing CLI settings: `rl_alpha`, `rl_epsilon`, `rl_cap` (fraction of current price, max .02), `rl_trade_minutes`, `rl_episodes`, `rl_fee_bps`, `rl_slippage_bps`, `rl_funding_bps`, `rl_drawdown_limit`. CLI uses hyphens. The forecast agent is a delayed contextual bandit (baseline or bounded +/- correction, plus individual expert selection for ensembles). It logs baseline, action and adjusted prediction in existing forecast/score CSVs. Online controller uses delayed tabular Q updates from the raw forecast error and chooses learning-rate multipliers 1, .5, .25, capped at configured online learning rate. This is an experimental credit assignment approximation, not a proven optimal controller. Online snapshots contain policy and RNG state; crash recovery rolls back to last committed generation, as in existing online mode. Live recovery uses live_state.json. Existing scheduler and loss configuration remain in effect.

### 5.2. Classical Q-learning trading

Trading policy uses a separate tabular Q agent with previous completed bar return and current position, actions flat/long/short, fixed 1x exposure, chronological 80/20 train/test split, fixed fee/slippage/funding assumptions and a drawdown stop checked at bar boundaries. It writes trading_policy.json, trading_scores.csv and trading_summary.json with flat/long/short baselines. This is a simplified close-to-close simulation, not a perpetual exchange fill/liquidation model. Funding is a configurable cost proxy, not historical funding. This offline classical policy does not use supervised forecast inputs or support offline trading resume. Separate online trading modes are described below. Offline forecast-agent replay, continuous ensemble weights, PPO/SAC and dedicated RL suites are not implemented. No claim of profitability. Existing live plots display the adjusted prediction; raw baseline is in CSV. Test on Mac before relying on any adaptive mode.

### 5.3. Learned ensemble fusion loss
Fresh learned standard, online and RL-adaptive ensemble sessions use `fusion_loss` from the selected forecasting YAML (MSE default). Mean ensembles ignore this setting. The choice is recorded in `fusion_objective.json` and, for online sessions, checkpoint objective metadata. Recovery reuses the saved model and objective without a new loss prompt; legacy online checkpoints default to MSE. Expert objectives are unchanged.

### Online RL trading (live paper simulation)

```bash
python main.py --online-trading-policy --rl-trade-minutes 1 --live-limit 10
python main.py --online-deep-trading-policy --rl-config dqn01 --rl-trade-minutes 1 --live-limit 10
```

Both modes cold-start a trading agent, use completed UTC market bars, and update only after the next decision close. No exchange orders or expert model updates occur. Deep RL uses the selected independent YAML profile and market/forecast/hybrid prompt; expert forecasts retain native horizons. All five DQN profiles are supported by the same online agent and replay infrastructure. Online Deep RL uses fixed clipped raw features rather than offline fitted normalization; replay warmup is not reduced. A short live smoke test checks startup and decision handling, not necessarily gradient updates: the default warmup is 64 matured transitions. A longer session (for example 90 minutes with one-minute decisions) can exercise learning if uninterrupted and not stopped by drawdown. `--live-limit` is elapsed session time in minutes for online trading; zero is unlimited. An in-flight decision transaction may finish before shutdown. Forecasting modes retain their forecast-count limit. Offline episode settings do not govern online learning. Costs, drawdown stop and flat/long/short benchmarks reuse the existing simulator conventions. A missed boundary during active execution stops the session. Delayed recovery skips missed decisions and marks the last committed paper action to the next valid close, charging its original turnover cost once and elapsed funding. No gap transition enters the Q-table or replay buffer. `trading_gaps.csv` records reconciliation separately from ordinary scores and is checkpointed. Drawdown is checked at the recovery close, not reconstructed intragap. Recovery accepts an explicit `--live-limit` override (including zero for unlimited); omission retains the original trading duration. Both online trading modes reuse the single-flight TrainingWorker: market acquisition, agent updates, decisions and checkpoint writes execute on the worker; the main thread polls committed results and services the GUI. A decision transaction must still finish within its bar interval; trading does not issue speculative decisions while a previous transaction is running. Logs and agent snapshots are saved; recover committed sessions with `--live-rl-recover EXPERIMENT_ID` as described below. Both modes open the main price window immediately when plotting is enabled; the analytics window is optional. Display-only spot polling runs independently (approximately every five seconds); completed decision-bar closes drive rewards and learning. The price axis is anchored at the first spot price ±$1,000, with $500 major and $50 minor ticks and one-minute UTC X-axis ticks. With plotting enabled both modes save `trading_price.png`; `trading_dashboard.png` is saved when analytics is enabled. Use `--no-live-plot` to disable visualization. Plot history starts fresh on recovery. Ending a session reports marked equity, not a forced liquidation. Both modes have passed startup, decision, settlement and checkpoint smoke tests on Apple Silicon; online DQN weight updates and recovery remain to be verified.

Deep RL permanent defaults are defined in `DeepRLConfig` in `framework/deep_rl_models.py`. The selected YAML profile overrides those defaults; `dqn01.yaml` is the default selection, not a dependency of other profiles. The selected profile must exist, just as for forecasting profiles.

### 5.4. Deep RL trading (offline)

`--offline-deep-trading-policy` is separate from classical `--offline-trading-policy`. Select one or multiple frozen forecasting experts interactively, or supply `--model-id` / `--ensemble-models`. Expert native-horizon forecasts are separate DQN inputs, not a learned fusion output. Only common reserved expert test timestamps from verified original snapshots are used. These are split chronologically using `trading_train_fraction` (80/20 default) for DQN training/test; this repurposes the expert test partition and is not an independent final research test. No expert weights are changed. At startup choose Market only (1), Forecast only (2), or Hybrid (3, default). Market only skips experts and uses selected market history; Forecast only uses expert forecast returns; Hybrid combines forecasts with completed-bar return, body, range and log volume. All modes include current position and fit scaling on DQN training rows only. Market-only dates may differ from expert-held-out dates; align evaluation windows before comparing results. Noninteractive runs require `deep_input_mode` in YAML. All four trading modes use CLI or YAML `rl_trade_minutes`; if absent, interactive runs prompt (Enter = 1 minute), and noninteractive runs report the missing setting. Missing decision bars are rejected. The existing trading environment and benchmarks are shared.

```bash
python main.py --config run08 --offline-deep-trading-policy --rl-config dqn01 --rl-trade-minutes 15 --exp-name deep_rl_v1
python main.py --config run08 --offline-deep-trading-policy --rl-config dqn01 --deep-rl-episodes 2
```

Offline Deep RL preserves configured replay warmup and batch size without automatic reduction. Configured and effective settings are logged and saved. Short histories or early drawdown exits can limit learning; zero-update runs fail explicitly.

Independent profiles are under `configs/deep_rl/`; `--rl-config` accepts a profile name or YAML path. Omit it in either Deep RL trading mode to select from sorted, validated `.yaml` profiles interactively. Enter selects dqn01 if available, otherwise the first valid profile. Noninteractive execution requires `rl_config` in YAML or CLI. Explicit profiles bypass the menu; recovery uses saved settings. Leave the GUI profile field blank to enable selection.

```bash
python main.py --offline-deep-trading-policy
python main.py --online-deep-trading-policy
```

 `--deep-rl-episodes` and `--deep-rl-learning-rate` override the profile. Other DQN parameters are configured in YAML. All five Double DQN architectures share support for replay, target synchronization, epsilon decay, Adam/AdamW and Huber/MSE/MAE. The YAML `model` field selects a `dqn_` architecture from `architectures/` through the shared lazy architecture registry. Forecasting and Q-network catalogs are separated by the `dqn_` prefix. Profiles: `dqn01` Dense, `dqn02` LSTM, `dqn03` conventional attention, `dqn04` Unified Attention, `dqn05` residual Unified Attention. Temporal profiles use 16 chronological decision observations by default (`lookback`), with current account position broadcast as context. Offline training windows stay inside the training partition. Evaluation starts at the same test decision index for every architecture and may use preceding training observations as causal lookback context, without fitting on test data or using future observations. Training must still contain enough genuine observations for the configured lookback. Online windows use completed historical bars and causal frozen-expert predictions, without historical agent updates. Attention settings `heads`, `key_dim`, `blocks`, `activation_res` are YAML-only. Temporal windows increase replay memory and live inference cost. Trading interval, costs and drawdown use existing `--rl-*` trading flags. Offline Deep RL uses YAML `analytics_dashboard` and `live_price_provider`. The historical price/target-position plot is always displayed; analytics is optional. The selected provider supplies a current spot snapshot in the subtitle only, not historical prices or agent inputs; API failure is nonfatal. The main plot is saved as `trading_price.png` and optional analytics as `trading_dashboard.png`. Offline classical RL still automatically displays and saves both plots without these prompts. Deep RL saves effective config, expert identities, training CSV, online and target Keras models, replay and RNG/counter state, and trading scores/summary. Saved state is for inspection/future recovery; no automatic offline Deep RL trading resume yet; live simulation is available via the separate online operation. The command builder exposes classical and Deep RL trading and adaptive live modes. No exchange orders are placed.

The command builder leaves the trading interval blank by default: all four trading modes prompt when neither CLI nor YAML supplies it. Adaptive online operations expose existing online scheduler and adaptation settings. The reusable fixed-signature DQN training function avoids repeated Keras batch-training tracing.

### 5.5. Loss selection reference

| Workflow | Selection |
|---|---|
| Offline expert training | `--loss` or forecasting YAML `loss` (nine choices) |
| Offline suite | `--suite-losses` (nine choices; omitted inherits configured loss) |
| Load/resume expert | Saved loss; changing it requires fresh training |
| Individual/ensemble/adaptive online expert | Inherits saved expert loss |
| Fresh learned standard/online/adaptive ensemble | Interactive nine-loss menu; MSE default |
| Recovered learned ensemble | Saved fusion objective; no new selection |
| Classical tabular RL | Reward-based Q updates; no neural-network loss selection |
| Deep RL | Independent profile YAML `loss`: `huber` (dqn01 default), `mse`, `mae`; forecasting `--loss` does not select DQN loss |

The command builder exposes the expert loss and suite loss fields. Fusion selection happens in the terminal; DQN loss is configured in the selected Deep RL YAML profile. No separate CLI flags are required for either.

## 6. Framework interfaces

| Interface | Command |
|---|---|
| CLI help | `python main.py --help` |
| Interactive default | `python main.py` |
| Terminal Command Center | `python main.py --manual` |
| Graphical Command Builder | `python main_command_builder.py` |

The GUI generates commands for execution in the activated terminal. `command_center.csv` contains 193 numbered examples. The loss dropdown and CLI choices use the same centralized catalog in `framework/losses.py`. The Apple Silicon activation example uses `tf-arm-latest`; substitute your installed environment name if different.

## 7. Reproducibility, artifacts and verification

Each experiment has a unique ID under `experiments/` (override with `--experiment-dir`). New IDs use readable sequential names, e.g. `run14_001`, `run14_002`, `run14_001_r01`, `run14_001_r02`. Custom `--exp-name` supplies the base label; otherwise training uses the YAML profile and live operations use their mode. Suite children use profile and explicitly swept values; the custom suite name labels the report. Continuations retain their lineage and ignore custom naming overrides. Legacy timestamp IDs remain valid; their new continuations use a short label with a deterministic legacy lineage digest. Allocation is atomic within each experiment root; deleted highest-numbered IDs may be reused. Timestamps and parent identity are recorded in metadata. Existing folders are never renamed. Keep complete experiment directories, not just weights.

Directory convention (relative to the experiment root):

```text
experiments/
  offline/                       # Training, preparation, inspection, updates
    run05_mae_001/
      evaluations/validation/<evaluation_id>/
      evaluations/test/<evaluation_id>/
  live/                          # Individual live and adaptive forecasts
  online/                        # Individual online and online adaptive forecasts
  ensemble/                      # All ensemble forecasting modes
    ensemble_adaptive_001/online_snapshots/<generation>/
  trading/
    classical/                   # Offline and online tabular RL
      online_trading_policy_001/trading_snapshots/<generation>/state.json
    deep/                        # Offline and online Deep RL
      online_deep_trading_policy_001/trading_snapshots/<generation>/
        state.json
        model.keras
        target.keras
        replay.npz
  _suites/                       # Suite reports
```

Categories are selected by execution mode, not the custom name. Directories are created on demand. IDs are allocated under a shared root lock across categories; nested evaluation IDs are local to their split. Existing flat runs remain readable; move complete offline runs into `offline/` manually, preserving original dataset snapshots and metadata. No automatic migration or deletion is performed. SIFT operates exclusively within `experiments/offline/`, independently of suite status and all other experiment categories. The experiment root contains a hidden allocation lock file.

Each online trading experiment keeps its settings, logs, results, plots and checkpoint pointer at its root. Agent state and pending decisions are stored only in committed snapshots; Deep RL model, target and replay files are not duplicated at the root. At most two committed generations are retained after a successful checkpoint. Offline policy exports remain unchanged. Existing experiment directories and legacy exports are not migrated or deleted automatically. Trading recovery reuses the original experiment directory. All seven live forecasting modes also reuse their selected experiment directory on recovery.

| Artifacts (where applicable) | Purpose |
|---|---|
| `config.json`, `config_source.yaml`, `environment.json`, `status.json`, `experiment.log` | Effective settings, provenance, status and progress |
| `data_source.json`, `dataset_summary.json` | Dataset identity and summary |
| `preprocessing.json`, `partitions.json`, `target_scaling.json` | Feature transforms, splits and target scaling |
| `model.keras`, `best.keras`, `model_manifest.json`, `parent_model.json` | Checkpoints, integrity and lineage |
| `training_history.csv`, `training_summary.json`, `learning_curves.png` | Training results |
| `evaluation.json`, `predictions.csv`, `forecast_diagnostics.csv` | Offline results |
| `calibration.json`, `calibration_predictions.csv`, `dashboard.png` | Calibration and plots |
| `live_forecasts.csv`, `live_scores.csv`, `live_state.json`, `live_summary.json` | Live forecasts, matured scores and static recovery |
| `ensemble_models.json`, `expert_scores.csv`, `fusion.keras`, `fusion_scaling.json` | Ensemble membership and fusion |
| `online_objectives.json`, `online_latest.json`, `online_snapshots/` | Online objectives and committed recovery state |
| `suite_plan.json`, `suite_progress.json`, `suite_failures.json`, `suite_results.csv`, `suite_comparison.png` | Suite plan, progress, loss-aware validation ranking and comparison plot |
| `trading_policy.json` | Offline classical RL policy export |
| `deep_rl.keras`, `deep_rl_target.keras`, `deep_rl_state.json`, `deep_rl_replay.npz` | Offline Deep RL exports |
| `trading_scores.csv`, `trading_summary.json` | Trading benchmark results (offline and online) |
| `online_trading_config.json`, `trading_recovery.json`, `trading_latest.json`, `trading_snapshots/` | Online trading settings and authoritative committed recovery state |
| `trading_price.png`, `trading_dashboard.png` | Classical and Deep RL trading plots |
| `fusion_objective.json` | Selected learned fusion loss |
| `logs/exp_cmds_log.txt` | Invocation history, including failed commands |

```bash
python -m unittest discover -s test_utils -v
python -m unittest discover -s test_utils -p test_losses.py -v
python main.py --help
python main_command_builder.py
```

Loss-suite synchronization: eight focused suite and online Command Builder tests passed in a CPU-side audit environment without TensorFlow. Full training and regression verification remains required on the target environment.

Previous release verification (V9.2): All 115 unit tests passed on the Apple M4 Mac environment. Offline training continuation was verified across 10 + 5 + 2 epochs, preserving optimizer iterations (630, 945, 1071), original scheduler duration, minimum learning rate, global epoch numbering and cumulative history. Short resume requests no longer require a warmup override. Best/latest checkpoint selection when they differ, interrupted-training recovery and nonzero early-stopping patience recovery remain pending runtime verification. Exact RNG recovery is not implemented. No forecasting superiority or trading profitability is claimed. Completed-candle offline training and developing-candle live inference differ; prospective evaluation is essential.

## 8. Configuration and command reference

The following are the baseline `main.yaml` settings (MSE is the implicit default when absent). CLI overrides can be used with any compatible profile.

| YAML field | CLI override | Default |
|---|---|---|
| `data_path` | `--data` | `data/btcusd_1-min_data.csv` |
| `historical_days` | `--days` | `7` |
| `horizon` | `--horizon` | `5` |
| `train_fraction` | `--train-fraction` | `0.8` |
| `validation_fraction` | `--validation-fraction` | `0.1` |
| `seed` | `--seed` | `42` |
| `heads` | `--heads` | `12` |
| `key_dim` | `--key-dim` | `64` |
| `blocks` | `--blocks` | `2` |
| `ff_dim` | `--ff-dim` | `128` |
| `activation` | `--activation` | `elu` |
| `activation_res` | `--activation-res` | `relu` |
| `model` | `--model` | `attention_residual_unified` |
| `learning_rate` | `--learning-rate` | `0.001` |
| `optimizer` | `--optimizer` | `adamw` |
| `weight_decay` | `--weight-decay` | `0.0001` |
| `clipnorm` | `--clipnorm` | `1.0` |
| `lr_scheduler` | `--lr-scheduler` | `cosine` |
| `lr_patience` | `--lr-patience` | `10` |
| `lr_factor` | `--lr-factor` | `0.5` |
| `min_lr` | `--min-lr` | `1e-06` |
| `warmup_epochs` | `--warmup-epochs` | `5` |
| `batch_size` | `--batch-size` | `128` |
| `epochs` | `--epochs` | `200` |
| `patience` | `--patience` | `50` |
| `checkpoint_monitor` | `--checkpoint-monitor` | `val_mae` |
| `early_stopping_monitor` | `--early-stopping-monitor` | `val_mae` |
| `lr_monitor` | `--lr-monitor` | `val_mae` |
| `shuffle` | `--shuffle / --no-shuffle` | `true` |
| `target` | `--target` | `absolute` |
| `feature_set` | `--features` | `extended_price` |
| `normalization` | `--normalization` | `standard` |
| `loss` | `--loss` | `mse` |

Additional operation flags:

| Flags | Purpose |
|---|---|
| `--config`, `--exp-name`, `--experiment-dir` | Profile, label, artifact root |
| `--update-data`, `--buffer-minutes` | Snapshot update; buffer defaults to 10 |
| `--prepare` | Standalone preparation |
| `--train`, `--from-scratch`, `--load`, `--resume` | Training and model modes; last three mutually exclusive |
| `--evaluate`, `--model-id` | Validation/test and exact saved model selection |
| `--calibrate`, `--plot` | Validation calibration and offline evaluation dashboard |
| `--calibration-window`, `--calibration-minimum` | Defaults 60 and 12; minimum between 2 and window |
| `--suite`, `--suite-resume`, `--suite-configs`, `--suite-features`, `--suite-normalizations`, `--suite-seeds`, `--suite-losses`, `--suite-calibrate` | Validation experiment grid and saved suite recovery |
| `--live`, `--live-ensemble`, `--live-recover` | Static inference and individual/ensemble recovery |
| `--ensemble-method`, `--ensemble-strategy`, `--ensemble-models` | Ensemble configuration |
| `--online-lr-scheduler`, `--online-lr-cycle`, `--online-lr-window`, `--online-lr-patience`, `--online-lr-factor`, `--online-lr-threshold`, `--online-min-lr-ratio`, `--online-max-lr-ratio` | Online LR scheduling controls |
| `--live-online`, `--live-ensemble-online`, `--live-online-recover` | Adaptive inference and recovery |
| `--online-method`, `--online-learning-rate`, `--online-interval`, `--online-days`, `--online-scope` | Online adaptation controls |
| `--live-limit`, `--no-live-plot` | Live execution and display |
| `--live-adaptive`, `--live-online-adaptive`, `--live-ensemble-adaptive` | RL forecast refinement and adaptive online/ensemble operations |
| `--live-rl-recover` | Recover adaptive RL or online trading session by experiment ID |
| `--offline-trading-policy`, `--offline-deep-trading-policy` | Classical and Deep RL offline trading simulations |
| `--online-trading-policy`, `--online-deep-trading-policy` | Live paper trading and online agent updates |
| `--rl-config`, `--deep-rl-episodes`, `--deep-rl-learning-rate` | Optional DQN profile (interactive selection if omitted) and overrides |
| `--rl-alpha`, `--rl-epsilon`, `--rl-cap` | Tabular RL learning, exploration and forecast adjustment cap |
| `--rl-trade-minutes`, `--rl-episodes` | Trading decision interval and classical training episodes |
| `--rl-fee-bps`, `--rl-slippage-bps`, `--rl-funding-bps`, `--rl-drawdown-limit` | Trading simulation costs and drawdown stop |
| `--manual`, `--help` | Command Center and CLI reference |

Use `python main.py --help` for the authoritative parser options. The RL command reference was checked against the supplied latest repository archive; earlier sections retain the existing framework documentation. Runtime behavior on the final local checkout still requires the verification described in Section 7.



### Resume an offline suite

Select a saved suite interactively:

```bash
python main.py --suite-resume
```

The numbered menu lists saved suite plans in `experiments/_suites/`. Alternatively, supply an exact suite ID with `--exp-name suite_50Ep_002` (or a unique original name). Noninteractive recovery requires an explicit name. With only the recovery flag, optional name and experiment directory, the saved profiles, grid, epoch budget and calibration settings are restored automatically. Explicit configuration arguments instead use the original strict plan-matching workflow. Both Command Builder recovery operations generate the simplified command, with an optional suite ID. The original resolved plan and pinned dataset must match. The original epoch budget is retained; individual continuation receives
only the remaining epochs. Completed cases are skipped; pending cases start fresh.
The suite stores durable child receipts and case state alongside its original reports.
Native child crashes are marked interrupted when observed by the parent.
Legacy suites without durable state, missing or invalid checkpoints, and children
still marked running are rejected rather than guessed or silently restarted.
Individual resume retains its existing checkpoint and optimizer semantics.

### Offline continual learning (V9.5)

Both `--resume` and `--suite-resume` ask once in an interactive terminal, after selection (individual resume says training session instead of suite):

```text
Train on latest available data (fine-tune)?
To resume an interrupted suite, choose No.
(y/N):
```

Enter or N (also the noninteractive default) retains strict original dataset fingerprint verification and existing recovery behavior. Y updates the latest available historical dataset using the existing updater, prepares the configured historical window, and starts a new training phase from the parent latest checkpoint (legacy best if necessary). Feature and target scalers are preserved, while optimizer, LR schedule, callback counters, best checkpoint and epoch history restart. The requested epoch budget must exceed warmup. Parent artifacts remain unchanged; the new child records both dataset hashes. An unchanged snapshot is allowed with a warning. Explicit `--data` selects the update source for individual fine-tuning.

Suite fine-tuning requires a matching original plan and completed models for all cases. It updates data once, pins one new snapshot, and creates a separate suite report with a printed unique name and parent lineage. Each model fine-tunes for its configured suite epoch budget. To recover an interrupted fine-tuning suite, select its new suite ID with `--suite-resume` and answer N; completed cases are skipped and unfinished children continue on the new pinned snapshot. No additional CLI options are required. Updated windows may overlap prior training or validation; these are adaptation metrics, not independent prospective evidence. The updater retains its existing buffer and provider behavior.



### Automated experiment sifting

Run `python main.py --sift` or independently run `python test_utils/test_mae_analysis.py`. The Command Builder operation **Experiment sifting** and Command Center expose the same workflow. An optional existing `--experiment-dir` selects another experiment root for the CLI. No model is trained or loaded.

The utility scans exclusively within the `offline/` subdirectory of the selected experiment root and offers five interactive validation ranking criteria:

1. **Price MAE (USD)** — lower is better; unscaled price prediction error.
2. **Directional accuracy** — higher is better; overall accuracy of price movement direction.
3. **Balanced directional accuracy** — higher is better; equally weighted accuracy across market directions.
4. **Return Pearson correlation** — higher is better; correlation between predicted and actual returns.
5. **Gain against persistence (%)** — higher is better; relative price MAE improvement over persistence.

The leaderboard reports validation metrics, persistence comparison, architecture, depth, epoch budget and best epoch. Select 25%, 50% or 75% retention. Experiments missing the selected ranking metric are protected and excluded from the retention calculation. Review the keep/delete preview and type `DELETE` to permanently prune.

Incompatible validation cohorts, invalid or missing required artifacts, and running offline experiments block pruning. Suite metadata, suite status and all other experiment categories are completely ignored. Previously recorded suite reports may reference offline models that have subsequently been deleted.

Stop all training, live and ensemble processes before sifting; there is no global lock shared with training. Back up models before deleting. The standalone utility uses only the Python standard library and does not import framework modules.

## Latest Version History

**V11.9** — Interactive offline experiment sifting with five selectable validation ranking criteria: price MAE, directional accuracy, balanced directional accuracy, return Pearson correlation and gain against persistence. Sifting operates exclusively within the offline experiment directory, independently of suite status. Existing experiment-level safeguards and explicit deletion confirmation are preserved. No new CLI arguments or dependencies.

**V11.8** — Documentation-only refresh: seven conceptual figures covering framework architecture, adaptive forecasting, research lifecycle, reinforcement learning, Deep RL profiles, cross-domain reuse and validation priorities. No code, CLI or configuration changes.

**V11.7** — Interactive suite selection, exact suite IDs, saved configuration restoration and synchronized recovery interfaces. Fresh live learned fusion learns from matured live forecasts rather than historical held-out predictions.

**V11.6** — Online ensembles accept different verified expert training snapshots and select the newest verified startup history.

**V11.5** — Individual offline fine-tuning refreshes data inside the model revision experiment. Update metadata and source provenance stay with the revision; no auxiliary offline update experiment is created. Suite-wide refresh behavior is unchanged.

**V11.4** — Interactive offline model selection when `--resume` is invoked without `--model-id`. Explicit model-ID selection remains supported.

V11.3 expands the Framework Execution Roadmap to document offline continuation, ensemble strategies, fusion methods, online learning scopes, Deep RL architectures, interactive session recovery and gap-aware trading recovery. README-only update; no framework code or CLI changes.

V11.2 replaces per-observation Keras predict calls in individual and ensemble live forecasting (including learned fusion) with direct inference using the existing GPU placement and input-container compatibility helpers. Offline batch prediction is unchanged. Runtime Metal validation pending.

V11.1 adds interactive selection of committed sessions for all three live recovery commands; explicit IDs and checkpoint formats are unchanged.

V11.0 adds gap-aware online trading recovery and execution-duration overrides. Gap reconciliation is endpoint-only, not a reconstruction of intragap trades or drawdown. Runtime validation pending.

V10.9 renames live session recovery flags to `--live-recover`, `--live-online-recover` and `--live-rl-recover`. Offline training continuation, checkpoint formats and recovery behavior are unchanged. The former live recovery flag names are retired.

V10.8 organizes the graphical Command Builder and Terminal Command Center in research execution order, starting with the initial dataset downloader. No learning or CLI semantics change.

V10.7 synchronizes interactive Deep RL profile selection, the command builder and command reference, and documents optional offline Deep RL analytics and display-only spot quotes. Offline classical RL visualization remains unchanged.

V10.6 renames the two offline trading CLI operations to `--offline-trading-policy` and `--offline-deep-trading-policy`. The former flag names are retired; online flags, experiment IDs and trading algorithms are unchanged.

V10.5 adds optional analytics dashboards to online forecasting and online trading, and consistent dashboard prompts on ensemble recovery.

V10.4 adds shared numbered selection of completed offline forecasting models across all four individual live modes when `--model-id` is omitted. Explicit IDs and recovery retain their existing behavior.

V10.3 standardizes all seven live forecasting modes on in-place recovery: the selected experiment ID, name and directory are retained. Fresh sessions still allocate new IDs using existing prefixes. Stop the original process before recovery. Existing segments are not merged or renamed. CSV logs append; status and summary files reflect the latest invocation. Runtime validation is pending.

V10.2 adds single-input container compatibility for direct Keras inference and online training, including saved Functional models. Runtime validation of this fix is pending.

V10.1 is a documentation and command-reference synchronization release for V10.0: five configurable offline/online Double DQN architectures, causal temporal evaluation and updated environment profiles. Stage 1 passed 134 regression tests and Stage 2 passed 12 targeted tests; final full regression, online temporal learning/recovery and non-Mac platform validation remain pending.

**V12.0** — Optional causal forecasting context via YAML `lookback` (default 1). Existing attention architectures retain legacy feature tokens at 1 and use chronological observation tokens above 1. `attention_residual_temporal` uses the v1.2 topology with a trainable residual projection for temporal inputs. Example: the former `configs/run17.yaml` (60 observations; now set `lookback: 60` in a retained profile). Forecast horizon remains independent. Validation/test context may use earlier observations; labels remain within their partitions. No new CLI flags. Window arrays and attention memory grow with lookback; begin with short histories. Existing live developing-candle semantics are unchanged.

**V12.1** — Command Builder supports `New...` and **Build config** for fresh training and dataset preparation. YAML profiles inherit the selected template and save exposed configuration settings, including forecasting lookback. Existing profiles require overwrite confirmation. Operation-specific arguments remain in the command; no new CLI flags.

**V12.2 development candidate** — See the candidate status and configuration reference at the top of this document. Not a stable release.


### V12.2 configuration consistency

Ordinary parameters resolve CLI > YAML > built-in default. User decisions resolve CLI > YAML > interactive selection; missing required decisions in noninteractive execution are errors. Recovery uses saved decisions and state. Optional decision entries are commented in the forecasting profiles. Deep RL network hyperparameters remain in `configs/deep_rl/`. No new CLI flags.

User decisions: `model_id`, `ensemble_models`, `ensemble_strategy`, `ensemble_method`, `online_scope` (learned online ensembles only), `rl_config`, `deep_input_mode` (`market`, `forecast`, `hybrid`), `rl_trade_minutes`. Only relevant choices are requested.

Ordinary YAML settings: `horizon`, `fusion_loss` (mse), `analytics_dashboard` (false), `live_price_provider` (Coinbase), `live_poll_seconds` (5), `candle_grace_seconds` (5), `trading_feature_warmup` (300 minutes), `trading_train_fraction` (0.8), `rl_gamma` (0.95, tabular Q-learning; forecast bandit remains zero), `rl_state_threshold` (0.001), `fusion_epochs` (100), `fusion_batch_size` (32), `fusion_patience` (10). The last three configure the existing historical fusion fitting helper, not fresh live fusion initialization. YAML-only settings are preserved when building a profile from a template.

The command builder uses existing flags and the selected YAML. Set YAML-only values in the profile itself. Existing interactive command examples assume a terminal; automated execution must supply the applicable decisions.
