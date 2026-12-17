# DifDyn

DifDyn is a local-first research framework for training physics-constrained dynamics world models from differentiable simulation. It generates trajectories automatically, trains a low-dimensional dynamics model with prediction and physics-residual losses, evaluates long-horizon behavior, and exports portable weights for offline inference, MPC, and reinforcement-learning research.

DifDyn runs locally from source and requires no labeled real-world dataset, cloud account, or hosted service. The project provides a Python API, a training dashboard, and a downstream MPC example.

---

## Table of contents

- [Why DifDyn](#why-difdyn)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Command-line quickstart](#command-line-quickstart)
- [Concepts](#concepts)
- [End-to-end workflow](#end-to-end-workflow)
- [Training workflow](#training-workflow)
- [Mathematical formulation](#mathematical-formulation)
- [Generated files](#generated-files)
- [Using the project](#using-the-project)
- [Integrating a simulator or model](#integrating-a-simulator-or-model)
- [Downstream export and offline inference](#downstream-export-and-offline-inference)
- [Configuration and high-performance environments](#configuration-and-high-performance-environments)
- [Runtime safeguards](#runtime-safeguards)
- [Design scope](#design-scope)
- [Development](#development)
- [License](#license)

---

## Why DifDyn

- **No dataset collection:** trajectories are synthesized by rolling out a differentiable environment with sampled actions.
- **Physics-aware learning:** the objective combines next-state error with a physics-residual constraint computed in raw state/action space.
- **Reproducible evaluation:** single-step error, open-loop rollout error, contact-event timing, and uncertainty calibration are written to a deterministic Markdown report.
- **Portable downstream artifacts:** weights are stored in `safetensors`; a JSON manifest carries model topology, dimensions, config version, normalizer statistics, weight hash, and evaluation binding.
- **Memory-conscious defaults:** the `local_16g.yaml` preset streams trajectory chunks from disk and uses gradient checkpointing by default.
- **Config-driven:** batch size, chunk size, model size, workers, presets, and runtime switches live in YAML and can be overridden through environment variables or explicit overrides.

Typical research uses include dynamics learning for control, offline model rollout, MPC experiments, uncertainty studies, and differentiable simulation backends behind a stable interface.

---

## Prerequisites

| Requirement | Version / note |
| --- | --- |
| Python | `>=3.13` |
| `uv` | Recommended dependency and environment manager |
| RAM | `local_16g.yaml` targets a 16 GB machine; larger presets need more |
| OS | Unix-like system with `resource` support for RSS logging |
| GPU | Optional |
| External data | None; trajectories are generated locally |

Runtime dependencies are declared in `pyproject.toml`:

- `torch>=2.15.0`
- `numpy>=2.5.5`
- `pyarrow>=26.0.1`
- `pyyaml>=6.0.5`
- `safetensors>=0.8.0`
- `streamlit>=1.68.0`

Development dependency:

- `pytest>=9.2.0`

---

## Installation

```bash
git clone <your-repository-url>
cd difdyn
uv sync
```

Verify the environment:

```bash
uv run pytest -q
```

DifDyn is used as a source project. The entry points are the Python API, the dashboard script, and the MPC demo command.

---

## Command-line quickstart

### Run the MPC demo

```bash
uv run python examples/mpc_demo.py
```

When no export is present at the default path, the script creates a temporary local export so the downstream flow can be exercised end to end. To use a saved export:

```bash
uv run python examples/mpc_demo.py --export-dir runs/demo/export
```

Customize the planning problem with command-line options:

```bash
uv run python examples/mpc_demo.py \
  --export-dir runs/demo/export \
  --steps 5 \
  --horizon 8 \
  --samples 128
```

### Open the training dashboard

```bash
uv run streamlit run dashboard/app.py
```

The dashboard discovers any run directory under `runs/` that contains `history.json`.

### Run the end-to-end acceptance suite

```bash
uv run pytest tests/test_end_to_end.py -q
```

### Run all checks

```bash
uv run pytest -q
```

---

## Concepts

| Concept | Meaning in DifDyn |
| --- | --- |
| `SimEnv` | Interface for reset, one-step rollout, differentiable step, and validation |
| Trajectory chunk | Bounded batch of transitions stored as one Parquet file |
| Normalizer | Fixed train-set mean/variance for states and actions |
| Dynamics model | Maps `(state, action)` to `(next_state, uncertainty)` |
| Physics residual | Reference acceleration from the environment, compared with implied acceleration |
| Open-loop rollout | Autoregressive model prediction fed with its own previous state |
| Run | One directory under `runs/` containing all artifacts of an experiment |
| Export | Portable pair of `model.safetensors` and `model_config.json` |

The default scene `pendulum_arm.xml` declares `state_dim=6`, `action_dim=2`, `dt=0.02`, and action bounds `[-1, 1]`. The state vector follows a `[position, velocity]` layout.

---

## End-to-end workflow

```mermaid
flowchart LR
    A[Differentiable SimEnv] --> B[RolloutGenerator]
    B --> C[Parquet chunks<br/>datasets/]
    C --> D[Split + Normalizer]
    D --> E[StreamingLoader]
    E --> F[Trainer]
    F --> G[Evaluator]
    G --> H[RunArtifacts.finalize]
    H --> I[runs/run_id/<br/>logs, report, export, run.json]
    I --> J[Offline loader]
    J --> K[MPC demo / RL / custom rollout]
```

The flow has four stages:

1. **Synthesize:** sample actions and step the simulator, writing fixed-size transition chunks.
2. **Learn:** stream chunks, normalize batches, and optimize prediction plus physics objectives.
3. **Evaluate:** compute metrics on held-out trajectories and write a reproducible report.
4. **Reuse:** export weights and metadata, then load them without the trainer.

---

## Training workflow

```mermaid
flowchart TD
    A[Streaming batch] --> B[Normalize state and action]
    B --> C[Model forward<br/>next_state, uncertainty]
    C --> D[Prediction MSE<br/>in normalized space]
    C --> E[Inverse-transform state/action/next_state]
    E --> F[Physics residual<br/>in raw space]
    C --> G[Uncertainty NLL]
    D --> H[CombinedLoss]
    F --> H
    G --> H
    H --> I{Loss finite?}
    I -- No --> J[UnstableGradientError]
    I -- Yes --> K[Backward]
    K --> L{Gradients finite?}
    L -- No --> J
    L -- Yes --> M[Clip by norm when grad_clip > 0]
    M --> N[AdamW step]
    N --> O[Scheduler step + history]
    O --> P[Next batch]
    K -. OOM .-> Q[OutOfMemoryGuidanceError<br/>with config advice]
```

OOM guidance suggests lowering `trainer.batch_size`, enabling `trainer.gradient_checkpointing`, keeping parallel paths off, and reducing `rollout.write_chunk_size`. Numerical trajectory explosion produces a `RuntimeWarning`, truncates the trajectory, and keeps the valid prefix.

---

## Mathematical formulation

### 1. State and action normalization

Training uses statistics fitted once on the training split:

$$
\mu_s, \sigma_s^2 = \mathrm{mean/var}(s), \qquad
\mu_a, \sigma_a^2 = \mathrm{mean/var}(a)
$$

$$
\tilde{s} = \frac{s - \mu_s}{\sqrt{\sigma_s^2 + \epsilon}}, \qquad
\tilde{a} = \frac{a - \mu_a}{\sqrt{\sigma_a^2 + \epsilon}}
$$

The model consumes normalized states and actions. The same statistics are exported with the weights.

### 2. One-step dynamics

For the Neural ODE backbone with `integration_steps=K`:

$$
h_0 = \mathrm{trunk}_\theta([\tilde{s}_t, \tilde{a}_t])
$$

$$
\tilde{s}^{(0)} = \tilde{s}_t, \qquad
\tilde{s}^{(i+1)} = \tilde{s}^{(i)} + \frac{\Delta t}{K} f_\theta(\tilde{s}^{(i)}, \tilde{a}_t)
$$

$$
\hat{\tilde{s}}_{t+1} = \tilde{s}^{(K)}
$$

For the Transformer backbone, a query token attends to the state-action token and produces a single-step delta:

$$
\hat{\tilde{s}}_{t+1} = \tilde{s}_t + \Delta t \, f_\theta(\mathrm{Transformer}_\theta(\tilde{s}_t, \tilde{a}_t))
$$

### 3. Returning to raw units

$$
\hat{s}_{t+1} = \hat{\tilde{s}}_{t+1}\sqrt{\sigma_s^2 + \epsilon} + \mu_s
$$

The offline loader performs the inverse transform automatically and returns `next_state` in raw state units.

### 4. Uncertainty

The model predicts a positive standard deviation in normalized target space:

$$
\tilde{\sigma} = \mathrm{softplus}(g_\theta(h)) + 10^{-4}
$$

The loader converts it to raw-state units by scaling with the state standard deviation:

$$
\sigma = \tilde{\sigma}\sqrt{\sigma_s^2 + \epsilon}
$$

When `model.use_uncertainty` is off, the model returns ones in normalized space.

### 5. Combined loss

$$
\mathcal{L}
= w_{\mathrm{mse}} \mathcal{L}_{\mathrm{mse}}
+ w_{\mathrm{phys}} \mathcal{L}_{\mathrm{phys}}
+ w_{\mathrm{unc}} \mathcal{L}_{\mathrm{NLL}}
$$

Prediction error:

$$
\mathcal{L}_{\mathrm{mse}}
= \mathrm{MSE}(\hat{\tilde{s}}_{t+1}, \tilde{s}_{t+1})
$$

Physics residual is computed after inverse-transforming predicted and target states back to raw units:

$$
a_{\mathrm{implied}} =
\frac{\hat{s}_{t+1} - s_t}{\Delta t}
$$

or, for state layouts where velocity is the second half,

$$
a_{\mathrm{implied}} =
\frac{\hat{v}_{t+1} - v_t}{\Delta t}
$$

$$
\mathcal{L}_{\mathrm{phys}} =
\mathrm{MSE}(a_{\mathrm{implied}}, a_{\mathrm{env}})
$$

Uncertainty negative log-likelihood:

$$
\mathcal{L}_{\mathrm{NLL}}
= \frac{1}{N}\sum_i
\left[
\frac{(e_i)^2}{2\tilde{\sigma}_i^2}
+ \log \tilde{\sigma}_i
\right]
$$

$$
e_i = \hat{\tilde{s}}_i - \tilde{s}_i
$$

### 6. Optimization and stability

Gradients are clipped by norm when `trainer.grad_clip > 0`:

$$
g \leftarrow g \cdot \min\left(1, \frac{\tau}{\|g\|_2}\right)
$$

Then AdamW updates parameters with the configured learning rate and a cosine annealing schedule. Non-finite losses or gradients raise `UnstableGradientError` with guidance to lower `loss.physics_residual_weight` or enable gradient clipping.

### 7. Evaluation

- **Single-step MSE:** mean squared error on transformed validation batches.
- **Open-loop error:** autoregressive prediction compared against simulator rollouts at each step.
- **Contact event error:** first divergence of a contact indicator derived from the last state dimension.
- **Uncertainty calibration:** binned gap between squared error and predicted variance.

All metrics are written to a Markdown report with a content-derived Report ID.

---

## Generated files

### Dataset chunks

```text
datasets/<dataset_name>/chunk_000000.parquet
datasets/<dataset_name>/chunk_000001.parquet
...
```

Each chunk contains `timestep`, `state`, `action`, and `physics_residual`.

### Run directory

```text
runs/<run_id>/
├── history.json
├── predictions.json
├── report.md
├── curves/
│   └── open_loop.svg
├── export/
│   ├── model.safetensors
│   └── model_config.json
└── run.json
```

| File | Purpose |
| --- | --- |
| `history.json` | Per-epoch loss, learning rate, and resource usage |
| `predictions.json` | Prediction samples used by the dashboard |
| `report.md` | Metrics and binding metadata |
| `curves/*.svg` | Error curves referenced by the report |
| `model.safetensors` | Portable model weights |
| `model_config.json` | Export manifest |
| `run.json` | Run-level index with config, weight, and report versions |

### Export manifest

`model_config.json` contains:

- `format_version`
- `generated_at`
- `model`: backend, class, state/action dimensions, hidden size, layers, timestep, uncertainty flag, integration steps
- `config_summary`: sim, model, trainer, loss, and export sections
- `config_version`: short SHA-256 of the serialized config
- `normalizer`: enabled flag, epsilon, and fitted statistics
- `weights`: filename and full SHA-256
- `evaluation`: report path, Report ID, and report SHA-256
- `metadata`: run- or user-supplied metadata

### Run index

`run.json` binds the run together. It records the scene, model backend, config version, weight version, full weight hash, Report ID, and relative paths for logs, report, curves, weights, and model manifest.

---

## Using the project

### Configuration

Configuration layers are applied in this order:

```text
base.yaml < preset.yaml < DIFDYN_* environment variables < explicit overrides
```

Environment variables use double underscores:

```bash
export DIFDYN_TRAINER__BATCH_SIZE=64
export DIFDYN_MODEL__HIDDEN_DIM=256
```

Library workflows can pass `environ={}` to keep configuration independent of ambient environment variables.

### Training pipeline

1. Generate trajectories with `RolloutGenerator` and write them through `TrajectoryWriter`.
2. Split trajectories into train and validation chunks.
3. Fit `Normalizer` on train chunks.
4. Stream batches through `StreamingLoader`.
5. Build a backbone with `build_model`.
6. Train with `Trainer` and `CombinedLoss`.
7. Evaluate with `evaluator.metrics`.
8. Finalize the run with `RunArtifacts.finalize`.

### Evaluation and artifacts

`RunArtifacts.finalize` writes logs, exports weights, generates the bound report, and writes `run.json`. The report and export manifest share the same Report ID, config version, and weight version.

### Offline inference

`inference.load_model` accepts an export directory or a `model_config.json` path. It returns a callable wrapper that accepts `state` and `action` and returns `next_state` and `uncertainty`.

Inputs may be PyTorch tensors, NumPy arrays, or Python lists with shape `(state_dim,)` or `(batch, state_dim)`. Outputs are raw-space tensors with matching batch shape.

The loader needs the exported weights and manifest, plus the DifDyn package. It does not need the trainer, dataset, or simulator.

### MPC demo

```bash
uv run python examples/mpc_demo.py --export-dir runs/demo/export
```

The demo samples action sequences, scores rollouts with state error plus uncertainty penalty, emits the best first action, and steps the environment to form the next planning state.

---

## Integrating a simulator or model

### Simulator

A custom environment implements the `SimEnv` contract:

| Method | Responsibility |
| --- | --- |
| `reset()` | Return an initial state |
| `step(state, action)` | Advance one step without requiring gradients |
| `differentiable_step(state, action)` | Return `(next_state, aux)` while preserving autograd |
| `validate()` | Check physical parameters and configuration |

Auxiliary output must provide `physics_residual`, `residual`, or `acceleration`. The state layout follows `[position, velocity]` for velocity-based physics residuals.

Register the scene before loading configuration:

- `register_scene` declares state and action dimensions.
- `register_action_space` declares per-dimension action bounds.

Pass the environment instance to `RolloutGenerator`; the trainer, evaluator, and exporter interact only through the shared interface.

### Model backbone

Register a backbone through `register_model` and select it with `model.backend`. A backbone implements the `BaseDynModel` contract:

```text
forward(state, action) -> (next_state, uncertainty)
```

The state and action shapes follow the configured dimensions. `uncertainty` is non-negative and has a matching batch.

---

## Downstream export and offline inference

The export boundary is the pair:

```text
model.safetensors
model_config.json
```

The offline loader:

1. Reads `model_config.json` and checks `format_version`.
2. Verifies the `weights.sha256` checksum.
3. Rebuilds the config from `config_summary`.
4. Restores the normalizer from exported statistics.
5. Builds the registered backbone and loads weights with `strict=True`.
6. Normalizes inputs, predicts, inverse-transforms `next_state`, and rescales uncertainty.

Load an export with the directory path:

```bash
uv run python examples/mpc_demo.py --export-dir runs/demo/export
```

For custom downstream programs, call `inference.load_model` with the exported directory. The returned object is a callable dynamics model.

The export directory can be copied to another machine with the DifDyn package installed.

---

## Configuration and high-performance environments

### Presets

| Field | `local_16g.yaml` | `high_perf.yaml` | Purpose |
| --- | ---: | ---: | --- |
| `sim.num_envs` | 1 | 16 | Configured environment count |
| `rollout.write_chunk_size` | 500 | 2000 | Steps per Parquet chunk |
| `data.num_workers` | 0 | 4 | Streaming loader workers |
| `data.prefetch_factor` | `null` | 2 | Prefetch depth per worker |
| `model.hidden_dim` | 128 | 512 | Backbone width |
| `model.num_layers` | 2 | 4 | Backbone depth |
| `trainer.batch_size` | 32 | 128 | Training batch size |
| `trainer.gradient_checkpointing` | `true` | `false` | Memory/speed tradeoff |

Both presets use serial rollout and on-disk streaming for stable local execution.

### Running with higher capacity

Model size, batch size, worker count, and chunk size are configuration values. Raise them through a preset, environment variables, or explicit overrides without changing training code:

```bash
export DIFDYN_MODEL__HIDDEN_DIM=512
export DIFDYN_MODEL__NUM_LAYERS=4
export DIFDYN_TRAINER__BATCH_SIZE=128
export DIFDYN_TRAINER__GRADIENT_CHECKPOINTING=false
uv run python your_training_entry.py
```

`local_16g.yaml` provides a balanced local setup. When resource limits are reached, DifDyn raises `OutOfMemoryGuidanceError` with concrete configuration guidance.

---

## Runtime safeguards

| Condition | Behavior |
| --- | --- |
| CPU/CUDA/MPS OOM | `OutOfMemoryGuidanceError` with config advice |
| Non-finite loss or gradients | `UnstableGradientError` with physics-weight/clipping advice |
| Numerical explosion in rollout | `RuntimeWarning`, truncate trajectory, keep valid prefix |
| Unknown model backend | `ValueError` with available backends |
| Missing normalizer when normalization is enabled | `ValueError` during export |
| Missing explicit report file | `FileNotFoundError` |

Report generation is deterministic when metrics, binding metadata, curves, config snapshot, and `generated_at` are identical.

---

## Design scope

DifDyn is built around a focused, composable research loop:

- Low-dimensional vector states with explicit position and velocity layout.
- A differentiable environment interface with `reset`, `step`, `differentiable_step`, and `validate`.
- Physics-constrained one-step dynamics learning with Neural ODE and Transformer backbones.
- Chunked trajectory generation and streaming data loading.
- Single-step and open-loop evaluation with reproducible reports.
- Versioned export artifacts that can be loaded independently of training code.
- A unified run directory for logs, reports, weights, and traceability metadata.
- Downstream rollout and MPC examples built on the exported model.

The main extension interfaces are `SimEnv`, `BaseDynModel`, the configuration validator, and the export manifest. New environments and model backbones plug into these interfaces while the trainer, evaluator, and loader keep stable contracts.

---

## Development

```bash
uv sync
uv run pytest -q
uv run pytest tests/test_end_to_end.py -q
uv run streamlit run dashboard/app.py
uv run python examples/mpc_demo.py
```

Key test suites cover configuration, simulation, data pipeline, training, evaluation, export, offline inference, MPC execution, runtime safeguards, end-to-end acceptance, and unified run artifacts.

---

## License

DifDyn is distributed under the Apache License 2.0. See [LICENSE](LICENSE) for full terms.
