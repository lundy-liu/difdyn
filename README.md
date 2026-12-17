# DifDyn

DifDyn trains physics-constrained dynamics models from differentiable simulation and exports them for downstream use. It learns `(state, action) -> (next_state, uncertainty)` without labeled real-world data.

## What it does

- Generates synthetic trajectories from a differentiable environment.
- Trains Neural ODE or Transformer dynamics with prediction and physics-residual losses.
- Evaluates single-step accuracy, open-loop rollout error, contact events, and uncertainty calibration.
- Writes reproducible Markdown reports bound to config and weight versions.
- Exports `safetensors` weights plus a JSON manifest.
- Loads exported models without the trainer, dataset, or simulator.
- Includes an MPC demo and a Streamlit dashboard.

## Requirements

- Python `>=3.13`
- `uv`
- Unix-like OS
- `local_16g.yaml` targets a 16 GB machine
- Dependencies are managed in `pyproject.toml`

## Install

```bash
git clone <your-repository-url>
cd difdyn
uv sync
```

Verify installation:

```bash
uv run pytest -q
```

## Use

Run the full end-to-end flow:

```bash
uv run pytest tests/test_end_to_end.py -q
```

Run the MPC demo with a temporary export:

```bash
uv run python examples/mpc_demo.py
```

Run the MPC demo with a saved export:

```bash
uv run python examples/mpc_demo.py \
  --export-dir runs/demo/export \
  --steps 5 \
  --horizon 8 \
  --samples 128
```

Open the training dashboard:

```bash
uv run streamlit run dashboard/app.py
```

Configure larger runs through presets or environment variables:

```bash
export DIFDYN_MODEL__HIDDEN_DIM=512
export DIFDYN_MODEL__NUM_LAYERS=4
export DIFDYN_TRAINER__BATCH_SIZE=128
export DIFDYN_TRAINER__GRADIENT_CHECKPOINTING=false
```

Use `config/local_16g.yaml` for a 16 GB setup and `config/high_perf.yaml` for larger models and batches.

## Pipeline

```text
SimEnv -> RolloutGenerator -> Parquet chunks -> Split + Normalizer
       -> StreamingLoader -> Trainer -> Evaluator -> RunArtifacts
       -> exported model -> offline inference / MPC
```

The library API exposes each stage. Training and artifact writing are driven through `Trainer` and `RunArtifacts.finalize`.

## Outputs

Generated trajectories:

```text
datasets/<dataset_name>/chunk_000000.parquet
datasets/<dataset_name>/chunk_000001.parquet
...
```

One run:

```text
runs/<run_id>/
├── history.json
├── predictions.json
├── report.md
├── curves/
├── export/
│   ├── model.safetensors
│   └── model_config.json
└── run.json
```

`run.json` records config version, weight version, Report ID, and artifact paths.

## Integration

Implement `SimEnv` with `reset`, `step`, `differentiable_step`, and `validate`. Register scene dimensions and action bounds before loading configuration. Auxiliary output from `differentiable_step` must provide `physics_residual`, `residual`, or `acceleration`.

Register custom backbones through the model factory. The required model interface is `(state, action) -> (next_state, uncertainty)`.

## Downstream export

The export is:

```text
model.safetensors
model_config.json
```

The manifest includes model type, dimensions, config summary and version, normalizer statistics, weight hash, and evaluation binding. `inference.load_model` reads an export directory and returns a callable dynamics model with raw-space `next_state` and rescaled `uncertainty`.

## License

Apache License 2.0. See [LICENSE](LICENSE).
