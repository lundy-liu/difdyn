# DifDyn

DifDyn trains physics-constrained dynamics world models from differentiable simulation. It generates synthetic trajectories, self-supervises with physics residuals, and exports dynamics models for robotics, MPC, and reinforcement learning — without external labeled data.

## Why DifDyn

- **No dataset collection.** Training trajectories are generated automatically by a differentiable simulator, so no real-world recordings or manual labels are needed.
- **Physics-aware learning.** The training objective combines prediction error with physics residual constraints, reducing physically implausible predictions.
- **Useful model outputs.** Exported dynamics weights can be loaded independently for offline inference, MPC, or RL downstream tasks.
- **Reproducible evaluation.** Single-step accuracy, open-loop long-horizon rollout error, contact-event timing, and uncertainty calibration are reported in a consistent format.
- **Config-driven and memory-friendly.** Resource settings live in YAML. The default profile is sized for a 16 GB machine, and trajectories are streamed in chunks instead of being loaded all at once.

## Use cases

- Learning low-dimensional robot dynamics (position, velocity, torque) for control research.
- Providing a dynamics model for model-predictive control (MPC) experiments.
- Supplying a learned dynamics prior for reinforcement learning.
- Studying long-horizon rollout stability and contact-event prediction in differentiable simulation.

## How it works

1. Define a differentiable simulation environment.
2. Generate state trajectories by rolling out the environment with sampled actions.
3. Train a dynamics model with prediction loss plus physics residual constraints.
4. Evaluate the model on single-step and open-loop long-horizon prediction.
5. Export the trained weights for downstream use.

## Testing

Install the environment first, then run the test suite:

```bash
uv run pytest -q
```

## Open source and distribution

DifDyn is open source and runs locally: no account, cloud service, or external labeled dataset is required. The project is distributed under the Apache License 2.0. See [LICENSE](LICENSE) for the full terms.

The open-source core is distributed through GitHub Releases (source archives and changelogs), PyPI (`pip install difdyn`, providing the `difdyn` CLI), container images, and an online documentation site covering installation, configuration, and examples. Releases follow Semantic Versioning.
