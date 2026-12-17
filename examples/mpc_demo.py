"""Minimal MPC demo using an exported DifDyn dynamics model."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.config_loader import load_config
from export.model_exporter import CONFIG_FILENAME, export_model
from inference.loader import OfflineDynamicsModel, load_model
from models.factory import build_model
from sim.actions import ActionSampler
from sim.toy_env import ToyEnv


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export-dir",
        default="runs/demo/export",
        help="Directory containing model.safetensors and model_config.json",
    )
    parser.add_argument("--steps", type=int, default=3, help="Control steps to emit")
    parser.add_argument("--horizon", type=int, default=5, help="MPC rollout horizon")
    parser.add_argument(
        "--samples", type=int, default=64, help="Random action sequences per step"
    )
    parser.add_argument(
        "--risk-weight",
        type=float,
        default=0.01,
        help="Weight applied to predicted uncertainty in the rollout cost",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    return parser.parse_args(argv)


def _action_sampler(config: object, action_dim: int, device: torch.device) -> ActionSampler:
    try:
        return ActionSampler.from_config(config, device=device)
    except ValueError:
        return ActionSampler(
            "random_uniform",
            [-1.0] * action_dim,
            [1.0] * action_dim,
            device=device,
        )


def rollout_cost(
    dynamics: OfflineDynamicsModel,
    states: Tensor,
    actions: Tensor,
    goal: Tensor,
    risk_weight: float,
) -> Tensor:
    """State-error plus uncertainty cost for each candidate action sequence."""
    costs = torch.zeros(states.shape[0], device=states.device, dtype=states.dtype)
    current = states
    for step in range(actions.shape[1]):
        current, uncertainty = dynamics(current, actions[:, step])
        costs = costs + (current - goal).pow(2).sum(dim=-1)
        costs = costs + risk_weight * uncertainty.pow(2).sum(dim=-1)
    return costs


def mpc_step(
    dynamics: OfflineDynamicsModel,
    sampler: ActionSampler,
    state: Tensor,
    goal: Tensor,
    *,
    horizon: int,
    samples: int,
    risk_weight: float,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, float]:
    """Return the first action of the lowest-cost sampled sequence."""
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if samples < 1:
        raise ValueError(f"samples must be >= 1, got {samples}")

    actions = sampler.sample((samples, horizon), generator=generator)
    trial_states = state.unsqueeze(0).expand(samples, -1)
    costs = rollout_cost(dynamics, trial_states, actions, goal, risk_weight)
    best = int(torch.argmin(costs).item())
    return actions[best, 0].clone(), float(costs[best].item())


def run_mpc(
    dynamics: OfflineDynamicsModel,
    *,
    steps: int = 3,
    horizon: int = 5,
    samples: int = 64,
    risk_weight: float = 0.01,
    seed: int = 7,
) -> Tensor:
    """Run a short closed-loop demo and print each emitted action."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    device = dynamics.device
    generator = torch.Generator(device=device).manual_seed(seed)
    sampler = _action_sampler(dynamics.config, dynamics.action_dim, device)

    plant = ToyEnv(dynamics.config, device=device)
    state = plant.reset()
    perturbation = torch.tensor([0.4, -0.3], device=device, dtype=torch.float32)
    active = min(perturbation.numel(), dynamics.state_dim // 2)
    state[:active] = perturbation[:active]
    goal = torch.zeros_like(state)

    for step in range(steps):
        action, cost = mpc_step(
            dynamics,
            sampler,
            state,
            goal,
            horizon=horizon,
            samples=samples,
            risk_weight=risk_weight,
            generator=generator,
        )
        state = plant.step(state, action)
        values = ", ".join(f"{float(value):+.4f}" for value in action)
        print(f"step {step + 1}: action=[{values}] cost={cost:.6f}")
    return state


def _create_demo_export(directory: Path) -> None:
    config = load_config("base", overrides={"data.normalize": False}, environ={})
    model = build_model(config)
    export_model(
        directory,
        model,
        config,
        generated_at="2026-01-01T00:00:00+00:00",
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)

    export_dir = Path(args.export_dir).expanduser()
    if export_dir.exists():
        if not (export_dir / CONFIG_FILENAME).is_file():
            raise FileNotFoundError(
                f"Export manifest does not exist: {export_dir / CONFIG_FILENAME}"
            )
        dynamics = load_model(export_dir)
        run_mpc(
            dynamics,
            steps=args.steps,
            horizon=args.horizon,
            samples=args.samples,
            risk_weight=args.risk_weight,
            seed=args.seed,
        )
        return

    print(f"No export found at {export_dir}; using a temporary demo export.")
    with tempfile.TemporaryDirectory(prefix="difdyn-mpc-") as directory:
        demo_dir = Path(directory) / "export"
        _create_demo_export(demo_dir)
        dynamics = load_model(demo_dir)
        run_mpc(
            dynamics,
            steps=args.steps,
            horizon=args.horizon,
            samples=args.samples,
            risk_weight=args.risk_weight,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
