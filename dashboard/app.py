"""Streamlit dashboard for DifDyn training runs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

DEFAULT_RUNS_DIR = Path("runs")
LOSS_METRICS = ("loss", "pred_mse", "physics_residual", "uncertainty_nll")
RESOURCE_METRICS = ("max_rss_mib", "cuda_allocated_mib")


def find_runs(root: Path) -> dict[str, Path]:
    if not root.exists():
        return {}
    runs: dict[str, Path] = {}
    for path in sorted(root.iterdir()):
        if path.is_dir() and (path / "history.json").exists():
            runs[path.name] = path
    return runs


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    st.set_page_config(page_title="DifDyn Training Dashboard", layout="wide")
    st.title("DifDyn Training Dashboard")

    runs_dir = st.sidebar.text_input("Runs directory", str(DEFAULT_RUNS_DIR))
    runs = find_runs(Path(runs_dir))
    if not runs:
        st.info(f"No runs with history.json found under {runs_dir}")
        return

    selected = st.sidebar.selectbox("Run", list(runs))
    run_dir = runs[selected]
    history = load_json(run_dir / "history.json")
    history_df = pd.DataFrame(history)

    st.subheader("Loss curves")
    available_metrics = [name for name in LOSS_METRICS if name in history_df.columns]
    selected_metrics = st.multiselect(
        "Metrics", available_metrics, default=available_metrics
    )
    if selected_metrics:
        st.line_chart(history_df.set_index("epoch")[selected_metrics])

    st.subheader("Learning rate")
    if "lr" in history_df.columns:
        st.line_chart(history_df.set_index("epoch")["lr"])

    st.subheader("Resource usage")
    resource_metrics = [name for name in RESOURCE_METRICS if name in history_df.columns]
    if resource_metrics:
        st.line_chart(history_df.set_index("epoch")[resource_metrics])
    else:
        st.caption("No resource metrics were recorded.")

    st.subheader("Prediction vs target")
    prediction_path = run_dir / "predictions.json"
    if prediction_path.exists():
        sample = load_json(prediction_path)
        target = sample.get("target", [])
        predicted = sample.get("pred", [])
        if target and predicted:
            state_dim = len(target[0])
            dimension = st.number_input(
                "State dimension", min_value=0, max_value=state_dim - 1, value=0
            )
            chart_data = pd.DataFrame(
                {
                    "target": [row[dimension] for row in target],
                    "pred": [row[dimension] for row in predicted],
                }
            )
            st.line_chart(chart_data)
        else:
            st.caption("Prediction sample is empty.")
    else:
        st.caption("No predictions.json found in this run.")

    with st.expander("Raw history"):
        st.dataframe(history_df)


if __name__ == "__main__":
    main()
