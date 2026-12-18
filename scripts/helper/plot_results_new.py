"""
Plot saved comparison results from the runs folder. 

Extracting config info uses the keys below: 

seed = config["seed"]
model_names = config["model"]["backbones"]
model_config = config["model"][model_name]
training_config = config["training"]
evaluation_config = config["evaluation"]
task_config = config["task"]
data_config = config["data"]
loss_config = config["loss"]
environment_config = config["environment"]
ordering_config = config["ordering"]
backward_config = config["backward"]
held_out_variables = data_config["held_out_variables"]
physical_conditions = data_config["physical_conditions"]
temperature = physical_conditions["temperature"]
field = physical_conditions["field"]
coupling = physical_conditions["coupling"]
train_grid_sizes = task_config["train_grid_sizes"]
validation_grid_sizes = task_config["val_grid_sizes"]
test_grid_sizes = task_config["test_grid_sizes"]
training_steps = training_config["steps"]
batch_size = training_config["batch_size"]
learning_rate = training_config["lr"]
evaluation_method = evaluation_config["method"]
checkpoint_selection = evaluation_config["checkpoint_selection"]
approximation_settings = evaluation_config["approximation"]




"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import yaml
import math
import re
import statistics
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"]})
import torch

def main():
    run_folder = Path("runs/2dfno_all-local-large/20261215T042347Z_seed1_2366af23")
    model_name = "fno"  # Change to "fno2d", "ffn", or "conditional_ffn"

    # Import all YAML files from the run folder, plus the JSON files that summarize the results.
    config = yaml.safe_load((run_folder / "config.yaml").read_text())
    comparison = json.loads((run_folder / "comparison.json").read_text())
    contexts = json.loads((run_folder / "contexts.json").read_text())
    summary = json.loads((run_folder / "summary.json").read_text())
    metric_data = [json.loads(line) for line in (run_folder / "metrics.jsonl").read_text().splitlines() if line.strip()]
    source_configs = {p.name: yaml.safe_load(p.read_text()) for p in run_folder.glob("source_*.yaml")}

    # Actual saved conditions, indexed by "3x3", "6x6", etc.
    training_contexts = {f"{L}x{L}": values for L, values in contexts["train"].items()}
    validation_contexts = {f"{L}x{L}": values for L, values in contexts["val"].items()}
    test_contexts = {f"{L}x{L}": values for L, values in contexts["test"].items()}
    training_updates_by_size = {f"{L}x{L}": count for L, count in comparison["updates_by_grid_size"].items()}

    # Training records for the selected model.
    training_records = [r for r in metric_data if r["split"] in (f"{model_name}/paired", f"{model_name}/time_extension")]
    training_loss = [r for r in training_records if r["metric"] == "loss"]
    raw_training_loss = [r for r in training_records if r["metric"] == "raw_tb_loss"]
    step_durations = [r for r in training_records if r["metric"] == "step_seconds"]
    training_size_records = [r for r in training_records if r["metric"] == "grid_size"]
    training_size_by_step = {r["step"]: int(r["value"]) for r in training_size_records}
    training_history = {f"{L}x{L}": [r for r in training_loss if training_size_by_step[r["step"]] == L] for L in train_grid_sizes}

    # Validation curves: one entry per evaluation checkpoint.
    validation_history = comparison["history"][model_name]
    validation_steps = [entry["steps"] for entry in validation_history]
    validation_seconds = [entry["training_seconds"] for entry in validation_history]
    validation_history_by_size = { f"{L}x{L}": [ {"steps": entry["steps"], "training_seconds": entry["training_seconds"], **entry["per_grid_size"][str(L)]} for entry in validation_history]  for L in validation_grid_sizes }

    # Checkpoint performance and selection information.
    equal_steps_performance = comparison["equal_steps"][model_name]
    final_validation = comparison["final"][model_name]
    best_validation = comparison["best_validation"][model_name]
    selected_checkpoint = comparison["selected_checkpoints"][model_name]
    best_validation_step = selected_checkpoint["step"]
    test_performance = comparison["test"][model_name]

    final_validation_by_size = {f"{L}x{L}": values for L, values in final_validation["per_grid_size"].items()}
    best_validation_by_size = {f"{L}x{L}": values for L, values in best_validation["per_grid_size"].items()}
    test_performance_by_size = {f"{L}x{L}": values for L, values in test_performance["per_grid_size"].items()}

    # Sampling speed and model size.
    sampling_benchmark_split = comparison["sampling_benchmark_split"]
    sampling_performance = {f"{L}x{L}": values for L, values in comparison["sampling_benchmark"][model_name].items()}
    parameter_count = summary[f"{model_name}_parameters"]

    # Saved samples: all models, then convenient views for the selected model.
    sample_payloads = {p.stem: torch.load(p, map_location="cpu", weights_only=True) for p in (run_folder / "samples").glob("*.pt")}
    sample_data = {key.removeprefix(f"{model_name}_"): value for key, value in sample_payloads.items() if key.startswith(f"{model_name}_")}
    samples = {size: payload["samples"] for size, payload in sample_data.items()}
    sample_conditions = {size: payload["conditions"] for size, payload in sample_data.items()}
    sample_checkpoints = {size: payload["checkpoint"] for size, payload in sample_data.items()}

    fig, ax = plt.subplots(figsize=(9, 5))

    for size, records in training_history.items():
        ax.plot(
            [r["step"] for r in records],
            [r["value"] for r in records],
            label=size,
            linewidth=0.8,
            alpha=0.7,
        )

    ax.set(
        xlabel="Optimizer updates",
        ylabel="Normalized trajectory-balance loss",
        title=f"{model_name} training loss | T={temperature:g}, h={field:g}, J={coupling:g}",
    )
    ax.legend(title="Training lattice")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
