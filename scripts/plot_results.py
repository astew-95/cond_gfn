"""Plot saved comparison results; no cond_gfn imports are required."""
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


def compact_parameter(name, values):
    """Helps with printing the parameter values in the plot's subtitle"""
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    values = np.asarray(values).ravel()

    if values.size == 1 or np.allclose(values, values[0]):
        return f"{name}={values[0]:.3g}"

    return f"{name} range=[{values.min():.3g}, {values.max():.3g}]"


def open_images(paths):
    """Use the system image viewer; keep PNGs available on headless machines."""
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("No graphical desktop detected. Open the saved PNG files manually.")
        return
    for path in paths:
        try:
            if sys.platform == "win32":
                os.startfile(str(path))
            else:
                command = "open" if sys.platform == "darwin" else "xdg-open"
                if shutil.which(command) is None:
                    print(f"No image opener found. Open manually: {path}")
                    return
                subprocess.Popen([command, str(path)], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
        except OSError as error:
            print(f"Could not open {path}: {error}")


def plot_results(run_directories, output_directory, open_plots=False):
    """Plot all saved numeric metrics for every available backbone."""

    results = [json.loads((Path(folder) / "comparison.json").read_text()) for folder in run_directories]
    if not results:
        raise ValueError("No completed runs found to plot.")

    output = Path(output_directory).resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths = []

    # Get titles from the yaml data

    run_labels = []
    for folder in run_directories:
        config_path = Path(folder) / "config.yaml"
        if not config_path.exists():
            run_labels.append(Path(folder).name)
            continue

        config = yaml.safe_load(config_path.read_text())
        sites = config["task"]["num_sites"]
        side = math.isqrt(sites)
        geometry = f"{side}x{side}" if side * side == sites else f"{sites}-site"
        training = config["training"]
        method = config["evaluation"]["method"].replace("_", " ")
        label = f"{geometry} Ising \n Steps={training['steps']} | Batch={training['batch_size']} | LR={training['lr']} | Evaluation: {method} | Equal time: {training['equal_time']}"
        
        metric_name = "Mean absolute magnetization error" if config["evaluation"]["method"] == "mcmc_observables" else "Total variation distance"
        
        # Show the held out variables. 
        contexts_path = Path(folder) / "contexts.json"
        if contexts_path.exists():
            contexts = json.loads(contexts_path.read_text())
            variables = config.get("data", {}).get("held_out_variables", list(contexts.get("held_out", {})))
            for variable in variables:
                train_values = contexts.get("train", {}).get(variable)
                test_values = contexts.get("held_out", {}).get(variable)
                if train_values is not None and test_values is not None:
                    label += f"\n{variable} — train: {json.dumps(train_values)} | test: {json.dumps(test_values)}"
        run_labels.append(label)

    run_title = "\n".join(dict.fromkeys(run_labels))
    heading, _, subtitle = run_title.partition("\n")
    
    # if "temperature" not in config["data"]:
    #     subtitle = (
    #         f"{compact_parameter('h', fields)} | "
    #         f"{compact_parameter('J', coupling)}"
    #     )
    # axis.set_title(subtitle, fontsize=10)

    # Collect the held-out variables names for the plot title. 
    held_out_variables = set()
    for folder in run_directories:
        contexts_path = Path(folder) / "contexts.json"
        if contexts_path.exists():
            contexts = json.loads(contexts_path.read_text())
            #held_out_variables.update(contexts.get("held_out", {}))
            saved_config = yaml.safe_load((Path(folder) / "config.yaml").read_text())
            held_out_variables.update(saved_config.get("data", {}).get("held_out_variables", contexts.get("held_out", {})))

    held_out_label = ", ".join(name.replace("_", " ") for name in sorted(held_out_variables))

    # Backbones come from saved results, with no architecture assumptions.
    names = sorted({name for result in results for section in ("history", "equal_steps", "final") for name in result.get(section, {})})
    if not names:
        raise ValueError("No backbone results found.")

    palette = plt.get_cmap("tab20")
    colors = {name: palette(index % palette.N) for index, name in enumerate(names)}

    def is_numeric(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    # Include both learning curves and checkpoint summaries when discovering
    # metrics. Exclude coordinates and nested per-context dictionaries.
    entries = []
    for result in results:
        for history in result.get("history", {}).values():
            entries.extend(history)
        for phase in ("equal_steps", "final"):
            entries.extend(result.get(phase, {}).values())

    excluded = {"steps", "training_seconds", "per_context"}
    metrics = sorted({key for entry in entries for key, value in entry.items() if key not in excluded and is_numeric(value)})
    if not metrics:
        raise ValueError("No finite numeric metrics found.")

    # Labels for the current evaluator; new metric names get readable labels.
    labels = {"metric": metric_name, "kl_pi_q": "KL divergence (target || model)", "log_z_abs_error": "Absolute log Z error"}
    def save(figure, filename):
        path = output / filename
        figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.25)
        plt.close(figure)
        paths.append(path)
        print(f"Saved plot: {path}")

    for metric_index, metric in enumerate(metrics):
        metric_label = labels.get(metric, metric.replace("_", " ").capitalize())
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", metric_label.lower()).strip("._")
        # An index prevents filename collisions after sanitizing metric names.
        prefix = safe_name or "metric"

        for x_key, x_label, suffix in [("steps", "Optimizer updates", "vs_steps"), ("training_seconds", "Measured training seconds", "vs_time")]:
            figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
            plotted = False

            for run_index, result in enumerate(results):
                seed = result.get("seed", "unknown")
                for name, history in result.get("history", {}).items():
                    points = [(entry[x_key], entry[metric]) for entry in history if is_numeric(entry.get(x_key)) and is_numeric(entry.get(metric))]
                    if not points:
                        continue
                    x_values, y_values = zip(*points)
                    axis.plot(x_values, y_values, color=colors[name], alpha=0.75, marker=".", label=f"{name}, seed {seed}, run {run_index + 1}")
                    plotted = True

            if plotted:
                axis.set_xlabel(x_label.title(), fontsize=15)
                axis.set_ylabel(metric_label.title().replace("Kl", "KL").replace("X","x"), fontsize=15)
                axis.grid(alpha=0.21)
                axis.legend(fontsize="small")
                figure.suptitle(f"{metric_label} for {heading}".title().replace("Kl", "KL").replace("X","x"), fontsize=18) # (held-out: {held_out_label})
                if "temperature" in config["data"]:
                    axis.set_title(f"{subtitle}\n".title().replace("Kl", "KL").replace("X","x"), fontsize=7, color="grey")
                save(figure, f"{prefix}_{suffix}.png")
            else:
                plt.close(figure)

        figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)

        for axis, phase, title in zip(axes, ("equal_steps", "final"), ("Equal-step checkpoint", "Final checkpoint")):
            available_names = []

            for name in names:
                values = [result.get(phase, {}).get(name, {}).get(metric) for result in results]
                values = [value for value in values if is_numeric(value)]
                if not values:
                    continue

                index = len(available_names)
                available_names.append(name)
                deviation = statistics.stdev(values) if len(values) > 1 else 0

                axis.bar(index, statistics.mean(values), yerr=deviation, capsize=5, color=colors[name], alpha=0.65)
                offsets = [0 if len(values) == 1 else 0.3 * (sample / (len(values) - 1) - 0.5) for sample in range(len(values))]
                axis.scatter([index + offset for offset in offsets], values, color="black", s=16, zorder=3)

            axis.set_xticks(range(len(available_names)), available_names, rotation=15)
            axis.set_title(title)
            axis.grid(axis="y", alpha=0.25)

            if not available_names:
                axis.text(0.5, 0.5, "No saved values", ha="center", va="center", transform=axis.transAxes)

        axes[0].set_ylabel(f"{metric_label} (mean ± sample SD)")
        save(figure, f"{prefix}_checkpoint_comparison.png")


    # Read training loss separately from evaluation metrics.
    loss_runs = []
    for run_index, folder in enumerate(run_directories):
        log_path = Path(folder) / "metrics.jsonl"
        if not log_path.exists():
            continue

        losses = {}
        with log_path.open() as log:
            for line in log:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("metric") != "loss" or not is_numeric(record.get("value")):
                    continue

                name, separator, phase = record.get("split", "").rpartition("/")
                if not separator or phase not in ("paired", "time_extension"):
                    continue
                losses.setdefault(name, []).append(record)

        if losses:
            loss_runs.append((run_index, results[run_index].get("seed", "unknown"), losses))

    for x_key, x_label, filename in [("step", "Optimizer updates", "training_loss_vs_steps.png"), ("elapsed_seconds", "Measured training seconds", "training_loss_vs_time.png")]:
        figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
        plotted = False

        for run_index, seed, losses in loss_runs:
            for name, records in losses.items():
                points = sorted([(record[x_key], record["value"]) for record in records if is_numeric(record.get(x_key))], key=lambda point: point[0])
                if not points:
                    continue

                x_values, y_values = zip(*points)
                axis.plot(x_values, y_values, color=colors.get(name), alpha=0.75, marker=".", label=f"{name}, seed {seed}, run {run_index + 1}")
                plotted = True

        if plotted:
            # Header and subtitle with run metrics
            figure.suptitle(f"Training Loss, {heading}", fontsize=20)
            axis.set(xlabel=x_label, ylabel="Training loss")
            axis.set_title(f"{subtitle}", fontsize=8, color="grey")
            axis.grid(alpha=0.25)
            axis.legend(fontsize="small")
            save(figure, filename)
        else:
            plt.close(figure)

    if open_plots:
        open_images(paths)

    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--run-dirs", type=Path, nargs="+", help="Select specific seed-run folders")
    parser.add_argument("--output", type=Path, help="Project-relative PNG output folder")
    parser.add_argument("--open", action="store_true", help="Open PNGs in the system image viewer")
    args = parser.parse_args()
    root = args.project_root.resolve()
    runs = root / args.runs_dir
    folders = ([root / folder for folder in args.run_dirs] if args.run_dirs else sorted(path.parent for path in runs.glob("*/comparison.json")))
    output = (root / args.output if args.output else root / "results" / runs.name).resolve()
    if not output.is_relative_to(root):
        parser.error("PNG output must stay inside the project.")
    try:
        plot_results(folders, output, args.open)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
