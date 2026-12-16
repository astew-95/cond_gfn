"""
CLI entry point; project-relative configuration, assembly, and output paths.

The training behavior is controlled by:

```config.yaml
training:
  independent_per_context: true
```

- **independent_per_context Flag omitted or `false`:** conditional FFN and FNO train, using all training contexts and evaluating on held-out contexts.
- **independent_per_context Flag `true`:** requires `backbones: [ffn]` and creates a separate unconditional model for each test condition. 

"""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import uuid
import torch
import yaml
import shutil
from cond_gfn.setup.build_experiment import build_experiment
from cond_gfn.setup.validate_config import validate_config
from cond_gfn.tracking.collect_metrics import collect_metrics
from cond_gfn.tracking.run_logger import RunLogger
from cond_gfn.training.checkpoints import load_checkpoint
from cond_gfn.training.evaluation import aggregate_summaries, evaluate, verify_ising
from cond_gfn.training.trainer import train
from cond_gfn.data.examples import BatchStream, sample_spin_examples


def merge_config(base, override):
    """Recursively merge an experiment's small overrides into the defaults."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        result[key] = merge_config(result[key], value) if isinstance(value, dict) and key in result else value
    return result

def load_config(path, visited=None):
    path = Path(path).resolve()
    visited = set() if visited is None else visited
    if path in visited:
        raise ValueError("Configuration inheritance contains a cycle.")
    visited.add(path)
    config = yaml.safe_load(path.read_text())
    parent = config.pop("extends", None)
    return merge_config(load_config(path.parent / parent, visited), config) if parent else config


def metadata(project_root, experiment):
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project_root, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=project_root,  capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                pyyaml=yaml.__version__, platform=platform.platform(), device="cpu",
                threads=torch.get_num_threads(), git_revision=revision, git_dirty=dirty,
                timing_definition="CPU reward + forward + backward + clipping + Adam; excludes data preparation, warmup, evaluation and I/O")


def single_context(value, index, count):
    """
    Select one condition while preserving its batch dimension.
    For the traditional GFN comparison.
    """
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return value
        if value.shape[0] != count:
            raise ValueError("Condition tensors must share the context count.")
        return value[index:index + 1].clone()

    if isinstance(value, dict):
        return { key: single_context(item, index, count)for key, item in value.items() }

    if isinstance(value, (tuple, list)):
        return type(value)(  single_context(item, index, count) for item in value )

    return value


def prepare_experiment(config):
    """
    For the traditional GFN comparison. Rebuilding creates fresh model weights, log Z, and optimizer.
    """
    experiment = build_experiment(config)
    index = config.get("baseline_context_index")

    if index is not None:
        count = config["data"]["test_contexts"]
        if not 0 <= index < count:
            raise ValueError("Baseline context index is out of range.")
        context = single_context(experiment["held_out"], index, count)
        experiment["train"] = context
        experiment["held_out"] = context
        experiment["stream"] = BatchStream( config["seed"] + 3,context, config["training"]["batch_size"], sample_examples=sample_spin_examples,)
    return experiment


def main(command=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate", "collect", "verify"])
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--backbones", nargs="+")
    parser.add_argument("--output", default=None, help="Project-relative output folder or collection CSV")
    arguments = sys.argv[1:] if command is None else [command, *sys.argv[1:]]
    args = parser.parse_args(arguments)
    if args.command == "verify":
        verify_ising()
        return
    root = args.project_root.resolve()
    config = load_config(root / args.config)
    if args.steps is not None:
        config["training"]["steps"] = args.steps
    if args.seeds is not None:
        config["seeds"] = args.seeds
    if args.backbones is not None:
        config["model"]["backbones"] = args.backbones
    if args.output is not None:
        output = Path(args.output)
        if output.is_absolute() or ".." in output.parts:
            parser.error("--output must stay inside the project.")
        if args.command == "train":
            config["output_dir"] = args.output
    validate_config(config)
    if not (root / config["output_dir"]).resolve().is_relative_to(root):
        parser.error("Output folder resolves outside the project.")
    torch.set_num_threads(config["threads"])
    if args.command == "collect":
        path = root / (args.output or "runs/summary.csv")
        if not path.resolve().is_relative_to(root):
            parser.error("Collection output resolves outside the project.")
        rows = collect_metrics(root / config["output_dir"], path)
        path.with_suffix(".json").write_text(json.dumps(aggregate_summaries(rows), indent=2) + "\n")
        print(f"Collected {len(rows)} runs: {path}")
        return
    if args.command == "evaluate":
        if args.checkpoint is None:
            parser.error("evaluate requires --checkpoint")
        path = root / args.checkpoint
        saved = torch.load(path, map_location="cpu", weights_only=False)
        config = saved["config"]
        shutil.copy2(root / args.config, logger.directory / f"source_{Path(args.config).name}")
        experiment = prepare_experiment(config)
        model = experiment["models"][config["checkpoint_backbone"]]
        load_checkpoint(path, model, None, None, None)
        model.eval()
        #metrics, _ = evaluate(model, conditions=experiment["held_out"], method=config["evaluation"]["method"], reward=experiment["reward"], order=experiment["order"])
        metrics, _ = evaluate(model, conditions=experiment["held_out"], method=config["evaluation"]["method"], reward=experiment["reward"], order=experiment["order"], **config["evaluation"].get("approximation", {}))
        print(json.dumps(metrics, indent=2))
        return
        
    independent = config["training"].get("independent_per_context", False)

    if independent and config["model"]["backbones"] != ["ffn"]:
        parser.error("Independent baseline mode requires backbones: [ffn].")

    indices = range(config["data"]["test_contexts"]) if independent else [None]

    for seed in config["seeds"]:
        for index in indices:
            selected = copy.deepcopy(config)
            selected["seed"] = seed

            if independent:
                selected["baseline_context_index"] = index

            random.seed(seed)
            experiment = prepare_experiment(selected)

            context_tag = "" if index is None else f"_context{index:02d}"
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            run_id = f"{timestamp}_seed{seed}{context_tag}_{uuid.uuid4().hex[:8]}"

            logger = RunLogger(root / config["output_dir"] / run_id)
            (logger.directory / "config.yaml").write_text(
                yaml.safe_dump(selected, sort_keys=False)
            )
            shutil.copy2(
                root / args.config,
                logger.directory / f"source_{Path(args.config).name}",
            )
            logger.write("metadata.json", metadata(root, experiment))

            summary = train(experiment, selected, logger)
            print(json.dumps(summary, indent=2))
            print(f"Saved: {logger.directory}")
    # for seed in config["seeds"]:
    #     selected = {**config, "seed": seed}
    #     random.seed(seed)
    #     experiment = build_experiment(selected)
    #     run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_seed{seed}_" + uuid.uuid4().hex[:8]
    #     logger = RunLogger(root / config["output_dir"] / run_id)
    #     (logger.directory / "config.yaml").write_text(yaml.safe_dump(selected, sort_keys=False))
    #     logger.write("metadata.json", metadata(root, experiment))
    #     summary = train(experiment, selected, logger)
    #     print(json.dumps(summary, indent=2))
    #     print(f"Saved: {logger.directory}")


if __name__ == "__main__":
    main()
