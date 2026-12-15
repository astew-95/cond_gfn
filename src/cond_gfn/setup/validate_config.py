"""Reject unimplemented extensions rather than silently selecting another method."""
from pathlib import Path

def validate_config(config):
    """
    A sanity-checker for the config file - raises relevant errors when the config file is not in a valid format. 
    """
    implemented = {
        "task": "spin_assignment", "environment": "deterministic",
        "ordering": "fixed", "backward": "undo_last", "loss": "trajectory_balance",
    }
    for section, name in implemented.items():
        if config[section]["name"] != name:
            raise NotImplementedError(f"{section}={config[section]['name']} is a TODO starter.")
    backbones = config["model"]["backbones"]
    if not backbones or len(set(backbones)) != len(backbones):
        raise ValueError("Choose at least one distinct backbone.")
    if config["device"] != "cpu":
        raise NotImplementedError("The original timed comparison supports CPU only.")
    seeds = config["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct seeds.")
    training, data = config["training"], config["data"]
    # counts = [config["threads"], config["task"]["num_sites"], data["train_contexts"],
    #           data["test_contexts"], training["batch_size"], training["steps"],
    #           training["eval_every"], training["max_steps"],   config["evaluation"]["sample_count"], config["evaluation"]["benchmark_repeats"]]
    # if any(not isinstance(value, int) or isinstance(value, bool) or value < 1 for value in counts):
    #     raise ValueError("Counts must be positive integers.")
    # if not 4 <= config["task"]["num_sites"] <= 10:
    #     raise ValueError("Exact evaluation is limited to 4–10 sites, as in the original CLI.")
    if training["lr"] <= 0:
        raise ValueError("Require lr > 0.")

    if "train_grid_sizes" not in config["task"] and data["train_contexts"] > 256:
        raise ValueError("Require train_contexts <= 256.")
    if training["max_steps"] < training["steps"]:
        raise ValueError("max_steps must be at least steps.")
    output = Path(config["output_dir"])
    if output.is_absolute() or ".." in output.parts:
        raise ValueError("output_dir must stay inside the project folder.")
