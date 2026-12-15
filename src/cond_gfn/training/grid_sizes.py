"""Shared-model lattice-size training using the existing GFlowNet components."""

import copy
import math
import time
import torch
from cond_gfn.gfn.sampling import sample
from cond_gfn.models.conditional_ffn import parameter_count
from cond_gfn.training.checkpoints import save_checkpoint
from cond_gfn.training.evaluation import evaluate, sampling_benchmark
from cond_gfn.training.trainer import training_step


def train_grid_sizes(experiment, config, logger):
    settings = config["training"]
    evaluation = config["evaluation"]
    seed = config["seed"]
    models = experiment["models"]
    optimizers = experiment["optimizers"]
    stream = experiment["stream"]
    started = time.perf_counter()
    evaluation_seconds = 0.0

    if settings.get("equal_time", False):
        raise ValueError("This grid-size trainer requires equal_time: false.")
    if evaluation["method"] != "mcmc_observables":
        raise ValueError("Use mcmc_observables for this initial grid-size implementation.")
    if evaluation.get("test_during_training", False):
        raise ValueError("Final test sizes must not be evaluated during training.")
    if not evaluation.get("validation_during_training", True):
        raise ValueError("This trainer requires validation_during_training: true.")
    if config["loss"].get("residual_normalization") != "divide_by_physical_num_sites":
        raise ValueError("Configure and wire the per-site normalized trajectory-balance loss.")
    if settings.get("grid_size_sampling", "shuffled_balanced_cycles") != "shuffled_balanced_cycles":
        raise ValueError("The supplied stream implements shuffled_balanced_cycles only.")
    if settings.get("batch_grid_size", "single") != "single":
        raise ValueError("Each batch must contain a single lattice size.")

    selection = evaluation.get("checkpoint_selection", {})
    if selection.get("split", "val") != "val" or selection.get("direction", "min") != "min":
        raise ValueError("Checkpoint selection must minimize validation error.")
    if selection.get("aggregation", "mean_over_grid_sizes") != "mean_over_grid_sizes":
        raise ValueError("Only mean_over_grid_sizes checkpoint selection is implemented.")
    metric_name = selection.get("metric", "mean_absolute_magnetization_error")
    selection_key = "metric" if metric_name == "mean_absolute_magnetization_error" else metric_name
    clipping = settings.get("gradient_clip_norm", 5.0)
    if clipping != 5.0:
        raise ValueError("Existing training_step clips at 5.0; update it before choosing another threshold.")

    for split, key in (("train", "train"), ("val", "held_out"), ("test", "test")):
        pools = experiment[key]
        if not pools:
            raise ValueError(f"Missing {split} condition pools.")
        for grid_size, conditions in pools.items():
            if conditions["fields"].shape[-1] != grid_size ** 2:
                raise ValueError(f"Incorrect physical site count for {split} size {grid_size}.")
            if conditions["fields"].shape[0] != 1:
                raise ValueError("This initial implementation expects one fixed physical condition per size.")

    seconds = dict.fromkeys(models, 0.0)
    steps = dict.fromkeys(models, 0)
    history = {name: [] for name in models}
    best = {}
    best_scores = dict.fromkeys(models, math.inf)
    updates_by_size = {str(L): 0 for L in experiment["train"]}
    sampling_generator = torch.Generator().manual_seed(123456)

    contexts = {}
    for split, key in (("train", "train"), ("val", "held_out"), ("test", "test")):
        contexts[split] = {str(L): {key: value.tolist() for key, value in conditions.items()} for L, conditions in experiment[key].items()}
    logger.write("contexts.json", contexts)

    def save(name, phase):
        path = logger.directory / "checkpoints" / f"{name}_{phase}.pt"
        saved_config = {**config, "checkpoint_backbone": name, "checkpoint_phase": phase}
        save_checkpoint(path, models[name], optimizers[name], stream, sampling_generator, steps[name], seconds[name], saved_config)
        return path

    def evaluate_sizes(name, pools, split, measured_step):
        nonlocal evaluation_seconds
        begin = time.perf_counter()
        model = models[name]
        was_training = model.training
        model.eval()
        measured_seconds = best[name]["training_seconds"] if split == "test" else seconds[name]
        by_size = {}
        rows = []

        try:
            for L, conditions in pools.items():
                mean, per_context = evaluate(model, conditions, evaluation["method"], experiment["reward"], experiment["order"], **evaluation.get("approximation", {}))
                by_size[str(L)] = {**mean, "per_context": per_context}
                rows.extend({"grid_size": L, **row} for row in per_context)
                logger.log(measured_step, f"{name}/{split}/{L}x{L}", mean, measured_seconds)

            keys = set.intersection(*(set(row) - {"per_context"} for row in by_size.values()))
            means = {key: sum(row[key] for row in by_size.values()) / len(by_size) for key in keys}
            logger.log(measured_step, f"{name}/{split}", means, measured_seconds)
            return {"steps": measured_step, "training_seconds": measured_seconds, **means, "per_grid_size": by_size, "per_context": rows}
        finally:
            model.train(was_training)
            evaluation_seconds += time.perf_counter() - begin

    def record_validation(name):
        entry = evaluate_sizes(name, experiment["held_out"], "validation", steps[name])
        history[name].append(entry)
        if selection_key not in entry:
            raise ValueError(f"Checkpoint metric {selection_key!r} is not returned by the evaluator.")
        score = entry[selection_key]
        if not math.isfinite(score):
            raise RuntimeError("Nonfinite validation metric.")
        if steps[name] > 0 and score < best_scores[name]:
            best_scores[name] = score
            best[name] = copy.deepcopy(entry)
            save(name, "best_validation")
        return entry

    for name, model in models.items():
        record_validation(name)
        warm_model = copy.deepcopy(model)
        warm_optimizer = torch.optim.Adam(warm_model.parameters(), lr=settings["lr"])
        warm_stream = experiment["make_stream"](seed + 4)
        for _ in range(2 * len(experiment["train"])):
            training_step(warm_model, warm_optimizer, warm_stream.next(), experiment["reward"], experiment["loss"], experiment["order"])
        del warm_model, warm_optimizer, warm_stream
        model.train()

    for step in range(1, settings["steps"] + 1):
        batch = stream.next()
        L = stream.last_grid_size
        if batch[0].shape[-1] != L ** 2:
            raise RuntimeError("Mixed-size stream returned an incorrect site count.")
        updates_by_size[str(L)] += 1
        names = list(models) if step % 2 else list(reversed(models))

        for name in names:
            loss, duration = training_step(models[name], optimizers[name], batch, experiment["reward"], experiment["loss"], experiment["order"])
            steps[name] += 1
            seconds[name] += duration
            metrics = {"loss": loss, "raw_tb_loss": loss * (L ** 2) ** 2, "step_seconds": duration, "grid_size": L}
            logger.log(steps[name], f"{name}/paired", metrics, seconds[name])
            print(f"step={step} model={name} grid={L}x{L} loss={loss:.6g}", flush=True)

        if step % settings["eval_every"] == 0 or step == settings["steps"]:
            for name in models:
                entry = record_validation(name)
                print(f"validation step={step} model={name} metric={entry['metric']:.6g}", flush=True)

    final_validation = {name: history[name][-1] for name in models}
    for name in models:
        save(name, "final")

    selected_checkpoints = {}
    for name, model in models.items():
        path = logger.directory / "checkpoints" / f"{name}_best_validation.pt"
        # This checkpoint was just created by this run and is trusted.
        saved = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        model.eval()
        selected_checkpoints[name] = {"phase": "best_validation", "step": best[name]["steps"], "path": str(path.relative_to(logger.directory))}

    test_results = {}
    if evaluation.get("test_at_end", True):
        for name in models:
            test_results[name] = evaluate_sizes(name, experiment["test"], "test", best[name]["steps"])
            test_results[name]["training_seconds"] = best[name]["training_seconds"]

    benchmark_split = "test" if evaluation.get("test_at_end", True) else "val"
    benchmark_pools = experiment["test"] if benchmark_split == "test" else experiment["held_out"]
    benchmarks = {}
    samples_folder = logger.directory / "samples"
    samples_folder.mkdir(exist_ok=True)

    for name, model in models.items():
        model.eval()
        benchmarks[name] = {}
        for L, conditions in benchmark_pools.items():
            # task=None makes the sampler infer the physical lattice size.
            benchmarks[name][str(L)] = sampling_benchmark(model, conditions, evaluation["sample_count"], evaluation["benchmark_repeats"], None, experiment["order"])
            expanded = {key: value[:1].expand(evaluation["sample_count"], *value.shape[1:]) for key, value in conditions.items()}
            generator = torch.Generator().manual_seed(123456)
            with torch.no_grad():
                draws = sample(model, expanded["fields"], expanded["couplings"], generator, order=experiment["order"])
            if draws.shape[-1] != L ** 2:
                raise RuntimeError("Sample export has an incorrect lattice size.")
            payload = {"samples": draws.cpu(), "conditions": {key: value.cpu() for key, value in expanded.items()}, "grid_size": L, "checkpoint": selected_checkpoints[name]}
            torch.save(payload, samples_folder / f"{name}_{L}x{L}.pt")

    result = {
        "seed": seed,
        "shared_paired_batch_sha256": stream.digest.hexdigest(),
        "updates_by_grid_size": updates_by_size,
        "equal_steps": final_validation,
        "final": final_validation,
        "best_validation": best,
        "selected_checkpoints": selected_checkpoints,
        "test": test_results,
        "sampling_benchmark_split": benchmark_split,
        "sampling_benchmark": benchmarks,
        "history": history,
    }
    logger.write("comparison.json", result)

    summary = {"seed": seed, "wall_seconds": time.perf_counter() - started, "evaluation_seconds": evaluation_seconds, "paired_batch_sha256": stream.digest.hexdigest()}
    for L, count in updates_by_size.items():
        summary[f"training_updates_{L}x{L}"] = count
    for name in models:
        summary[f"{name}_parameters"] = parameter_count(models[name])
        for phase, entries in (("final_validation", final_validation), ("best_validation", best), ("test", test_results)):
            if name not in entries:
                continue
            for key, value in entries[name].items():
                if isinstance(value, (int, float)):
                    summary[f"{name}_{phase}_{key}"] = value
            for L, metrics in entries[name]["per_grid_size"].items():
                for key, value in metrics.items():
                    if isinstance(value, (int, float)):
                        summary[f"{name}_{phase}_{L}x{L}_{key}"] = value
    logger.write("summary.json", summary)
    print(f"Training updates by grid size: {updates_by_size}", flush=True)
    return summary
