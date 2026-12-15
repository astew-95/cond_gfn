"""Wire the implemented components together; no training happens here."""
import torch
from cond_gfn.data.conditioning import reward_family, temperature_family, grid_size_conditions
from cond_gfn.data.multisize import MultiSizeBatchStream
from cond_gfn.data.examples import BatchStream
from cond_gfn.gfn.losses.trajectory_balance import trajectory_balance
from cond_gfn.models.conditional_ffn import ConditionalMLP
from cond_gfn.models.fno import FNO
from cond_gfn.ordering.fixed import assignment_order
from cond_gfn.policies.forward import ForwardPolicy
from cond_gfn.rewards.spin_reward import log_reward
from cond_gfn.setup.validate_config import validate_config
from cond_gfn.tasks.spin_assignment import SpinAssignment
from functools import partial
from cond_gfn.data.examples import BatchStream, sample_spin_examples, sample_spins
from cond_gfn.models.ffn import FFN
from functools import partial
from cond_gfn.encoders.spin_encoder import input_features, input_features_with_grid_size
from cond_gfn.models.padded_ffn import PaddedFFN
from cond_gfn.models.fno2d import FNO2D

# Each entry supplies a constructor and a reproducible initialization offset.
BACKBONES = {
    "fno": (
        lambda sites, options: FNO(
            width=options.get("width", 24),
            modes=options.get("modes", 4),
            layers=options.get("layers", 2),
            in_channels=options.get("in_channels", 6),
            log_z_per_site=options.get("log_z_per_site", False),
        ), 1000, ),

    "conditional_ffn": (lambda sites, options: ConditionalMLP(sites, **options), 2000), 
    "ffn": (lambda sites, options: FFN(sites, **options), 3000)
    }

def build_grid_size_experiment(config):
    validate_config(config)

    if config["training"].get("independent_per_context", False):
        raise ValueError("Shared grid-size training requires independent_per_context: false.")

    seed = config["seed"]
    settings = config["training"]
    conditions = grid_size_conditions(config)
    all_sizes = [L for split in ("train", "val", "test") for L in config["task"][f"{split}_grid_sizes"]]
    models = {}
    optimizers = {}

    for name in config["model"]["backbones"]:
        options = config["model"].get(name, {})
        seed_offset = {"fno": 1000, "conditional_ffn": 2000, "ffn": 3000, "fno2d": 4000}[name]
        torch.manual_seed(seed + seed_offset)

        if name == "fno":
            backbone = FNO(width=options.get("width", 24), modes=options.get("modes", 4), layers=options.get("layers", 2), in_channels=7, log_z_per_site=True)
        elif name == "fno2d":
            backbone = FNO2D(width=options.get("width", 24), modes=options.get("modes", 4), layers=options.get("layers", 2), in_channels=7, log_z_per_site=True)
        
        else:
            max_grid_size = options.get("padding", {}).get("max_grid_size", max(all_sizes))
            backbone = PaddedFFN(max_grid_size, conditional=name == "conditional_ffn", hidden_width=options.get("hidden_width", 128), second_width=options.get("second_width", 128))

        models[name] = ForwardPolicy(backbone, input_features_with_grid_size)
        optimizers[name] = torch.optim.Adam(models[name].parameters(), lr=settings["lr"])

    def make_stream(stream_seed):
        return MultiSizeBatchStream(stream_seed, conditions["train"], settings["batch_size"])

    return {
        "models": models,
        "optimizers": optimizers,
        "stream": make_stream(seed + 3),
        "make_stream": make_stream,
        "train": conditions["train"],
        "held_out": conditions["val"],
        "test": conditions["test"],
        "task": None,
        "sampler": partial(sample_spins, task=None, order=assignment_order),
        "reward": log_reward,
        "order": assignment_order,
        "loss": partial(trajectory_balance, normalize=True),
        "grid_size_training": True,
    }

def build_experiment(config):
    """
    Takes in a config file and returns a dictionary of relevent experiment info including optimizers,
    model backbones for the GFlowNet, conditions, task, etc. 
    """
    if "train_grid_sizes" in config["task"]:
        return build_grid_size_experiment(config)
    validate_config(config) # validate that the config file is in an acceptable format. Otherwise print relevant errors. 
    seed = config["seed"]
    sites = config["task"]["num_sites"]

#     streams = {
#     L: build_stream_for_size(
#         num_sites=L * L,
#         seed=seed,
#         ...
#     )
#     for L in train_grid_sizes
# }
    models = {}
    for name in config["model"]["backbones"]:
        if name not in BACKBONES:
            raise ValueError(f"Unknown backbone: {name}")
        constructor, seed_offset = BACKBONES[name]
        options = config["model"].get(name, {})
        encoder = input_features_with_grid_size if name == "fno" and options.get("in_channels", 6) == 7 else input_features
        torch.manual_seed(seed + seed_offset)
        models[name] = ForwardPolicy(constructor(sites, options), encoder)
        
    # train = reward_family(config["data"]["train_contexts"], sites,torch.Generator().manual_seed(seed + 1))
    # held_out = reward_family(config["data"]["test_contexts"],  sites, torch.Generator().manual_seed(seed + 2),)
    temperature = config["data"].get("temperature")
    if temperature is None:
        train = reward_family(config["data"]["train_contexts"], sites, torch.Generator().manual_seed(seed + 1))
        held_out = reward_family(config["data"]["test_contexts"], sites, torch.Generator().manual_seed(seed + 2))
    else:
        if len(temperature["train"]) != config["data"]["train_contexts"] or len(temperature["test"]) != config["data"]["test_contexts"]:
            raise ValueError("Context counts must match the temperature list lengths.")
        if set(temperature["train"]) & set(temperature["test"]) and not config["data"].get("allow_shared_contexts", False):
            raise ValueError("Training and held-out temperatures must be distinct.")
        train = temperature_family(temperature["train"], sites, temperature["field"], temperature["coupling"])
        held_out = temperature_family(temperature["test"], sites, temperature["field"], temperature["coupling"])
    
    stream = BatchStream( seed + 3,   train, config["training"]["batch_size"], sample_examples=sample_spin_examples,)
    optimizers = {name: torch.optim.Adam(model.parameters(), lr=config["training"]["lr"])   for name, model in models.items()}
    task = SpinAssignment(sites)
    sampler = partial(sample_spins, task=task, order=assignment_order)
    return dict(models=models, optimizers=optimizers, stream=stream, train=train, held_out=held_out, task=task, order=assignment_order, sampler=sampler, reward=log_reward, loss=trajectory_balance)