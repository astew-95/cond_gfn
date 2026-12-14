"""Wire the implemented components together; no training happens here."""
import torch
from cond_gfn.data.conditioning import reward_family, temperature_family
from cond_gfn.data.examples import BatchStream
from cond_gfn.encoders.spin_encoder import input_features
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


# Each entry supplies a constructor and a reproducible initialization offset.
BACKBONES = {"fno": (lambda sites, options: FNO(**options), 1000), "conditional_ffn": (lambda sites, options: ConditionalMLP(sites, **options), 2000), "ffn": (lambda sites, options: FFN(sites, **options), 3000)}

def build_experiment(config):
    """
    Takes in a config file and returns a dictionary of relevent experiment info including optimizers,
    model backbones for the GFlowNet, conditions, task, etc. 
    """
    validate_config(config) # validate that the config file is in an acceptable format. Otherwise print relevant errors. 
    seed, sites = config["seed"], config["task"]["num_sites"]
    models = {}
    for name in config["model"]["backbones"]:
        if name not in BACKBONES:
            raise ValueError(f"Unknown backbone: {name}")
        constructor, seed_offset = BACKBONES[name]
        torch.manual_seed(seed + seed_offset)
        models[name] = ForwardPolicy(constructor(sites, config["model"].get(name, {})), input_features)
    
    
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