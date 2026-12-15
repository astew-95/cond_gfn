"""Generate the original smooth Ising fields and ring couplings."""
import math
import torch

def reward_family(count, sites, generator):
    """Return fields [count, sites] and couplings [count]; not target samples."""
    coefficients = torch.rand(count, 5, generator=generator) * 2 - 1
    position = torch.arange(sites) * (2 * math.pi / sites)
    fields = (0.35 * coefficients[:, :1]
              + 0.45 * coefficients[:, 1:2] * position.sin()
              + 0.45 * coefficients[:, 2:3] * position.cos()
              + 0.20 * coefficients[:, 3:4] * (2 * position).sin())
    couplings = 0.1 + 0.5 * (coefficients[:, 4] + 1) / 2
    return {"fields": fields, "couplings": couplings}

def temperature_family(temperatures, sites, field, coupling):
    """Fixed physical h and J, conditioned on temperature; k_B = 1."""
    temperatures = torch.as_tensor(temperatures, dtype=torch.float32)
    if temperatures.ndim != 1 or temperatures.numel() == 0:
        raise ValueError("Temperatures must be a nonempty list.")
    if not bool((torch.isfinite(temperatures) & (temperatures > 0)).all()):
        raise ValueError("Temperatures must be finite and positive.")

    fields = torch.full((len(temperatures), sites), float(field)) / temperatures[:, None]
    couplings = torch.full((len(temperatures),), float(coupling)) / temperatures
    return {"fields": fields, "couplings": couplings, "temperature": temperatures}

def grid_size_conditions(config):
    physical = config["data"]["physical_conditions"]
    conditions = {}

    for split in ("train", "val", "test"):
        conditions[split] = {}

        for grid_size in config["task"][f"{split}_grid_sizes"]:
            num_sites = grid_size ** 2
            conditions[split][grid_size] = temperature_family([physical["temperature"]], num_sites, physical["field"], physical["coupling"])

    return conditions