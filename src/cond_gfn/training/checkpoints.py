"""Save all state needed to continue training on the same software/device."""
import random
import torch


def save_checkpoint(path, policy, optimizer, stream, generator, step, elapsed, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": policy.state_dict(), "optimizer": optimizer.state_dict(),
        "stream": stream.state_dict(), "sampling_rng": generator.get_state(),
        "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "step": step, "elapsed_seconds": elapsed, "config": config,
    }
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(path, policy, optimizer, stream, generator):
    """Load only trusted local checkpoints: these contain Python RNG state."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    policy.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
        stream.load_state_dict(state["stream"])
        generator.set_state(state["sampling_rng"])
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        if state["cuda_rng"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state
