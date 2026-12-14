"""Enumerated evaluation examples and reproducible training batches."""
import hashlib
import torch
from cond_gfn.gfn.sampling import sample

def sample_spins(policy, conditions, generator, *, task, order):
    return sample( policy,  conditions["fields"], conditions["couplings"],generator, task, order,)


def sample_spin_examples(conditions, generator):
    fields = conditions["fields"]
    bits = torch.randint(2, fields.shape, generator=generator)
    return (bits.float() * 2 - 1).to(fields.device)
    

def all_configurations(sites, device="cpu"):
    """Return all 2**sites binary spin assignments; evaluation only."""
    bits = (torch.arange(2**sites, device=device)[:, None]
            >> torch.arange(sites, device=device)) & 1
    return bits.float() * 2 - 1

class BatchStream:
    """Generate reproducible examples and aligned condition minibatches."""

    def __init__(self, seed, conditions, batch_size, sample_examples):
        if not conditions:
            raise ValueError("Conditions must not be empty.")

        lengths = {len(values) for values in conditions.values()}
        if len(lengths) != 1 or next(iter(lengths)) == 0:
            raise ValueError(
                "All condition batches must have the same nonzero length."
            )

        self.seed = seed
        self.generator = torch.Generator().manual_seed(seed)
        self.conditions = conditions
        self.num_conditions = next(iter(lengths))
        self.batch_size = batch_size
        self.sample_examples = sample_examples
        self.digest = hashlib.sha256()
        self.batches_seen = 0

    def next(self):
        indices = torch.randint(
            self.num_conditions,
            (self.batch_size,),
            generator=self.generator,
        )
        conditions = {
            name: values[indices.to(values.device)]
            for name, values in self.conditions.items()
        }
        examples = self.sample_examples(
            conditions, self.generator
        )

        # Hash tensor metadata and bytes for reproducible replay.
        for tensor in (indices, examples):
            tensor = tensor.detach().cpu().contiguous()
            self.digest.update(
                str((tensor.dtype, tuple(tensor.shape))).encode()
            )
            self.digest.update(
                tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
            )

        self.batches_seen += 1
        return examples, conditions

    def state_dict(self):
        return {
            "seed": self.seed,
            "batches_seen": self.batches_seen,
            "digest": self.digest.hexdigest(),
        }

    def load_state_dict(self, state):
        self.seed = state["seed"]
        self.generator.manual_seed(self.seed)
        self.digest = hashlib.sha256()
        self.batches_seen = 0

        for _ in range(state["batches_seen"]):
            self.next()

        if self.digest.hexdigest() != state["digest"]:
            raise ValueError(
                "Checkpoint batch stream does not match these data/settings."
            )