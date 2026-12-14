"""A compact container for scored fixed-order assignment trajectories."""
from dataclasses import dataclass
from torch import Tensor


@dataclass
class Trajectory:
    terminal_states: Tensor
    forward_log_prob: Tensor
    backward_log_prob: Tensor
    log_normalizer: Tensor
